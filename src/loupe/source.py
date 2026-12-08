"""Where a model's files come from: a local folder, or a Hugging Face repo read by byte ranges.

Safetensors files are an 8-byte header length, a JSON header, then raw tensor data, so any rows of any tensor
can be read without downloading the rest of the file. Remote reads go straight to the CDN URL each file
redirects to (resolved once per file), over a pool of connections, since each request costs a round trip.
"""

from __future__ import annotations

import json
import struct
import threading
import time
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import httpx2
from huggingface_hub import constants, hf_hub_download, hf_hub_url, model_info
from huggingface_hub.utils import build_hf_headers

DTYPES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    file: str
    dtype: str
    shape: tuple[int, ...]
    start: int  # absolute byte offset in the file
    nbytes: int

    @property
    def size(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n


class Source:
    """A model folder or hub repo; `ref` is a path or a repo id."""

    def __init__(self, ref: str, revision: str | None = None):
        self.ref = ref
        self.local = Path(ref).expanduser().is_dir()
        if self.local:
            self.root = Path(ref).expanduser().resolve()
            self.revision = "local"
        else:
            self.revision = self._resolve(ref, revision)
            self.http = httpx2.Client(limits=httpx2.Limits(max_connections=128, max_keepalive_connections=128),
                                      timeout=httpx2.Timeout(30.0, connect=10.0))
            self.urls: dict[str, tuple[str, dict]] = {}  # file -> (URL to read from, headers it needs)
            self.url_lock = threading.Lock()
        self.here: dict[str, tuple[Path | None, float]] = {}

    @staticmethod
    def _resolve(ref: str, revision: str | None) -> str:
        """The commit to read: asked of the hub, or, when the hub cannot be reached, the one cached last."""
        try:
            return model_info(ref, revision=revision).sha
        except Exception:
            cached = Path(constants.HF_HUB_CACHE) / f"models--{ref.replace('/', '--')}" / "refs" / (revision or "main")
            if cached.exists():
                return cached.read_text().strip()
            raise

    @property
    def key(self) -> str:
        """A name for caches: the repo and its commit, or the folder's path."""
        if self.local:
            return f"local--{str(self.root).strip('/').replace('/', '--')}"
        return f"{self.ref.replace('/', '--')}@{self.revision[:12]}"

    def path(self, filename: str) -> str:
        """A local path to a small file (config, index), downloading it from the hub if needed."""
        if self.local:
            return str(self.root / filename)
        return hf_hub_download(self.ref, filename, revision=self.revision)

    def local_path(self, filename: str) -> Path | None:
        """The file on this machine, if it is here: in the folder, or in the hub cache (looked up again every
        few seconds while missing, since running the model downloads it)."""
        if self.local:
            return self.root / filename
        path, when = self.here.get(filename, (None, 0.0))
        if path is None and time.monotonic() - when > 5:
            try:
                path = Path(hf_hub_download(self.ref, filename, revision=self.revision, local_files_only=True))
            except Exception:
                path = None
            self.here[filename] = (path, time.monotonic())
        return path

    def read(self, filename: str, start: int, length: int) -> bytes:
        """A byte range of a file: from disk when the file is here, else by an HTTP range request."""
        here = self.local_path(filename)
        if here is not None:
            with open(here, "rb") as f:
                f.seek(start)
                return f.read(length)
        for attempt in range(3):
            url, headers = self._url(filename, fresh=attempt > 0)
            try:
                r = self.http.get(url, headers={**headers, "Range": f"bytes={start}-{start + length - 1}"})
            except httpx2.TransportError:
                continue  # timeouts and dropped connections: try again
            if r.status_code == 206 and len(r.content) == length:
                return r.content
            if r.status_code not in (400, 403, 404, 410):  # anything but an expired signed URL is an error
                r.raise_for_status()
        raise OSError(f"could not read {length} bytes of {filename} at {start}")

    def _url(self, filename: str, fresh: bool = False) -> tuple[str, dict]:
        """Where the hub redirects reads of a file (a signed CDN URL, which needs no token), or the hub URL."""
        with self.url_lock:
            if fresh or filename not in self.urls:
                hub, auth = hf_hub_url(self.ref, filename, revision=self.revision), build_hf_headers()
                r = self.http.get(hub, headers={**auth, "Range": "bytes=0-0"}, follow_redirects=False)
                where = r.headers.get("location") if r.is_redirect else None
                self.urls[filename] = (str(r.url.join(where)), {}) if where else (hub, auth)
            return self.urls[filename]

    @cached_property
    def files(self) -> list[str]:
        """The safetensors files holding the weights."""
        try:
            index = json.loads(Path(self.path("model.safetensors.index.json")).read_text())
            return sorted(set(index["weight_map"].values()))
        except Exception:  # no index: a single file
            return ["model.safetensors"]

    @cached_property
    def tensors(self) -> dict[str, TensorInfo]:
        out = {}
        for file in self.files:
            (n,) = struct.unpack("<Q", self.read(file, 0, 8))
            header = json.loads(self.read(file, 8, n))
            header.pop("__metadata__", None)
            for name, h in header.items():
                a, b = h["data_offsets"]
                out[name] = TensorInfo(name, file, h["dtype"], tuple(h["shape"]), 8 + n + a, b - a)
        return out
