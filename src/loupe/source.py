"""Where a model's files come from: a local folder, or a Hugging Face repo read by byte ranges.

Safetensors files are an 8-byte header length, a JSON header, then raw tensor data, so any tensor can be read
on its own without downloading the rest of the file.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from huggingface_hub import HfFileSystem, constants, hf_hub_download, model_info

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
            self.fs = HfFileSystem()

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
        """The file on this machine, if it is here: in the folder, or already in the hub cache."""
        if self.local:
            return self.root / filename
        try:
            return Path(hf_hub_download(self.ref, filename, revision=self.revision, local_files_only=True))
        except Exception:
            return None

    def download(self, filename: str) -> Path:
        """Download a whole file with the hub's fast downloader, into the shared hub cache."""
        return Path(hf_hub_download(self.ref, filename, revision=self.revision))

    def read(self, filename: str, start: int, length: int) -> bytes:
        """A byte range of a file: from disk when the file is here, else by an HTTP range request."""
        here = self.local_path(filename)
        if here is not None:
            with open(here, "rb") as f:
                f.seek(start)
                return f.read(length)
        return self.fs.cat_file(f"{self.ref}@{self.revision}/{filename}", start=start, end=start + length)

    def copy(self, filename: str, start: int, length: int, out: Path, chunk: int = 64 << 20) -> None:
        """Write a byte range to `out` in chunks, so large tensors never sit whole in memory."""
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".part")
        with open(tmp, "wb") as dst:
            done = 0
            while done < length:
                n = min(chunk, length - done)
                dst.write(self.read(filename, start + done, n))
                done += n
        tmp.rename(out)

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
