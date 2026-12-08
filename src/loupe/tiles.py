"""Weights as map tiles.

Each tensor is fetched on its own (a byte range of its safetensors file) and kept raw on disk. A pyramid
of coarser levels is built from it: level k summarises 2^k x 2^k blocks by their mean and mean square,
so a tile at any level shows (mean, rms) and level 0 is just (value, |value|). Tiles are 256 x 256.

Models that fit on disk are downloaded whole, shard by shard, into the hub cache, and tensors are read
from the shards in place. Larger ones are read tensor by tensor as they are viewed. Pyramids are built
by background workers, most recently requested tensor first, so what is on screen arrives first; a tile
request for a tensor still on its way answers None.
"""

from __future__ import annotations

import math
import threading
from collections import defaultdict
from pathlib import Path

import numpy as np

from loupe.source import Source, TensorInfo

TILE = 256
RAW = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32}


def as_matrix(shape: tuple[int, ...]) -> tuple[int, int]:
    """Tensors are drawn as matrices: vectors as one row, higher ranks with leading axes merged."""
    if len(shape) == 1:
        return 1, shape[0]
    return math.prod(shape[:-1]), shape[-1]


def to_float(raw: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "BF16":  # bfloat16 is the top half of a float32
        return (raw.astype(np.uint32) << 16).view(np.float32)
    return raw.astype(np.float32)


def halve(m: np.ndarray, q: np.ndarray, rc: np.ndarray, cc: np.ndarray):
    """One pyramid step: merge 2 x 2 cells, weighting each by how many weights it stands for."""
    h, w = m.shape
    ph, pw = h % 2, w % 2
    if ph or pw:
        m, q = (np.pad(a, ((0, ph), (0, pw))) for a in (m, q))
        rc, cc = np.pad(rc, (0, ph)), np.pad(cc, (0, pw))
    n = rc[:, None] * cc[None, :]
    s = (m * n).reshape(len(rc) // 2, 2, len(cc) // 2, 2).sum((1, 3))
    sq = (q * n).reshape(len(rc) // 2, 2, len(cc) // 2, 2).sum((1, 3))
    rc2, cc2 = rc.reshape(-1, 2).sum(1), cc.reshape(-1, 2).sum(1)
    count = rc2[:, None] * cc2[None, :]
    return s / count, sq / count, rc2, cc2


class Store:
    def __init__(self, source: Source, cache: Path | None = None, workers: int = 4, whole_files: bool = True):
        self.source = source
        self.whole = whole_files
        self.files: dict[str, Path | None] = {f: source.local_path(f) for f in source.files}
        self.dir = (cache or Path.home() / ".cache" / "loupe") / source.key
        self.locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self.ready: set[str] = set()
        self.queue: list[str] = []
        self.wake = threading.Condition()
        self.levels: dict[str, list[np.ndarray]] = {}
        for _ in range(workers):
            threading.Thread(target=self._work, daemon=True).start()
        if self.whole and None in self.files.values():
            threading.Thread(target=self._download, daemon=True).start()

    # ---------- fetching ----------

    def info(self, name: str) -> TensorInfo:
        return self.source.tensors[name]

    def path(self, name: str, suffix: str) -> Path:
        return self.dir / f"{name}.{suffix}"

    def want(self, name: str) -> bool:
        """True once the tensor and its pyramid are on disk; otherwise queue it, most recent first."""
        if name in self.ready or self.path(name, "done").exists():
            self.ready.add(name)
            return True
        with self.wake:
            if name in self.queue:
                self.queue.remove(name)
            self.queue.append(name)
            self.wake.notify()
        return False

    def _download(self) -> None:
        for file, path in self.files.items():
            if path is None:
                self.files[file] = self.source.download(file)
                with self.wake:
                    self.wake.notify_all()

    def _available(self, name: str) -> bool:
        return not self.whole or self.files[self.info(name).file] is not None

    def _work(self) -> None:
        while True:
            with self.wake:
                # The most recent request whose data is here; with whole files, others wait for their shard.
                while not (ready := [n for n in self.queue if self._available(n)]):
                    self.wake.wait(timeout=1)
                name = ready[-1]
                self.queue.remove(name)
            try:
                self.prepare(name)
            except Exception as err:  # keep the worker alive; the tensor is retried on the next request
                print(f"loupe: could not prepare {name}: {err}")

    def prepare(self, name: str) -> None:
        with self.locks[name]:
            if self.path(name, "done").exists():
                self.ready.add(name)
                return
            info = self.info(name)
            self.dir.mkdir(parents=True, exist_ok=True)
            raw = self.path(name, "raw")
            if self.files[info.file] is None and not raw.exists():
                self.source.copy(info.file, info.start, info.nbytes, raw)
            self.build(name)
            self.path(name, "done").touch()
            self.ready.add(name)

    def raw(self, name: str) -> np.ndarray:
        """The tensor's bytes in place: inside its shard when the shard is here, else its own cached copy."""
        info = self.info(name)
        shard = self.files[info.file]
        path, offset = (shard, info.start) if shard is not None else (self.path(name, "raw"), 0)
        return np.memmap(path, dtype=RAW[info.dtype], mode="r", offset=offset, shape=as_matrix(info.shape))

    def build(self, name: str, band: int = 4096) -> None:
        """Write levels 1..top as float32 (mean, mean square) arrays, level 1 in row bands to bound memory."""
        info = self.info(name)
        raw = self.raw(name)
        h, w = raw.shape
        top = max(0, math.ceil(math.log2(max(h, w) / TILE)))
        if top == 0:
            return
        ones_c = np.ones(w, np.float32)
        h1, w1 = (h + 1) // 2, (w + 1) // 2
        out = np.lib.format.open_memmap(self.path(name, "L1.npy"), mode="w+", dtype=np.float32, shape=(h1, w1, 2))
        for r in range(0, h, band):  # band is even, so row pairs never straddle two bands
            v = to_float(np.asarray(raw[r:r + band]), info.dtype)
            m, q, _, _ = halve(v, v * v, np.ones(len(v), np.float32), ones_c)
            out[r // 2:r // 2 + len(m), :, 0], out[r // 2:r // 2 + len(m), :, 1] = m, q
        out.flush()
        m, q = np.asarray(out[..., 0]), np.asarray(out[..., 1])
        rc = np.minimum(2, h - 2 * np.arange(h1)).astype(np.float32)
        cc = np.minimum(2, w - 2 * np.arange(w1)).astype(np.float32)
        for k in range(2, top + 1):
            m, q, rc, cc = halve(m, q, rc, cc)
            np.save(self.path(name, f"L{k}.npy"), np.stack([m, q], -1).astype(np.float32))

    # ---------- reading ----------

    def level(self, name: str, k: int) -> np.ndarray:
        key = f"{name}#{k}"
        if key not in self.levels:
            self.levels[key] = np.load(self.path(name, f"L{k}.npy"), mmap_mode="r")
        return self.levels[key]

    def top(self, name: str) -> int:
        h, w = as_matrix(self.info(name).shape)
        return max(0, math.ceil(math.log2(max(h, w) / TILE)))

    def tile(self, name: str, k: int, ty: int, tx: int) -> bytes | None:
        """A 256 x 256 x 2 float16 tile (mean, rms), (0, -1) outside the tensor; None while the tensor is fetched."""
        if not self.want(name):
            return None
        k = max(0, min(k, self.top(name)))
        rows, cols = slice(ty * TILE, (ty + 1) * TILE), slice(tx * TILE, (tx + 1) * TILE)
        if k == 0:
            v = to_float(np.asarray(self.raw(name)[rows, cols]), self.info(name).dtype)
            m, rms = v, np.abs(v)
        else:
            a = np.asarray(self.level(name, k)[rows, cols])
            m, rms = a[..., 0], np.sqrt(np.maximum(a[..., 1], 0))
        out = np.zeros((TILE, TILE, 2), np.float16)
        out[..., 1] = -1
        out[:m.shape[0], :m.shape[1], 0], out[:m.shape[0], :m.shape[1], 1] = m, rms
        return out.tobytes()

    def value(self, name: str, i: int, j: int) -> float | None:
        if not self.want(name):
            return None
        return float(to_float(np.asarray(self.raw(name)[i:i + 1, j:j + 1]), self.info(name).dtype)[0, 0])

    def stats(self, name: str) -> dict | None:
        """Mean and spread of the whole tensor, from its top level, for scaling colours."""
        if not self.want(name):
            return None
        k = self.top(name)
        if k == 0:
            v = to_float(np.asarray(self.raw(name)), self.info(name).dtype)
            mean, meansq = float(v.mean()), float((v * v).mean())
        else:
            a = np.asarray(self.level(name, k))
            h, w = as_matrix(self.info(name).shape)
            rc = np.minimum(2 ** k, h - 2 ** k * np.arange(a.shape[0]))
            cc = np.minimum(2 ** k, w - 2 ** k * np.arange(a.shape[1]))
            n = rc[:, None] * cc[None, :]
            mean, meansq = float((a[..., 0] * n).sum() / n.sum()), float((a[..., 1] * n).sum() / n.sum())
        return {"mean": mean, "std": math.sqrt(max(meansq - mean * mean, 0.0)), "rms": math.sqrt(meansq), "top": k}

    def progress(self, names: list[str]) -> dict:
        total = sum(self.info(n).nbytes for n in names)
        done = sum(self.info(n).nbytes for n in names if n in self.ready or self.path(n, "done").exists())
        files = sum(p is not None for p in self.files.values())
        return {"bytes": done, "total": total, "queued": len(self.queue), "files": files, "of": len(self.files)}
