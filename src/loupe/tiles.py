"""Weights as map tiles.

A tile is 256 x 256 texels of (mean, rms); a texel at level k stands for a 2^k x 2^k block of weights, so level 0
is (value, |value|) and the top level shows a whole tensor as one texel. Tiles outside the tensor are (0, -1).

Tensors whose file is on this machine get an exact pyramid, built once and kept on disk. Tensors on the hub are
never downloaded whole: each tile is made from the rows it needs, read by byte ranges. Level 0 reads its exact
row band; a coarser level reads a few consecutive rows from the middle of each block and averages those, so a
tensor seen small costs a handful of small reads. Nearby ranges are read as one. Tile jobs run in the order the
page gives (coarse previews first, then detail nearest the centre), and jobs it stops asking for are dropped;
a request for a tile not made yet answers None.
"""

from __future__ import annotations

import math
import threading
import time
import zlib
from collections import OrderedDict, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

from loupe.source import Source, TensorInfo

TILE = 256
RAW = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32}
SAMPLE = 2  # rows read from each block of levels 1 and 2 (consecutive, so one range); one row above
STALE = 3.0  # seconds after which a tile nobody asked for again is dropped (the page asks every second)
MERGE = 32 << 10  # read the gap too when two wanted ranges are closer than this many bytes
TILES_KEPT = 1024  # streamed tiles kept in memory (256 KB each)
ROWS_KEPT = 256 << 20  # bytes of fetched rows kept in memory, for neighbouring tiles


def as_matrix(shape: tuple[int, ...]) -> tuple[int, int]:
    """Tensors are drawn as matrices: vectors as one row, higher ranks with leading axes merged."""
    if len(shape) == 1:
        return 1, shape[0]
    return math.prod(shape[:-1]), shape[-1]


def top_level(h: int, w: int) -> int:
    """The level at which the whole tensor is one texel."""
    return max(0, math.ceil(math.log2(max(h, w))))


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
    return s / np.maximum(count, 1), sq / np.maximum(count, 1), rc2, cc2


def pack(mean: np.ndarray, rms: np.ndarray) -> bytes:
    """A tile's bytes: float16 (mean, rms), padded with (0, -1) where the tensor ends."""
    out = np.zeros((TILE, TILE, 2), np.float16)
    out[..., 1] = -1
    out[:mean.shape[0], :mean.shape[1], 0], out[:mean.shape[0], :mean.shape[1], 1] = mean, rms
    return out.tobytes()


def merge(spans: list[tuple[int, int]], gap: int) -> list[tuple[int, int]]:
    """Sorted row ranges joined where fewer than `gap` rows apart."""
    out: list[list[int]] = []
    for a, b in sorted(spans):
        if out and a - out[-1][1] < gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


class Store:
    def __init__(self, source: Source, cache: Path | None = None, workers: int = 48, stream: bool = False):
        self.source = source
        self.stream_all = stream  # read every tensor by ranges, even local ones (used by tests)
        self.dir = (cache or Path.home() / ".cache" / "loupe") / "v2" / source.key
        self.locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self.ready: set[str] = set()
        self.levels: dict[str, np.ndarray] = {}
        self.streamed: set[str] = set()  # tensors shown from ranges stay so, so their colours never jump
        self.closed = False
        # Jobs (building a pyramid, making a streamed tile): when last asked for, priority (smaller first), job.
        self.jobs: dict[tuple, tuple[float, float, Callable[[], None]]] = {}
        self.wake = threading.Condition()
        self.made: OrderedDict[tuple, bytes] = OrderedDict()
        self.reads = ThreadPoolExecutor(128)
        self.rows_cache: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self.inflight: dict[tuple, Future] = {}
        self.rows_lock = threading.Lock()
        # Edits: per tensor, the regions written since loading, in order, and a version that changes with them.
        self.patches: dict[str, list[tuple[int, int, int, int, np.ndarray]]] = defaultdict(list)
        self.versions: dict[str, int] = defaultdict(int)
        # Workers mostly wait on the network; building a local pyramid takes memory, so few build at once.
        self.building = threading.Semaphore(4)
        for _ in range(workers):
            threading.Thread(target=self._work, daemon=True).start()

    def info(self, name: str) -> TensorInfo:
        return self.source.tensors[name]

    def shape(self, name: str) -> tuple[int, int]:
        return as_matrix(self.info(name).shape)

    def top(self, name: str) -> int:
        return top_level(*self.shape(name))

    def path(self, name: str, suffix: str) -> Path:
        return self.dir / f"{name}.{suffix}"

    def streaming(self, name: str) -> bool:
        """Read by ranges: the file is not here, or the tensor was first shown that way."""
        if name in self.streamed:
            return True
        if self.stream_all or self.source.local_path(self.info(name).file) is None:
            self.streamed.add(name)
            return True
        return False

    # ---------- jobs ----------

    def _queue(self, key: tuple, job: Callable[[], None], priority: float = 0.0) -> None:
        with self.wake:
            self.jobs[key] = (time.monotonic(), priority, job)
            self.wake.notify()

    def _work(self) -> None:
        while True:
            with self.wake:
                while not self.jobs and not self.closed:
                    self.wake.wait()
                if self.closed:
                    return
                now = time.monotonic()
                for key in [k for k, (asked, _, _) in self.jobs.items() if now - asked > STALE]:
                    del self.jobs[key]  # scrolled away: nobody wants it now
                if not self.jobs:
                    continue
                key = min(self.jobs, key=lambda k: self.jobs[k][1])
                _, _, job = self.jobs.pop(key)
            try:
                job()
            except Exception as err:  # keep the worker alive; the job runs again on the next request
                print(f"loupe: {err}")

    def close(self) -> None:
        """Stop the workers (when another model is opened)."""
        self.closed = True
        with self.wake:
            self.wake.notify_all()
        self.reads.shutdown(wait=False, cancel_futures=True)

    # ---------- exact pyramids, for files on this machine ----------

    def want(self, name: str) -> bool:
        """True once the tensor's pyramid is on disk; otherwise queue it."""
        if name in self.ready or self.path(name, "done").exists():
            self.ready.add(name)
            return True
        self._queue(("prepare", name), lambda: self.prepare(name), -1e18)
        return False

    def prepare(self, name: str) -> None:
        with self.building, self.locks[name]:
            if not self.path(name, "done").exists():
                self.dir.mkdir(parents=True, exist_ok=True)
                self.build(name)
                self.path(name, "done").touch()
            self.ready.add(name)

    def raw(self, name: str) -> np.ndarray:
        """The tensor's bytes in place, inside its file on this machine."""
        info = self.info(name)
        path = self.source.local_path(info.file)
        return np.memmap(path, dtype=RAW[info.dtype], mode="r", offset=info.start, shape=self.shape(name))

    def level_path(self, name: str, k: int, version: int | None = None) -> Path:
        """Pyramids of edited tensors live apart from the checkpoint's, one file per version."""
        v = self.versions[name] if version is None else version
        if v == 0 or not self.patches.get(name):
            return self.path(name, f"L{k}.npy")
        return self.dir / "edited" / f"{name}.v{v}.L{k}.npy"

    def build(self, name: str, version: int | None = None, band: int = 4096) -> None:
        """Write levels 1..top as float32 (mean, mean square) arrays, level 1 in row bands to bound memory."""
        h, w = self.shape(name)
        top = self.top(name)
        if top == 0:
            return
        h1, w1 = (h + 1) // 2, (w + 1) // 2
        out = np.lib.format.open_memmap(self.level_path(name, 1, version), mode="w+", dtype=np.float32, shape=(h1, w1, 2))
        ones_c = np.ones(w, np.float32)
        for r in range(0, h, band):  # band is even, so row pairs never straddle two bands
            v = self.read(name, slice(r, r + band))
            m, q, _, _ = halve(v, v * v, np.ones(len(v), np.float32), ones_c)
            out[r // 2:r // 2 + len(m), :, 0], out[r // 2:r // 2 + len(m), :, 1] = m, q
        out.flush()
        m, q = np.asarray(out[..., 0]), np.asarray(out[..., 1])
        rc = np.minimum(2, h - 2 * np.arange(h1)).astype(np.float32)
        cc = np.minimum(2, w - 2 * np.arange(w1)).astype(np.float32)
        for k in range(2, top + 1):
            m, q, rc, cc = halve(m, q, rc, cc)
            np.save(self.level_path(name, k, version), np.stack([m, q], -1).astype(np.float32))

    def level(self, name: str, k: int) -> np.ndarray:
        key = f"{name}#{k}"
        if key not in self.levels:
            self.levels[key] = np.load(self.level_path(name, k), mmap_mode="r")
        return self.levels[key]

    # ---------- rows by range, for files on the hub ----------

    def _rows(self, name: str, a: int, b: int) -> np.ndarray:
        """Rows a..b of the checkpoint tensor, full width, as float32; shared by tiles that need them."""
        key = (name, a, b)
        with self.rows_lock:
            if key in self.rows_cache:
                self.rows_cache.move_to_end(key)
                return self.rows_cache[key]
            future = self.inflight.get(key)
            mine = future is None
            if mine:
                future = self.inflight[key] = Future()
        if not mine:
            return future.result()
        try:
            info, (_, w) = self.info(name), self.shape(name)
            item = np.dtype(RAW[info.dtype]).itemsize
            data = self.source.read(info.file, info.start + a * w * item, (b - a) * w * item)
            v = to_float(np.frombuffer(data, RAW[info.dtype]).reshape(b - a, w), info.dtype)
            future.set_result(v)
        except Exception as err:
            future.set_exception(err)
            raise
        finally:
            with self.rows_lock:
                del self.inflight[key]
        with self.rows_lock:
            self.rows_cache[key] = v
            while sum(x.nbytes for x in self.rows_cache.values()) > ROWS_KEPT:
                self.rows_cache.popitem(last=False)
        return v

    def _overlay(self, name: str, v: np.ndarray, r0: int, c0: int) -> np.ndarray:
        """Write edits over a block of values whose top-left weight is (r0, c0)."""
        r1, c1 = r0 + v.shape[0], c0 + v.shape[1]
        for pr0, pr1, pc0, pc1, values in self.patches.get(name, ()):
            a0, a1, b0, b1 = max(r0, pr0), min(r1, pr1), max(c0, pc0), min(c1, pc1)
            if a0 < a1 and b0 < b1:
                v = v.copy() if not v.flags.writeable else v
                v[a0 - r0:a1 - r0, b0 - c0:b1 - c0] = values[a0 - pr0:a1 - pr0, b0 - pc0:b1 - pc0]
        return v

    def _stream_tile(self, name: str, k: int, ty: int, tx: int) -> bytes:
        """A tile from the rows it needs: all of each block at level 0, a few from its middle above."""
        h, w = self.shape(name)
        b = 2 ** k
        o0, o1 = ty * TILE, min((ty + 1) * TILE, -(-h // b))
        c0, c1 = tx * TILE * b, min((tx + 1) * TILE * b, w)
        if o1 <= o0 or c1 <= c0:
            return pack(np.zeros((0, 0)), np.zeros((0, 0)))
        blocks = [(o * b, min((o + 1) * b, h)) for o in range(o0, o1)]
        samples = []
        for r0, r1 in blocks:
            m = min(r1 - r0, SAMPLE if k < 3 else 1)
            s = r0 + (r1 - r0 - m) // 2
            samples.append((s, s + m))
        item = np.dtype(RAW[self.info(name).dtype]).itemsize
        spans = merge(samples, max(1, MERGE // (w * item)))
        fetched = dict(zip(spans, self.reads.map(lambda s: self._rows(name, *s), spans)))
        ncol = c1 - c0
        g = -(-ncol // b)
        mean, ms = np.zeros((o1 - o0, g), np.float32), np.zeros((o1 - o0, g), np.float32)
        n_col = np.minimum(b, ncol - b * np.arange(g))  # weights per texel column (the last may be short)
        for i, ((r0, r1), (s0, _)) in enumerate(zip(blocks, samples)):
            a, z = next(sp for sp in spans if sp[0] <= s0 < sp[1])
            lo, hi = max(r0, a), min(r1, z)  # every fetched row of this block
            v = self._overlay(name, fetched[(a, z)][lo - a:hi - a, c0:c1], lo, c0)
            v = np.pad(v, ((0, 0), (0, g * b - ncol))).reshape(hi - lo, g, b)
            n = (hi - lo) * n_col
            mean[i], ms[i] = v.sum((0, 2)) / n, (v * v).sum((0, 2)) / n
        return pack(mean, np.sqrt(ms))

    def _tile_path(self, key: tuple) -> Path | None:
        """Where a streamed tile of the unedited checkpoint is kept between runs (edited ones are not kept)."""
        name, k, ty, tx, version = key
        return None if version else self.dir / "streamed" / name / f"L{k}.{ty}.{tx}"

    def _make(self, key: tuple) -> None:
        if key not in self.made:
            name, k, ty, tx, _ = key
            data = self._stream_tile(name, k, ty, tx)
            if (path := self._tile_path(key)) is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                part = path.parent / f"{path.name}.part"  # names hold dots, so no with_suffix
                part.write_bytes(zlib.compress(data, 1))  # mostly padding outside small tensors
                part.rename(path)
            with self.rows_lock:
                self.made[key] = data
                while len(self.made) > TILES_KEPT:
                    self.made.popitem(last=False)

    # ---------- reading ----------

    def read(self, name: str, rows: slice = slice(None), cols: slice = slice(None)) -> np.ndarray:
        """Current values of a block of the tensor as float32: the checkpoint, with any edits written over it."""
        h, w = self.shape(name)
        (r0, r1, _), (c0, c1, _) = rows.indices(h), cols.indices(w)
        if self.streaming(name):
            v = self._rows(name, r0, r1)[:, c0:c1].copy()
        else:
            v = to_float(np.asarray(self.raw(name)[r0:r1, c0:c1]), self.info(name).dtype)
        return self._overlay(name, v, r0, c0)

    def servable(self, name: str, k: int, ty: int, tx: int, priority: float = 0.0) -> bool:
        """Whether a tile can be served now; if not, queue its making (smaller priority first)."""
        k = max(0, min(k, self.top(name)))
        if not self.streaming(name):
            return self.want(name)
        key = (name, k, ty, tx, self.versions[name])
        if key in self.made or ((path := self._tile_path(key)) is not None and path.exists()):
            return True
        self._queue(key, lambda: self._make(key), priority)
        return False

    def tile(self, name: str, k: int, ty: int, tx: int, priority: float = 0.0) -> bytes | None:
        """A 256 x 256 x 2 float16 tile (mean, rms); None while it is being made (smaller priority first)."""
        if not self.servable(name, k, ty, tx, priority):
            return None
        k = max(0, min(k, self.top(name)))
        if self.streaming(name):
            key = (name, k, ty, tx, self.versions[name])
            if key in self.made:
                return self.made[key]
            return zlib.decompress(self._tile_path(key).read_bytes())
        rows, cols = slice(ty * TILE, (ty + 1) * TILE), slice(tx * TILE, (tx + 1) * TILE)
        if k == 0:
            v = self.read(name, rows, cols)
            return pack(v, np.abs(v))
        a = np.asarray(self.level(name, k)[rows, cols])
        return pack(a[..., 0], np.sqrt(np.maximum(a[..., 1], 0)))

    def value(self, name: str, i: int, j: int) -> float | None:
        if not self.streaming(name) and not self.want(name):
            return None
        return float(self.read(name, slice(i, i + 1), slice(j, j + 1))[0, 0])

    def patch(self, name: str, rows: tuple[int, int], cols: tuple[int, int], values: np.ndarray | None) -> int:
        """Write edited values over a region (None takes the last patch back); exact pyramids are rebuilt,
        streamed tiles are remade with the edits written over the rows they read."""
        with self.locks[name]:
            if values is None:
                self.patches[name].pop()
            else:
                self.patches[name].append((*rows, *cols, np.asarray(values, np.float32)))
            version = self.versions[name] + 1
            if self.patches[name] and not self.streaming(name):
                (self.dir / "edited").mkdir(parents=True, exist_ok=True)
                self.build(name, version)
            self.versions[name] = version
            for key in [k for k in self.levels if k.startswith(f"{name}#")]:
                del self.levels[key]
            return version

    def progress(self) -> dict:
        """How much work is waiting: tiles and pyramids queued, row ranges being read."""
        return {"jobs": len(self.jobs), "reads": len(self.inflight)}
