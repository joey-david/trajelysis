"""JSONL helpers and the on-disk layout of a run.

A run folder holds one stage per subfolder. Stages that may run as several
GPU shards write ``part-XX.jsonl`` files; readers merge every part.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def iter_parts(folder: str | Path) -> Iterator[dict[str, Any]]:
    """Yield rows from every ``part-*.jsonl`` file in a stage folder."""
    for path in sorted(Path(folder).glob("part-*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def append_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def finite(data: Any) -> Any:
    """Replace NaN and infinities with None: JSON has no such numbers and browsers reject them."""
    if isinstance(data, float):
        return data if math.isfinite(data) else None
    if isinstance(data, dict):
        return {k: finite(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [finite(v) for v in data]
    return data


def write_json(path: str | Path, data: Any, *, indent: int | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(finite(data), ensure_ascii=False, indent=indent, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def read_json(path: str | Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def part_path(folder: str | Path, shard: tuple[int, int]) -> Path:
    """Return the part file a shard ``(index, count)`` appends to."""
    return Path(folder) / f"part-{shard[0]:02d}.jsonl"


def parse_shard(text: str | None) -> tuple[int, int]:
    """Parse ``"i/n"`` into ``(i, n)``; ``None`` means a single shard."""
    if not text:
        return 0, 1
    index, count = (int(x) for x in text.split("/"))
    if not 0 <= index < count:
        raise ValueError(f"shard index must be in [0, {count}): {text}")
    return index, count
