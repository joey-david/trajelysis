"""Load benchmark rows and normalise them to ``{id, question, gold_answer}``."""

from __future__ import annotations

import hashlib
import random
from typing import Any

from trajelysis.io import read_jsonl


def load_dataset_rows(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Load the configured dataset; ``sources: [...]`` concatenates several, each with its own options."""
    if cfg.get("sources"):
        base = {k: v for k, v in cfg.items() if k != "sources"}
        return [item for source in cfg["sources"] for item in load_source({**base, **source})]
    return load_source(cfg)


def load_source(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Load, filter, normalise, shuffle and slice one dataset."""
    if cfg.get("source") == "jsonl":
        rows = read_jsonl(cfg["path"])
    else:
        from datasets import load_dataset

        rows = [
            dict(row)
            for row in load_dataset(
                cfg["path"], cfg.get("name"), split=cfg.get("split", "test"),
                revision=cfg.get("revision"),
            )
        ]

    for key, accepted in (cfg.get("filters") or {}).items():
        accepted = accepted if isinstance(accepted, list) else [accepted]
        rows = [row for row in rows if row.get(key) in accepted]

    adapter = ADAPTERS[cfg.get("adapter", "plain")]
    items = [adapter(row, i) for i, row in enumerate(rows)]
    items = [item for item in items if item["gold_answer"] not in (None, "")]
    if cfg.get("id_prefix"):  # keeps ids unique when several sources are mixed
        items = [{**item, "id": f"{cfg['id_prefix']}{item['id']}"} for item in items]

    if cfg.get("shuffle_seed") is not None:
        random.Random(int(cfg["shuffle_seed"])).shuffle(items)
    if cfg.get("sample_ids"):
        wanted = {str(x) for x in cfg["sample_ids"]}
        items = [item for item in items if item["id"] in wanted]
    offset = int(cfg.get("sample_offset", 0))
    limit = cfg.get("sample_limit")
    return items[offset : None if limit is None else offset + int(limit)]


def _item(id_: Any, question: Any, gold: Any, row: dict[str, Any]) -> dict[str, Any]:
    meta = {k: v for k, v in row.items() if isinstance(v, (str, int, float, bool))}
    return {"id": str(id_), "question": str(question), "gold_answer": gold, "meta": meta}


def plain(row: dict[str, Any], i: int) -> dict[str, Any]:
    question = row.get("question") or row.get("problem") or row.get("prompt")
    gold = row.get("gold_answer") or row.get("answer")
    gold = None if gold is None else str(gold)
    return _item(row.get("id", f"item_{i:05d}"), question, gold, row)


def math_qa(row: dict[str, Any], i: int) -> dict[str, Any]:
    """MATH-500 style rows: ``problem``, ``answer`` and an optional ``unique_id``."""
    id_ = row.get("unique_id") or row.get("id") or f"math_{i:05d}"
    return _item(str(id_).replace("/", "_").removesuffix(".json"), row["problem"], row["answer"], row)


def gsm8k(row: dict[str, Any], i: int) -> dict[str, Any]:
    gold = str(row["answer"]).split("####")[-1].strip().replace(",", "")
    return _item(f"gsm8k_{i:05d}", row["question"], gold, row)


def aime(row: dict[str, Any], i: int) -> dict[str, Any]:
    id_ = row.get("id") or row.get("problem_idx") or i
    return _item(f"aime{row.get('year', '')}_{id_}", row["problem"], str(row["answer"]), row)


def mmlu_pro(row: dict[str, Any], i: int) -> dict[str, Any]:
    options = "\n".join(f"{chr(65 + k)}. {text}" for k, text in enumerate(row["options"]))
    question = f"{row['question']}\n\n{options}"
    return _item(f"mmlupro_{row.get('question_id', i)}", question, row["answer"], row)


def gpqa(row: dict[str, Any], i: int) -> dict[str, Any]:
    choices = [(row["Correct Answer"], True)] + [
        (row[f"Incorrect Answer {k}"], False) for k in (1, 2, 3)
    ]
    # A stable shuffle keeps letters free of position bias across preparations.
    key = str(row.get("Record ID", i))
    random.Random(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)).shuffle(choices)
    gold = next(chr(65 + k) for k, (_, ok) in enumerate(choices) if ok)
    options = "\n".join(f"{chr(65 + k)}. {str(text).strip()}" for k, (text, _) in enumerate(choices))
    return _item(f"gpqa_{key}", f"{str(row['Question']).strip()}\n\n{options}", gold, row)


ADAPTERS = {
    "plain": plain,
    "math_qa": math_qa,
    "gsm8k": gsm8k,
    "aime": aime,
    "mmlu_pro": mmlu_pro,
    "gpqa": gpqa,
}
