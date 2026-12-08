"""Read final answers out of generated text and group equivalent ones.

Four answer kinds cover most reasoning benchmarks:

``boxed``    last ``\\boxed{...}`` (LaTeX maths, compared with math-verify)
``numeric``  last number, compared as a float
``choice``   a single option letter A-J
``regex``    the last match of ``task.answer_regex``
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

NO_ANSWER = "∅"
NUMBER = r"-?\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?"


def answer_region(text: str, think_end: str | None) -> str:
    """The part of a completion after the reasoning span, if it was closed."""
    if think_end and think_end in text:
        return text.rsplit(think_end, 1)[1]
    return text


def last_boxed(text: str) -> str | None:
    """Contents of the last ``\\boxed{...}``, with nested braces balanced."""
    start = max(text.rfind("\\boxed{"), text.rfind("\\fbox{"))
    if start < 0:
        return None
    i = text.index("{", start) + 1
    depth = 1
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i:j].strip()
    return None


def extract(text: str, task: dict[str, Any]) -> str | None:
    """Extract the final answer of a full completion."""
    kind = task.get("answer", "boxed")
    region = answer_region(text, task.get("think_end"))
    if kind == "regex":
        matches = re.findall(task["answer_regex"], region, re.S)
        if not matches:
            return None
        last = matches[-1]
        return (last[-1] if isinstance(last, tuple) else last).strip()
    boxed = last_boxed(region)
    if kind == "boxed":
        if boxed is not None:
            return boxed
        match = re.findall(r"answer is[:\s]*\$?([^\n$]+?)\$?(?:\.|\n|$)", region)
        return match[-1].strip() if match else None
    if kind == "numeric":
        source = boxed if boxed is not None else region
        numbers = re.findall(NUMBER, source)
        return numbers[-1].replace(",", "") if numbers else None
    if kind == "choice":
        source = boxed if boxed is not None else region
        match = re.findall(r"(?:answer is|Answer:)\s*\(?([A-J])\b", source) or re.findall(
            r"^\s*\(?([A-J])\)?\s*$", source, re.M
        )
        return match[-1] if match else None
    raise ValueError(f"unknown answer kind {kind!r}")


def forced_suffix(task: dict[str, Any]) -> str:
    """Text appended to a reasoning prefix to make the model answer at once."""
    if task.get("forced_suffix"):
        return str(task["forced_suffix"])
    close = f"\n\nI have to give my final answer now.\n{task['think_end']}\n\n" if task.get("think_end") else "\n\n"
    kind = task.get("answer", "boxed")
    if kind == "choice":
        return close + "The answer is ("
    if kind == "numeric":
        return close + "Answer: "
    return close + "The final answer is $\\boxed{"


def extract_forced(completion: str, task: dict[str, Any]) -> str | None:
    """Read the answer from text produced right after :func:`forced_suffix`."""
    kind = task.get("answer", "boxed")
    if kind == "choice":
        match = re.match(r"\s*([A-J])", completion)
        return match.group(1) if match else None
    if kind == "numeric":
        match = re.search(NUMBER, completion)
        return match.group(0).replace(",", "") if match else None
    if kind == "regex":
        return extract(completion, {**task, "think_end": None})
    # The suffix opened ``\boxed{``: read up to the brace that closes it.
    return last_boxed("\\boxed{" + completion)


# --------------------------------------------------------------------------
# Equivalence


_STRIP = [
    "\\left", "\\right", "\\!", "\\,", "\\;", "\\:", "\\ ", "$", "^\\circ",
    "^{\\circ}", "\\%", "%", "\\displaystyle",
]


def canonical(answer: str | None, kind: str = "boxed") -> str:
    """A cheap normal form; equal normal forms are always the same answer."""
    if answer is None:
        return NO_ANSWER
    s = str(answer).strip()
    if kind == "choice":
        return s.strip("() .").upper()[:1] or NO_ANSWER
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:mathrm|mathbf|textbf)\{([^{}]*)\}", r"\1", s)
    for token in _STRIP:
        s = s.replace(token, "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\s+", "", s).rstrip(".").replace("{,}", "")
    if re.fullmatch(NUMBER, s):
        s = s.replace(",", "")
        try:
            value = float(s)
            s = str(int(value)) if value.is_integer() and abs(value) < 1e15 else repr(value)
        except ValueError:
            pass
    return s or NO_ANSWER


@lru_cache(maxsize=200_000)
def _parsed(s: str):
    from math_verify import parse

    return parse(f"${s}$")


@lru_cache(maxsize=500_000)
def equivalent(a: str, b: str, kind: str = "boxed") -> bool:
    """Whether two canonical answers denote the same value."""
    if a == b:
        return True
    if NO_ANSWER in (a, b) or kind == "choice":
        return False
    try:
        return abs(float(a) - float(b)) <= 1e-6 * max(1.0, abs(float(b)))
    except ValueError:
        pass
    if kind in ("boxed", "regex"):
        try:
            from math_verify import verify

            return bool(verify(_parsed(a), _parsed(b)))
        except Exception:  # math-verify missing or a parse it cannot handle
            return False
    return False


def group_answers(answers: list[str | None], gold: str | None, kind: str) -> dict[str, Any]:
    """Assign every answer to an equivalence class.

    Returns ``{"classes": [label...], "index": {canonical: class}, "gold": class}``.
    Class labels are the first canonical form seen; the gold answer, when
    given, always founds class 0 so colours stay stable across views.
    """
    labels: list[str] = []
    index: dict[str, int] = {}

    def assign(raw: str | None) -> int:
        key = canonical(raw, kind)
        if key not in index:
            match = next((c for c, rep in enumerate(labels) if equivalent(key, rep, kind)), None)
            if match is None:
                labels.append(key)
                match = len(labels) - 1
            index[key] = match
        return index[key]

    gold_class = assign(gold) if gold is not None else None
    for raw in answers:
        assign(raw)
    return {"classes": labels, "index": index, "gold": gold_class}
