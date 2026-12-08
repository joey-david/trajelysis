"""Choose the prefixes of a trace at which the model is resampled.

A cut ``p`` is a prefix length in generated tokens: the model is shown the
prompt plus ``token_ids[:p]``. Cuts sit on line or sentence ends inside the
reasoning span, spread evenly in token time, and always include ``0`` (no
reasoning yet) and the end of the reasoning span.
"""

from __future__ import annotations

import re

import numpy as np

_SENTENCE_END = re.compile(r"[.?!:]\s*$")


def think_end_index(token_ids: list[int], think_end_id: int | None) -> int | None:
    if think_end_id is None or think_end_id not in token_ids:
        return None
    return token_ids.index(think_end_id)


def boundary_positions(pieces: list[str]) -> list[int]:
    """Prefix lengths that end on a newline or a sentence end."""
    out = []
    for i, piece in enumerate(pieces):
        nxt = pieces[i + 1] if i + 1 < len(pieces) else "\n"
        if "\n" in piece:
            out.append(i + 1)
        elif _SENTENCE_END.search(piece) and (nxt[:1].isspace() or nxt[:1].isupper()):
            # Skip decimals such as "3." followed by "14".
            if not (piece.rstrip().endswith(".") and nxt[:1].isdigit()):
                out.append(i + 1)
    return out


def choose_cuts(pieces: list[str], span_end: int, max_cuts: int) -> list[int]:
    """Snap ``max_cuts`` evenly spaced targets in ``[0, span_end]`` to boundaries."""
    candidates = np.array([0] + [p for p in boundary_positions(pieces) if p < span_end] + [span_end])
    targets = np.linspace(0, span_end, max(max_cuts, 2))
    nearest = candidates[np.abs(candidates[None, :] - targets[:, None]).argmin(axis=1)]
    return sorted({int(p) for p in nearest})


def trace_cuts(token_ids: list[int], tokenizer, think_end_id: int | None, max_cuts: int) -> list[int]:
    pieces = tokenizer.batch_decode([[t] for t in token_ids])
    end = think_end_index(token_ids, think_end_id)
    return choose_cuts(pieces, len(token_ids) if end is None else end, max_cuts)
