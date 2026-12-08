import numpy as np
import pytest

from trajelysis.analysis.commitment import declared_as_answer, js_bits, js_pvalue, stable_from, written_as_result
from trajelysis.answers import canonical, equivalent, extract, extract_forced, group_answers
from trajelysis.cuts import boundary_positions, choose_cuts

TASK = {"answer": "boxed", "think_end": "</think>"}


def test_extract_reads_last_box_after_reasoning():
    text = "<think>maybe \\boxed{3}</think> so \\boxed{\\frac{1}{2}}."
    assert extract(text, TASK) == "\\frac{1}{2}"
    assert extract_forced("\\frac{3}{4}}$. Done", TASK) == "\\frac{3}{4}"
    assert extract("The answer is (C).", {"answer": "choice"}) == "C"
    assert extract("so 1,250 dollars", {"answer": "numeric"}) == "1250"


def test_equivalent_answers_share_a_class():
    groups = group_answers(["\\dfrac12", "0.5", "3", None, "\\text{3}"], "\\frac{1}{2}", "boxed")
    assert groups["gold"] == 0
    assert groups["index"][canonical("0.5")] == 0
    assert groups["index"][canonical("\\text{3}")] == groups["index"]["3"] != 0
    assert not equivalent("3", "4")


def test_cuts_skip_decimals_and_span_the_reasoning():
    pieces = ["x", " is", " 3", ".", "14", ".\n\n", "So", " y", ".", " Done", "."]
    assert 4 not in boundary_positions(pieces)  # "3." followed by "14" is a decimal
    cuts = choose_cuts(pieces, len(pieces), 4)
    assert cuts[0] == 0 and cuts[-1] == len(pieces)


def test_clock_and_divergence_math():
    assert stable_from([0.9, 0.5, 0.85, 0.9], 0.8) == 2
    assert stable_from([0.9, 0.5], 0.8) is None
    assert js_bits(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    assert js_pvalue(np.zeros(16, int), np.ones(16, int), rng) < 0.01
    assert js_pvalue(np.array([0, 1] * 8), np.array([1, 0] * 8), rng) > 0.5


def test_written_as_result_needs_a_result_position():
    assert written_as_result("so x = 12, done", ["12"])
    assert not written_as_result("there are 12 apples", ["12"])
    assert not written_as_result("x = 120", ["12"])


def test_declared_needs_an_answer_statement():
    assert declared_as_answer("So the answer is 12.", ["12"])
    assert declared_as_answer("thus \\boxed{12}", ["12"])
    assert not declared_as_answer("so x = 12, then", ["12"])


def test_select_pairs_correct_and_wrong_traces():
    from trajelysis.stages import select_traces

    items = {"a": {"gold_answer": "2"}, "b": {"gold_answer": "5"}}
    traces = [{"trace_id": f"{i}#{k}", "item_id": i, "finish": "stop", "answer": ans}
              for i, answers in (("a", ["2", "3", "2", "2"]), ("b", ["5", "5", "5", "5"])) for k, ans in enumerate(answers)]
    chosen = select_traces(traces, items, {"solve_rate": [0.1, 0.9], "per_item": 2}, "boxed")
    assert [t["answer"] for t in chosen] == ["2", "3"]  # b is always solved, so it is skipped
