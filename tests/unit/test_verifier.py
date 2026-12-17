"""R0 checks using independently specified examples, never a model or the official test split."""

import json
from pathlib import Path

import pytest

from efficient_r1.rewards.verifier import MAX_COMPLETION, verify
from scripts.audit_verifier import check_review


CASES = Path(__file__).parents[1] / "regression/verifier_cases.jsonl"
EXAMPLES = [json.loads(line) for line in CASES.read_bytes().splitlines()]
COUNTDOWN = {"task": "countdown", "numbers": [2, 3, 4], "target": 14}
GSM = {"task": "gsm8k", "answer": "72"}


@pytest.mark.parametrize("case", EXAMPLES, ids=[row["id"] for row in EXAMPLES])
def test_r0_examples(case):
    expected = case["expected"]
    result = verify(case, case["completion"], finish_reason=case["finish_reason"])
    assert result.reason == expected
    assert result.finish_reason == case["finish_reason"]
    assert result.validity is (expected in {"correct", "wrong_value"})
    assert result.correctness is (expected == "correct")
    assert result.reward == (1.0 if expected == "correct" else 0.0)
    assert (result.parsed_answer is not None) == result.validity


def test_audit_coverage():
    assert len({case["id"] for case in EXAMPLES}) == len(EXAMPLES) >= 100
    for task in ("countdown", "gsm8k"):
        reasons = {case["expected"] for case in EXAMPLES if case["task"] == task}
        assert {"correct", "wrong_value", "multiple_answers", "missing_final_line"} <= reasons


def test_reference_solution_is_not_used_as_a_string_match():
    row = {**COUNTDOWN, "answer": "14", "solution": "2*(3+4)"}
    assert verify(row, "Answer: (4+3)*2").parsed_answer == "14"
    assert verify(row, "Answer: 14").reason == "number_mismatch"
    assert verify(row, "Answer: 2/(3+4)").parsed_answer == "2/7"


def test_input_is_never_executed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sample = "Answer: open('side-effect', 'w').write('x')"
    assert verify(COUNTDOWN, sample).reward == 0
    assert not (tmp_path / "side-effect").exists()
    assert verify(COUNTDOWN, "Answer: 2**99999999").reason == "unsupported_node"


def test_completion_limit_and_partial_generation():
    suffix = "\nAnswer: 72"
    text = "a" * (MAX_COMPLETION - len(suffix)) + suffix
    assert verify(GSM, text).correctness
    assert verify(GSM, "a" + text).reason == "completion_too_long"
    assert verify(GSM, "Answer: 7", finish_reason="length").reason == "wrong_value"
    assert verify(GSM, "Answer: 72", finish_reason="error").reason == "generation_error"


def test_regrouped_numerals_and_fractional_comparison():
    row = {"task": "gsm8k", "answer": "-1,250.25"}
    assert verify(row, "Answer: -5001/4").correctness
    assert not verify(row, "Answer: -1250.25000000000001").correctness
    assert not verify(row, "Answer: -1,250.25 and 0").validity


def test_invalid_task_data_is_not_a_negative_reward():
    with pytest.raises(ValueError, match="metadata"):
        verify({**COUNTDOWN, "numbers": [2, True, 4]}, "")
    with pytest.raises(ValueError, match="Unsupported"):
        verify({"task": "unknown"}, "")
    with pytest.raises(ValueError, match="denominator"):
        verify({**GSM, "answer": "1/0"}, "Answer: 1")
    with pytest.raises(ValueError, match="finish_reason"):
        verify(GSM, "Answer: 72", finish_reason="unknown")


def test_review_recounts_missing_and_disputed_cases_without_trusting_totals():
    summary = {"version": "fixture", "rows": [
        {"id": "one", "machine": {"validity": True, "reason": "correct"}},
        {"id": "two", "machine": {"validity": False, "reason": "empty"}},
    ]}
    report = {**summary, "pending": [], "disagreements": [], "reviews": {"one": {"choice": "wrong_value"}}}
    pending, differences = check_review(summary, report)
    assert pending == ["one", "two"] and set(differences) == {"one"}
    report["reviews"]["one"]["note"] = "Review discrepancy"
    report["reviews"]["two"] = {"choice": "invalid"}
    assert check_review(summary, report) == ([], differences)
    report["reviews"]["one"] = {"choice": "correct"}
    assert check_review(summary, report) == ([], {})
    with pytest.raises(ValueError, match="match"):
        check_review(summary, {**report, "version": "stale"})
    with pytest.raises(ValueError, match="known case IDs"):
        check_review(summary, {**report, "reviews": {"extra": {}}})
