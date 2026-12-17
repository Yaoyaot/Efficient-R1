from copy import deepcopy

import pytest

from efficient_r1.evaluation.bootstrap import compare
from efficient_r1.evaluation.error_analysis import candidates


def record(index, correct):
    def answer(hit):
        return dict(correctness=hit, validity=hit, finish_reason="eos", generated_tokens=1 if hit else 2,
                    reason="correct" if hit else "multiple_answers")
    return dict(id=str(index), task="countdown", difficulty_bin="n4-a", greedy=answer(correct),
                samples=[answer(True)] + [answer(False) for _ in range(3)])


def matrix():
    return {f"{m}-s{s}": [record(i, m == "s0" or (s == 123 and i == 0)) for i in range(4)]
            for m in ("s0", "s3") for s in (123, 2026)}


def stats(arms):
    return compare(arms, ["s0", "s3"], [123, 2026], 314159)


def test_paired_question_not_sample_and_seed_sd():
    arms = matrix()
    report = stats(arms)
    arms["s3-s123"].reverse()
    assert report == stats(arms)
    assert report["paired_greedy"]["2026"]["question_ci95"] == [-1., -1.]
    pair = report["paired_greedy"]["123"]
    assert (pair["s0_only"], pair["s3_only"], pair["draws"]) == (3, 0, 2000)
    assert report["delta"] == pytest.approx(dict(mean=-.875, sd=.25 / 2**.5))
    assert report["by_method"]["s3"]["sampled_pass_at_1"]["mean"] == .25
    assert report["by_method"]["s3"]["sampled_pass_at_4"]["mean"] == 1.
    assert report["methods"]["s0-s123"]["greedy"]["lengths"]["wrong"] == {"n": 0}
    assert report["methods"]["s3-s123"]["sampled"]["lengths"]["all"]["mean"] == 1.75


def test_direction_and_zero():
    arms = matrix()
    arms["s0-s2026"], arms["s3-s2026"] = arms["s3-s2026"], arms["s0-s2026"]
    assert stats(arms)["uncertain"] and not stats(arms)["direction_consistent"]
    arms["s0-s123"] = deepcopy(arms["s3-s123"])
    assert stats(arms)["any_ci_includes_zero"]


@pytest.mark.parametrize("field", ["id", "difficulty_bin", "task"])
def test_strict_pairs(field):
    arms = matrix()
    arms["s3-s123"][0][field] = "other"
    with pytest.raises(ValueError):
        stats(arms)


def test_no_missing_or_duplicate():
    arms = matrix()
    del arms["s0-s123"]
    with pytest.raises(ValueError):
        stats(arms)
    with pytest.raises(ValueError):
        stats({key: rows + rows[:1] for key, rows in matrix().items()})


def test_review_balanced_without_duplicate_ids():
    arms = {key: [record(i, key.startswith("s0")) for i in range(27)] for key in matrix()}
    training = {key: dict(bins={"n4-a": dict(exposure_ratio=.5)}) for key in arms}
    result = candidates(arms, training, [123, 2026], "test")
    assert len({c["id"] for c in result["cases"]}) == 24
    assert {c["category"] for c in result["cases"]} == {"hard_regression", "underexposed_bin", "verifier_review"}
    assert result["candidate_counts"]["underexposed_bin"] == 54
