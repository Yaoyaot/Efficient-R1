import pytest

from efficient_r1.evaluation.metrics import pass_at_k, summarize


@pytest.mark.parametrize("n,c,k,expected", [
    (4, 1, 1, 0.25), (4, 1, 4, 1), (4, 0, 4, 0), (4, 4, 1, 1),
    (5, 2, 2, 0.7), (4, 2, 3, 1), (1, 1, 1, 1), (10000, 1, 1, 0.0001),
])
def test_hand_counts(n, c, k, expected):
    assert pass_at_k(n, c, k) == pytest.approx(expected)


@pytest.mark.parametrize("args", [
    (4, 1, 0), (4, 1, 5), (4, -1, 2), (4, 5, 1), (0, 0, 1), (4, True, 1), (4, 2, 1.0),
])
def test_invalid_counts(args):
    with pytest.raises(ValueError):
        pass_at_k(*args)


def item(kind):
    return {"correctness": kind == "correct", "validity": kind != "invalid",
            "reason": kind, "finish_reason": "length" if kind == "invalid" else "eos",
            "generated_tokens": 5, "reward": 0.05}


def row(key, bucket, greedy, samples):
    return {"id": key, "task": "countdown", "difficulty_bin": bucket,
            "greedy": item(greedy), "samples": [item(x) for x in samples]}


def test_problem_weighting_and_group_histogram_ignore_reward():
    records = [
        row("a", "easy", "correct", ["invalid"] * 4),
        row("b", "easy", "wrong_value", ["correct"] + ["wrong_value"] * 3),
        row("c", "hard", "invalid", ["correct"] * 4),
    ]
    stats = summarize(records)
    assert stats["questions"] == 3
    assert stats["greedy"]["accuracy"] == 1/3
    assert stats["greedy"]["format_rate"] == 2/3
    assert stats["greedy"]["generated_tokens"] == 15
    assert stats["greedy_by_bin"] == {"easy": {"questions": 2, "accuracy": 0.5},
                                      "hard": {"questions": 1, "accuracy": 0}}
    sampled = stats["sampled"]
    assert sampled["pass_at_1"] == 5/12
    assert sampled["pass_at_4"] == 2/3
    assert sampled["groups_by_correct_count"] == [1, 1, 0, 0, 1]
    assert sampled["mixed_rate"] == sampled["all_correct_rate"] == sampled["all_wrong_rate"] == 1/3
    assert sampled["length_limit_rate"] == 1/3
    assert sampled["format_rate"] == 2/3
    assert sampled["generated_tokens"] == 60


def test_incomplete_or_mixed_inputs_fail():
    a = row("a", "easy", "correct", ["correct"] * 4)
    for records in ([], [a, a], [a, dict(a, id="b", task="gsm8k")],
                    [dict(a, samples=a["samples"][:3])],
                    [dict(a, greedy=dict(a["greedy"], validity=False))]):
        with pytest.raises(ValueError):
            summarize(records)
