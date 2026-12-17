"""Question-weighted metrics for the fixed greedy + four samples protocol."""

from collections import Counter, defaultdict
from math import comb
from statistics import mean


def pass_at_k(n: int, c: int, k: int) -> float:
    """Probability that a uniform subset of k of n answers includes a success."""
    if any(type(x) is not int for x in (n, c, k)) or not (0 <= c <= n and 1 <= k <= n):
        raise ValueError("Expected integers with 0 <= c <= n and 1 <= k <= n")
    total = comb(n, k)
    return (total - comb(n - c, k)) / total


def _rates(outputs: list[dict]) -> dict:
    return {
        "format_rate": mean(x["validity"] for x in outputs),
        "length_limit_rate": mean(x["finish_reason"] == "length" for x in outputs),
        "generated_tokens": sum(x["generated_tokens"] for x in outputs),
        "reasons": dict(Counter(x["reason"] for x in outputs)),
    }


def summarize(records: list[dict]) -> dict:
    """Aggregate one validation split. Never discard incomplete or invalid answers."""
    if not records or len({row["id"] for row in records}) != len(records):
        raise ValueError("Expected nonempty records with unique question IDs")
    if len({row["task"] for row in records}) != 1:
        raise ValueError("Summarize tasks separately")
    buckets = defaultdict(list)
    counts = []
    for row in records:
        if len(row["samples"]) != 4:
            raise ValueError("Expected exactly four samples per question")
        for item in [row["greedy"], *row["samples"]]:
            if (type(item["correctness"]) is not bool or type(item["validity"]) is not bool
                    or (item["correctness"] and not item["validity"])):
                raise ValueError("Invalid verification flags")
        buckets[row["difficulty_bin"]].append(row["greedy"]["correctness"])
        counts.append(sum(x["correctness"] for x in row["samples"]))

    greedy = [row["greedy"] for row in records]
    samples = [x for row in records for x in row["samples"]]
    return {
        "questions": len(records),
        "greedy": {"accuracy": mean(x["correctness"] for x in greedy), **_rates(greedy)},
        "sampled": {
            "pass_at_1": mean(pass_at_k(4, c, 1) for c in counts),
            "pass_at_4": mean(pass_at_k(4, c, 4) for c in counts),
            "groups_by_correct_count": [counts.count(i) for i in range(5)],
            "all_wrong_rate": counts.count(0) / len(counts),
            "mixed_rate": mean(0 < c < 4 for c in counts),
            "all_correct_rate": counts.count(4) / len(counts),
            **_rates(samples),
        },
        "greedy_by_bin": {key: {"questions": len(flags), "accuracy": mean(flags)}
                          for key, flags in sorted(buckets.items())},
    }
