"""Frozen, question-paired inference conditional on each training seed."""

from statistics import mean, stdev

import numpy as np

from ..trainers.pilot_report import _paired_greedy
from .metrics import summarize


def lengths(items: list[dict]) -> dict:
    result = {}
    for name, flag in (("all", None), ("correct", True), ("wrong", False)):
        values = [x["generated_tokens"] for x in items if flag is None or x["correctness"] == flag]
        result[name] = (dict(n=len(values), mean=mean(values), median=float(np.median(values)),
                             p95=float(np.quantile(values, .95))) if values else dict(n=0))
    return result


def variation(values: list[float]) -> dict:
    return dict(mean=mean(values), sd=stdev(values))


def compare(arms: dict, methods: list[str], seeds: list[int], bootstrap_seed: int) -> dict:
    """Do not pool seeds, samples, or tasks. Match both IDs and strata."""
    if set(arms) != {f"{m}-s{s}" for m in methods for s in seeds}:
        raise ValueError("Incomplete test matrix")
    metrics, flags = {}, {}
    reference = None
    for key, records in arms.items():
        current = {x["id"]: (x["task"], x["difficulty_bin"]) for x in records}
        if reference is not None and reference != current:
            raise ValueError("Mismatched question IDs or strata")
        reference = current
        stats = summarize(records)
        stats["greedy"]["lengths"] = lengths([r["greedy"] for r in records])
        stats["sampled"]["lengths"] = lengths([a for r in records for a in r["samples"]])
        metrics[key] = stats
        flags[key] = {x["id"]: x["greedy"]["correctness"] for x in records}
        values = [flags[key][k] for k in sorted(flags[key])]
        draws = np.random.default_rng(bootstrap_seed).choice(values, size=(2000, len(values))).mean(axis=1)
        stats["greedy"]["question_ci95"] = np.quantile(draws, [.025, .975]).tolist()
    paired = {str(s): _paired_greedy(flags[f"s0-s{s}"], flags[f"s3-s{s}"], bootstrap_seed)
              for s in seeds}
    deltas = [x["s3_minus_s0"] for x in paired.values()]
    consistent = min(deltas) > 0 or max(deltas) < 0
    crosses = any(lo <= 0 <= hi for lo, hi in (x["question_ci95"] for x in paired.values()))
    summary = {}
    for method in methods:
        runs = [metrics[f"{method}-s{s}"] for s in seeds]
        summary[method] = {f"{mode}_{name}": variation([r[mode][name] for r in runs])
                           for mode in ("greedy", "sampled")
                           for name in ("format_rate", "length_limit_rate", "generated_tokens",
                                        *(["accuracy"] if mode == "greedy" else ["pass_at_1", "pass_at_4"]))}
    return dict(methods=metrics, by_method=summary, paired_greedy=paired, delta=variation(deltas),
                direction_consistent=consistent, any_ci_includes_zero=crosses,
                uncertain=not consistent or crosses)
