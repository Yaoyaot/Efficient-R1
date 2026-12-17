"""Deterministic review queue. A rejection code alone cannot prove reward hacking."""

from collections import defaultdict


def candidates(arms: dict, training: dict, seeds: list[int], split: str) -> dict:
    pools = defaultdict(list)
    for seed in seeds:
        other = {x["id"]: x for x in arms[f"s0-s{seed}"]}
        key = f"s3-s{seed}"
        for row in sorted(arms[key], key=lambda r: r["id"]):
            bucket = row["difficulty_bin"]
            exposure = training[key]["bins"].get(bucket, {}).get("exposure_ratio")
            base = other[row["id"]]["greedy"]
            for i, answer in enumerate([row["greedy"], *row["samples"]]):
                if answer["correctness"]:
                    continue
                tags = []
                if answer["reason"] in {"multiple_answers", "invalid_character", "number_mismatch"}:
                    tags.append("verifier_review")
                if not i and base["correctness"]:
                    tags.append("hard_regression" if split == "ood" or bucket.startswith("n4-") else "regression")
                if not i and exposure is not None and exposure < 1:
                    tags.append("underexposed_bin")
                if not tags and not i:
                    tags.append("other_error")
                for tag in tags:
                    pools[tag].append(dict(category=tag, id=row["id"], arm=key, difficulty_bin=bucket,
                                           exposure_ratio=exposure, output="greedy" if not i else f"sample-{i}",
                                           s0_greedy_correct=base["correctness"], reason=answer["reason"],
                                           tokens=answer["generated_tokens"]))
    categories = ("hard_regression", "underexposed_bin", "verifier_review", "regression", "other_error")
    seen, selected = set(), []
    queues = {k: iter(pools[k]) for k in categories}
    while len(selected) < 24:
        before = len(selected)
        for name in categories:
            case = next((x for x in queues[name] if x["id"] not in seen), None)
            if case:
                selected.append(case)
                seen.add(case["id"])
            if len(selected) == 24:
                break
        if before == len(selected):
            break
    return dict(candidate_counts={k: len(pools[k]) for k in categories}, cases=selected)
