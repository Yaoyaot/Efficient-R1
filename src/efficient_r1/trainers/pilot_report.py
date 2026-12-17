"""Reconcile action IDs, global reservations and both GRPO epochs before reporting cost."""

from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from ..evaluation.metrics import summarize
from ..utils.checkpoint import read_last
from ..utils.config import MAIN_TASKS


def _lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def audit(root: Path, cfg: dict) -> dict:
    n = cfg["world_size"]
    train, gen = cfg["train"], cfg["generation"]
    paths = [root / f"rank-{r}" for r in range(n)]
    ranks = [json.loads((path / "summary.json").read_bytes()) for path in paths]
    if len({p["final_adapter_sha256"] for p in ranks}) != 1:
        raise RuntimeError("Different final adapters across ranks")
    ledger = _lines(root / "ledger.jsonl")
    _, manifest = read_last(root)
    cursor = manifest["cursor"]
    if (hashlib.sha256((root / "ledger.jsonl").read_bytes()).hexdigest() != cursor["ledger_sha256"]
            or len(ledger) != len(ranks[0]["timings"])):
        raise RuntimeError("Ledger differs from final checkpoint or round timings")
    samples = {}
    logs = []
    for rank, path in enumerate(paths):
        logs.append(_lines(path / "steps.jsonl"))
        for sample in _lines(path / "samples.jsonl"):
            key = sample["round"], sample["prompt_id"]
            if key in samples or sample["rank"] != rank:
                raise RuntimeError("Repeated group or wrong rank")
            samples[key] = sample

    generated = accepted = steps = mixed = groups = correct = truncated = changed = 0
    warmup = cfg["sampler"]["difficulty"]["warmup_rounds"]
    tail_mixed = trained_mixed = all_correct = valid = 0
    gaps = []
    bins = {}
    ratio_error = sampling_error = 0.
    coverage = set()
    modes = Counter()
    for index, row in enumerate(ledger, 1):
        ids = row["accepted_ids"]
        if (row["round"] != index or row["rollout_version"] != steps
                or len(ids) not in (0, n) or row["skipped"] != (not ids)):
            raise RuntimeError("Incomplete global batch or wrong policy version")
        costs = {}
        for attempt in row["attempts"]:
            for group in attempt["groups"]:
                key = group["prompt_id"]
                sample = samples.pop((index, key), None)
                if sample is None:
                    raise RuntimeError("Missing charged sample")
                flags = sample["completions"]
                lengths = [len(a["token_ids"]) for a in flags]
                if (group["lengths"] != lengths or len(lengths) != gen["group_size"]
                        or sample["rollout_version"] != steps or group["policy_version"] != steps
                        or (key in ids and ids[sample["rank"]] != key)):
                    raise RuntimeError("Sample lengths, assignment or version disagree with ledger")
                costs[key] = sum(lengths)
                hits = sum(a["correctness"] for a in flags)
                mixed += int(0 < hits < len(flags))
                trained_mixed += int(key in ids and 0 < hits < len(flags))
                all_correct += int(hits == len(flags))
                valid += sum(a["validity"] for a in flags)
                tail_mixed += int(index > warmup and 0 < hits < len(flags))
                bucket = bins.setdefault(sample["difficulty_bin"], dict(groups=0, tokens=0, unique=0))
                bucket["groups"] += 1
                bucket["tokens"] += costs[key]
                bucket["unique"] += int(key not in coverage)
                if "sampling_old_abs" in sample:
                    if len(sample["sampling_old_abs"]) != costs[key]:
                        raise RuntimeError("Expected one log-prob gap per action")
                    gaps.extend(sample["sampling_old_abs"])
                correct += hits
                truncated += sum(a["finish_reason"] == "length" for a in flags)
                groups += 1
                coverage.add(key)
                sampling_error = max(sampling_error, sample["sampling_old_abs_max"])
                stats = row.get("sampler_stats", {}).get("groups", {}).get(key, {})
                modes[stats.get("mode", "uniform")] += 1
        charged = sum(costs.values())
        used = sum(costs[k] for k in ids)
        generated += charged
        accepted += used
        if ids:
            for epoch in range(1, train["policy_epochs"] + 1):
                for rank, worker in enumerate(logs):
                    step = worker[steps]
                    if (step["round"] != index or step["policy_epoch"] != epoch
                            or step["policy_version"] != steps or step["policy_step"] != steps + 1
                            or step["rollout_version"] != row["rollout_version"]
                            or step["prompt_id"] != ids[rank] or step["valid_tokens"] != costs[ids[rank]]
                            or step["global_valid_tokens"] != used or step["denominator"] != n * gen["group_size"]):
                        raise RuntimeError("Training windows disagree with accepted groups")
                    if epoch == 1:
                        ratio_error = max(ratio_error, abs(step["ratio_max"] - 1), abs(step["ratio_min"] - 1))
                changed += int(logs[0][steps]["adapter_delta_l2"] > 0)
                steps += 1
        if (row["generated"] != charged or row["accepted"] != used or row["discarded"] != charged - used
                or row["policy_step"] != steps or row["train_tokens"] != accepted * train["policy_epochs"]
                or row["accepted_tokens"] != accepted or row["budget_generated_tokens"] != generated
                or row["remaining"] != train["budget"] - generated or generated > train["budget"]):
            raise RuntimeError("Global ledger counters disagree with action IDs")
    remaining = train["budget"] - generated
    exhausted = remaining < n * gen["group_size"] * gen["max_new_tokens"]
    totals = dict(budget_generated_tokens=generated, accepted_tokens=accepted,
                  train_tokens=accepted * train["policy_epochs"])
    if (samples or any(len(worker) != steps for worker in logs) or steps != cursor["global_step"]
            or any(sum(r[k] for r in ranks) != v or cursor[k] != v for k, v in totals.items())
            or (not exhausted and len(ledger) != train["rounds"])):
        raise RuntimeError("Incomplete accounting or premature termination")

    main = cfg.get("scope") in MAIN_TASKS
    if (main or cfg.get("scope") == "budget_pilot") and (not exhausted or len(gaps) != generated):
        raise RuntimeError("Pilot requires budget stop and complete action diagnostics")
    tail = ledger[warmup:]
    durations = [t["round_s"] for t in ranks[0]["timings"][warmup:]]
    seconds = sum(durations)
    tail_tokens = sum(r["generated"] for r in tail)
    updates = train["policy_epochs"] * sum(not r["skipped"] for r in tail)
    wall = max(r["train_wall_s"] for r in ranks)
    active = max(r["active_s"] for r in ranks)
    evaluation = {k: ranks[0][k] for k in (("interim", "after") if main else ("before", "after"))}
    extra = {k: ranks[0][k] for k in ("interim_round", "interim_tokens")} if main else {}
    if main:
        used_groups = sum(len(r["accepted_ids"]) for r in ledger)
        extra.update(accepted_groups=used_groups, unused_group_rate=1 - used_groups / groups,
                     skipped_rounds=sum(r["skipped"] for r in ledger), trained_mixed_groups=trained_mixed,
                     trained_mixed_per_million=trained_mixed * 1e6 / generated,
                     all_correct_rate=all_correct / groups, all_wrong_rate=(groups - mixed - all_correct) / groups,
                     validity_rate=valid / (groups * gen["group_size"]),
                     train_coverage=len(coverage) / cfg["data"]["train_size"])
    eval_s = sum(v["seconds"] for v in evaluation.values())
    peaks = [{k: r[k] for k in ("peak_mem_allocated", "peak_mem_reserved") if k in r} for r in ranks]
    return dict(**totals, **extra, remaining=remaining, discarded_tokens=generated - accepted, rounds=len(ledger),
                stop_reason="budget" if exhausted else "round_cap", steps=steps, changed_steps=changed,
                groups=groups, unique_prompts=len(coverage), modes=dict(modes), mixed_groups=mixed,
                mixed_per_million=mixed * 1e6 / generated, zero_variance_rate=1 - mixed / groups,
                correctness=correct / (groups * gen["group_size"]), trunc_rate=truncated / (groups * gen["group_size"]),
                first_ratio_max_deviation=ratio_error, sampling_old_abs_max=sampling_error,
                train_wall_s=wall, generated_tokens_per_second=generated / wall,
                post_warmup_updates=updates, post_warmup_seconds=seconds,
                post_warmup_tokens_per_second=tail_tokens / seconds if tail else None,
                post_warmup_round_s_p95=float(np.quantile(durations, .95)) if tail else None,
                post_warmup_mixed_groups=tail_mixed, post_warmup_tokens=tail_tokens,
                post_warmup_mixed_per_million=tail_mixed * 1e6 / tail_tokens if tail else None,
                sampling_old_abs_mean=mean(gaps) if gaps else None,
                sampling_old_abs_p99=float(np.quantile(gaps, .99)) if gaps else None,
                training_by_bin=bins,
                evaluation=evaluation, eval_seconds=eval_s,
                eval_tokens=sum(v[m]["generated_tokens"] for v in evaluation.values() for m in ("greedy", "sampled")),
                active_s=active, gpu_hours=n * active / 3600 if manifest["identity"]["device_type"] == "cuda" else None,
                rank_peaks=peaks, final_adapter_sha256=ranks[0]["final_adapter_sha256"],
                status="PASS" if (main or updates >= 20) and mixed and changed and ratio_error <= cfg["loss"]["eps_low"]
                else "REVIEW")


def _paired_greedy(s0: dict, s3: dict, seed: int) -> dict:
    """Bootstrap matched questions, conditional on this single training seed."""
    if not s0 or s0.keys() != s3.keys():
        raise ValueError("Validation IDs differ between methods")
    delta = np.array([int(s3[k]) - int(s0[k]) for k in sorted(s0)])
    draws = np.random.default_rng(seed).choice(delta, size=(2000, len(delta))).mean(axis=1)
    return dict(questions=len(delta), s3_only=int((delta == 1).sum()), s0_only=int((delta == -1).sum()),
                s3_minus_s0=float(delta.mean()), question_ci95=np.quantile(draws, [.025, .975]).tolist(),
                bootstrap_seed=seed, draws=len(draws))


def _comparison(root, cfg, arms):
    baseline = None
    final = {}
    for method in ("s0", "s3"):
        for label in ("before", "after"):
            records = [row for i in range(cfg["world_size"])
                       for row in json.loads((root / method / f"rank-{i}" / f"{label}.json").read_bytes())]
            expected = dict(arms[method]["evaluation"][label])
            expected.pop("seconds")
            if len(records) != cfg["data"]["val_size"] or summarize(records) != expected:
                raise RuntimeError("Validation predictions disagree with summary")
            flags = {r["id"]: r["greedy"]["correctness"] for r in records}
            if baseline is None:
                baseline = flags
            if flags.keys() != baseline.keys() or (label == "before" and flags != baseline):
                raise RuntimeError("Different validation IDs or initial greedy predictions")
            if label == "after":
                final[method] = flags
    return _paired_greedy(final["s0"], final["s3"], cfg["eval_seed"])


def combine(root: Path, cfg: dict, methods: tuple[str, ...]) -> dict:
    arms = {m: json.loads((root / m / "summary.json").read_bytes()) for m in methods}
    warmup = cfg["sampler"]["difficulty"]["warmup_rounds"]
    if len(arms) == 2:
        draws = [[row["accepted_ids"] for row in _lines(root / m / "ledger.jsonl")[:warmup]] for m in methods]
        if draws[0] != draws[1]:
            raise RuntimeError("S0 and S3 warmup prompts diverged")
    _, manifest = read_last(root / methods[0])
    identity = manifest["identity"]
    scope = cfg.get("scope", "calibration")
    extra = {}
    if scope == "budget_pilot":
        if any(a["stop_reason"] != "budget" for a in arms.values()):
            raise RuntimeError("Both methods must finish under the generation budget")
        extra = dict(session_minutes=cfg["session_minutes"], paired_greedy=_comparison(root, cfg, arms))
    return dict(json.loads((root / "run.json").read_bytes()), scope=scope, frozen=False, **extra,
                world_size=cfg["world_size"], backend=cfg["backend"], torch=str(torch.__version__),
                peft=identity["peft"], transformers=identity["transformers"], verifier=cfg["verifier"],
                model=cfg["models"][0]["id"], initial_adapter_sha256=identity["reference_sha256"],
                train_sha256=cfg["train_sha256"], val_sha256=cfg["val_sha256"], data=cfg["data"],
                train=cfg["train"], generation=cfg["generation"], sampler=cfg["sampler"], methods=arms,
                eval_seed=cfg["eval_seed"], eval_generation=cfg["eval_generation"], loss=cfg["loss"],
                checkpoint_every=cfg["checkpoint_every"],
                status="PASS" if all(a["status"] == "PASS" for a in arms.values()) else "REVIEW")
