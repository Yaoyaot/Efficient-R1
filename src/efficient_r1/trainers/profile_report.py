"""Aggregate E6 round records on the critical path without averaging rank speeds."""

import json
import math
from pathlib import Path

from .profile import _digest


def summarize(path: Path, cfg: dict, size: int) -> dict:
    ranks, logs = [], []
    warm = cfg["warmup_rounds"]
    count = cfg["measured_rounds"]
    scale = path.name.startswith("scale-")
    for i in range(size):
        meta = json.loads((path / f"rank-{i}.json").read_bytes())
        rows = [json.loads(line) for line in (path / f"rank-{i}.jsonl").read_bytes().splitlines()]
        if (meta["rank"] != i or meta["world_size"] != size or meta["case"] != path.name
                or meta["stage"] != "complete" or len(rows) != warm + count
                or any(row["round"] != j for j, row in enumerate(rows, 1))):
            raise RuntimeError("Incorrect worker or incomplete timing window")
        if scale and sum(r["generated"] for r in rows) != meta["generated_including_warmup"]:
            raise RuntimeError("Generation counter mismatch")
        keys = ("generate_s", "score_s", "update_s", "wall_s") if scale else ("seconds",)
        meta["measured_seconds"] = {k: sum(r[k] for r in rows[warm:]) for k in keys}
        ranks.append(meta)
        logs.append(rows)
    if len({r["trainable_parameters"] for r in ranks}) != 1:
        raise RuntimeError("Inconsistent trainable parameters")
    result = dict(case=path.name, world_size=size, ranks=ranks, measured_rounds=count, warmup_rounds=warm)
    if not scale:
        measured = logs[0][warm:]
        tokens = sum(r["train_tokens"] for r in measured)
        seconds = sum(r["seconds"] for r in measured)
        return dict(result, scope="fixed_forward_backward", seconds=seconds, train_tokens=tokens,
                    train_tokens_per_second=tokens / seconds, lora=ranks[0]["lora"],
                    recompute=ranks[0]["recompute"], grad_norms=[r["grad_norm"] for r in measured],
                    workload_sha256=_digest([r["sha256"] for r in measured]))

    batches = []
    seconds = rollout = score = update = 0.
    generated = changed = 0
    epochs = cfg["train"]["policy_epochs"]
    for i, block in enumerate(zip(*logs, strict=True)):
        ids = {k: v for r in block for k, v in r["groups"].items()}
        if (len({r["padded_width"] for r in block}) != 1
                or len(ids) != cfg["global_groups"] or any(len(r["groups"]) * size != len(ids)
                or len(r["updates"]) != epochs for r in block)):
            raise RuntimeError("Repeated or missing global prompt group")
        tokens = sum(r["generated"] for r in block)
        for epoch in range(epochs):
            steps = [r["updates"][epoch] for r in block]
            if any(s["global_valid_tokens"] != tokens or s["valid_tokens"] != r["generated"]
                   or s["denominator"] != cfg["global_groups"] * cfg["generation"]["group_size"]
                   or not math.isclose(s["loss"], steps[0]["loss"], abs_tol=1e-6, rel_tol=1e-5)
                   or not math.isclose(s["adapter_delta_l2"], steps[0]["adapter_delta_l2"], abs_tol=1e-6)
                   for r, s in zip(block, steps)):
                raise RuntimeError("GRPO counters or updates disagree")
            changed += int(i >= warm and steps[0]["adapter_delta_l2"] > 0)
        if i >= warm:
            batches.append((ids, block[0]["padded_width"]))
            generated += tokens
            # Synchronized starts. The slowest rank may differ by phase and by round.
            seconds += max(r["wall_s"] for r in block)
            rollout += max(r["generate_s"] for r in block)
            score += max(r["score_s"] for r in block)
            update += max(r["update_s"] for r in block)
    if not changed:
        raise RuntimeError("No measured parameter updates")
    return dict(result, scope="independent_grpo_rounds", generated_tokens=generated,
                generated_including_warmup=sum(r["generated_including_warmup"] for r in ranks),
                train_tokens=epochs*generated, changed_steps=changed, steps=epochs*count,
                workload_sha256=_digest(batches), wall_s=seconds, generate_s=rollout,
                tape_sha256=_digest([r["tape"] for r in logs[0][warm:]]) if size == 1 else None,
                score_s=score, update_s=update, rollout_tokens_per_second=generated/rollout,
                e2e_tokens_per_second=generated/seconds, update_tokens_per_second=epochs*generated/update,
                measured_device_hours=seconds*size/3600 if "gpu" in ranks[0] else None)


def compare(results: dict) -> None:
    """Only publish ratios after verifying matching workloads."""
    base = results["scale-1"]
    for key, case in results.items():
        if key.startswith("scale-"):
            if (case["workload_sha256"] != base["workload_sha256"]
                    or case["generated_tokens"] != base["generated_tokens"]):
                raise RuntimeError("Scaling examples differ. Withholding speedup.")
            case["speedup"] = base["wall_s"] / case["wall_s"]
            case["parallel_efficiency"] = case["speedup"] / case["world_size"]
        else:
            if (case["workload_sha256"] != base["tape_sha256"]
                    or case["train_tokens"] != base["generated_tokens"]):
                raise RuntimeError("Gradient probes must use identical action tapes")
            if case["recompute"]:
                plain = results[key.replace("-gc", "-plain")]
                if not all(math.isclose(a, b, rel_tol=1e-4, abs_tol=1e-6)
                           for a, b in zip(plain["grad_norms"], case["grad_norms"], strict=True)):
                    raise RuntimeError("Activation checkpointing changed the gradient norm")
                case["time_over_plain"] = case["seconds"] / plain["seconds"]
