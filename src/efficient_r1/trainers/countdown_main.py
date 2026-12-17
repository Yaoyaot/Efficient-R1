"""Shared E4/E5 settings and paired validation analysis. Never open test or OOD."""

import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

from ..evaluation.metrics import summarize
from ..utils.checkpoint import read_last
from ..utils.config import MAIN_TASKS, read_yaml_mapping
from .online_loop import resolve_assets
from .pilot_report import _lines, _paired_greedy, combine

PROTOCOL_SHA256 = "ac189125c4918103e94b6b31ac04c2bd037f9f61cc25f30c12a3beba30be18cc"


def _check(path: Path, expected: str) -> None:
    if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
        raise ValueError(f"Frozen input changed: {path}")


def resolve(config: dict) -> dict:
    path = Path(config["protocol"])
    _check(path, PROTOCOL_SHA256)
    plan = read_yaml_mapping(path)
    seeds = plan["seeds"]
    scope = config["algorithm"]["name"]
    name = MAIN_TASKS.get(scope)
    if name is None or config != dict(data=dict(task=name), algorithm=dict(name=scope),
                                     sampler=dict(name="matrix"), train=dict(seed=seeds[0]),
                                     protocol="configs/main_protocol.yaml"):
        raise ValueError("Expected unmodified E4/E5 matrix configuration")
    pins = {}
    for key, pin in plan["pins"].items():
        pins[key] = Path(pin["path"])
        _check(pins[key], pin["sha256"])
    task, evaluation = plan["tasks"][name], plan["evaluation"]
    threshold, = task["interim_tokens"]
    gen = {k: plan["generation"][k] for k in ("group_size", "temperature", "max_prompt_tokens", "max_new_tokens")}
    settings = {k: read_yaml_mapping(pins[k]) for k in ("post_filter", "difficulty", "bds")}
    cfg = resolve_assets(dict(
        config, scope=scope, protocol_sha256=PROTOCOL_SHA256,
        environment_lock_sha256=plan["environment_lock_sha256"], world_size=plan["world_size"],
        session_minutes=plan["session_minutes"], checkpoint_every=plan["checkpoint_every"],
        seeds=seeds, methods=task["methods"], interim_tokens=threshold,
        data=dict(task=name, mask=pins["sft_mask"].as_posix(), train_size=task["train_size"],
                  val_size=task["val_size"], subset_seed=evaluation["subset_seed"],
                  interim_val_size=evaluation["interim_val_size"]),
        start=pins["rl_start"].as_posix(), algorithm=dict(config["algorithm"], loss=pins["grpo_loss"].as_posix()),
        train=dict(plan["train"], seed=seeds[0], budget=task["budget"]), generation=gen,
        sampler=dict(config["sampler"], **settings)))
    if cfg["verifier"] != cfg["train"]["reward"] or cfg["eval_seed"] != evaluation["seed"]:
        raise ValueError("Verifier or evaluation seed differs from main-v1")
    return cfg


def check_environment(cfg: dict, size: int) -> None:
    if size != cfg["world_size"]:
        raise ValueError("E4/E5 requires four allocated GPUs")
    if hashlib.sha256(Path("requirements.lock.txt").read_bytes()).hexdigest() != cfg["environment_lock_sha256"]:
        raise ValueError("Dependency lock differs from main-v1")


def subset(val: list[dict], data: dict) -> list[dict]:
    def order(row):
        key = f"{data['subset_seed']}:{data['task']}:{row['id']}"
        return hashlib.sha256(key.encode()).hexdigest(), row["id"]

    return sorted(val, key=order)[:data["interim_val_size"]]


def _flags(path, label, rows, expected, size):
    records = []
    for rank in range(size):
        shard = json.loads((path / f"rank-{rank}" / f"{label}.json").read_bytes())
        if [(r["task"], r["id"]) for r in shard] != [(r["task"], r["id"]) for r in rows[rank::size]]:
            raise RuntimeError(f"{path.name}: unexpected validation IDs or order for {label}")
        records.extend(shard)
    if dict(summarize(records), seconds=expected["seconds"]) != expected:
        raise RuntimeError(f"{path.name}: validation summary mismatch for {label}")
    return {r["id"]: r["greedy"]["correctness"] for r in records}


def auc(points: list[tuple[int, float]], end: int) -> float:
    """Trapezoids with an interpolated last endpoint. Units are accuracy × tokens."""
    if not 0 < end <= points[-1][0] or points[0][0] != 0:
        raise ValueError("Outside the observed budget interval")
    area = 0.
    for (x, y), (u, v) in zip(points, points[1:]):
        if u <= x:
            raise ValueError("Budget points must strictly increase")
        width = min(end, u) - x
        area += width * (y + (v - y) * width / (2 * (u - x)))
        if end <= u:
            break
    return area


def _diagnostics(ledger, method, cfg):
    if method not in ("s2", "s3"):
        return {}
    seen = exploit = hits = total = 0
    reprobe_gaps = []
    warmup = cfg["sampler"]["difficulty"]["warmup_rounds"]
    for row in ledger:
        for stat in row["sampler_stats"]["groups"].values():
            total += 1
            seen += stat["gap"] is not None
            if stat["mode"] == "reprobe" and stat["gap"] is not None:
                reprobe_gaps.append(stat["gap"])
            if method == "s3" and row["round"] > warmup and stat["mode"] == "exploit":
                exploit += 1
                hits += cfg["generation"]["group_size"] * stat["estimated_cost"] <= cfg["sampler"]["bds"]["cost_floor"]
    result = dict(groups_with_history=seen, history_rate=seen / total,
                  mean_reprobe_gap_rounds=mean(reprobe_gaps) if reprobe_gaps else None)
    if method == "s3":
        result.update(post_warmup_exploit_groups=exploit, cost_floor_hits=hits,
                      cost_floor_rate=hits / exploit if exploit else None)
    return result


def report(root: Path, cfg: dict, matrix: list, val: list[dict]) -> dict:
    names = tuple(key for key, _, _ in matrix)
    summary = combine(root, cfg, names)
    if summary["initial_adapter_sha256"] != cfg["start"]["tasks"][cfg["data"]["task"]]["adapter_sha256"]:
        raise RuntimeError("Wrong task reference in matrix checkpoint")
    arms = summary["methods"]
    size = cfg["world_size"]
    baseline = json.loads((root / "baseline.json").read_bytes())
    initial = _flags(root / names[0], "before", val, baseline, size)
    interim = subset(val, cfg["data"])
    end = min(a["budget_generated_tokens"] for a in arms.values())
    common_steps = min(a["steps"] for a in arms.values())
    warmup = cfg["sampler"]["difficulty"]["warmup_rounds"]
    final, draws = {}, {}

    def accuracy(flags):
        return mean(flags[r["id"]] for r in interim)

    for key, method, seed in matrix:
        arm = arms[key]
        _, manifest = read_last(root / key)
        identity = manifest["identity"]
        ledger = _lines(root / key / "ledger.jsonl")
        digest = hashlib.sha256((root / key / "ledger.jsonl").read_bytes()).hexdigest()
        if (identity["seed"] != seed or identity["sampler"] != method or arm["stop_reason"] != "budget"
                or identity["reference_sha256"] != summary["initial_adapter_sha256"]
                or manifest["cursor"]["ledger_sha256"] != digest
                or arm["budget_generated_tokens"] != ledger[-1]["budget_generated_tokens"]):
            raise RuntimeError(f"{key}: incompatible final checkpoint or ledger")
        if common_steps:
            matched = next(r for r in ledger if r["policy_step"] == common_steps)
            arm["at_common_steps"] = {k: matched[k] for k in
                                      ("round", "policy_step", "budget_generated_tokens", "train_tokens")}
        # S1 retries use a separate stream. Compare the first attempt of each common round.
        prompt_ids = [[g["prompt_id"] for g in row["attempts"][0]["groups"]] for row in ledger[:warmup]]
        common = draws.setdefault(seed, prompt_ids)
        n = min(len(common), len(prompt_ids))
        if prompt_ids[:n] != common[:n]:
            raise RuntimeError(f"{key}: initial uniform draws diverged")
        crossing = next(row for row in ledger if row["budget_generated_tokens"] >= cfg["interim_tokens"])
        mid = crossing["budget_generated_tokens"]
        if (arm["interim_round"], arm["interim_tokens"]) != (crossing["round"], mid):
            raise RuntimeError(f"{key}: missed first threshold crossing")
        metrics = arm["evaluation"]
        middle = _flags(root / key, "interim", interim, metrics["interim"], size)
        last = _flags(root / key, "after", val, metrics["after"], size)
        final[seed, method] = last
        points = [(0, accuracy(initial)), (mid, accuracy(middle)), (arm["budget_generated_tokens"], accuracy(last))]
        area = auc(points, end)
        arm.update(seed=seed, method=method, subset_greedy_curve=points, auc=area,
                   normalized_auc=area / end, **_diagnostics(ledger, method, cfg))

    paired = {str(s): _paired_greedy(final[s, "s0"], final[s, "s3"], cfg["eval_seed"]) for s in cfg["seeds"]}
    deltas = [p["s3_minus_s0"] for p in paired.values()]
    crosses = any(p["question_ci95"][0] <= 0 <= p["question_ci95"][1] for p in paired.values())
    totals = {k: sum(a[k] for a in arms.values()) for k in
              ("budget_generated_tokens", "accepted_tokens", "train_tokens", "remaining", "eval_tokens", "eval_seconds")}
    totals["eval_seconds"] += baseline["seconds"]
    totals["eval_tokens"] += sum(baseline[m]["generated_tokens"] for m in ("greedy", "sampled"))
    by_method = {}
    for method in cfg["methods"]:
        selected = [a for a in arms.values() if a["method"] == method]
        scores = [a["evaluation"]["after"] for a in selected]
        values = dict(greedy_accuracy=[m["greedy"]["accuracy"] for m in scores],
                      pass_at_1=[m["sampled"]["pass_at_1"] for m in scores],
                      pass_at_4=[m["sampled"]["pass_at_4"] for m in scores],
                      normalized_auc=[a["normalized_auc"] for a in selected],
                      mixed_per_million=[a["mixed_per_million"] for a in selected])
        by_method[method] = {k: dict(mean=mean(v), sample_sd=stdev(v)) for k, v in values.items()}
    summary.update(frozen=True, protocol_sha256=cfg["protocol_sha256"], seeds=cfg["seeds"],
                   by_method=by_method, common_steps=common_steps,
                   session_minutes=cfg["session_minutes"], baseline=baseline, totals=totals,
                   auc_interval_tokens=[0, end], paired_greedy=paired, delta_mean=mean(deltas), delta_sd=stdev(deltas),
                   any_ci_includes_zero=crosses, direction_consistent=min(deltas) > 0 or max(deltas) < 0)
    return summary
