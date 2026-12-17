"""Verify all main-v1 endpoints and collect train-only diagnostics before inference."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from ..data.schema import read_split
from ..trainers import countdown_main as protocol
from ..utils.checkpoint import read_last
from ..utils.config import load_config


PINS = {
    "countdown": {
        "run": "countdown-countdown_main-matrix-s123-src20a0ab5083b9-eb06ababdb50",
        "sha256": "2bc14e61038e061bc0f1cfee677567fe389a1bc5fffd98a1a888dc86d1566d8a",
        "splits": {
            "test": [1000, "ab49231d1df5adbb31a614098aa95233bf22edb25db1f9c620a65a664b9314b7"],
            "ood": [300, "de28d3dc87f6c3baea72d600527eabf944d19c09e23f626962078ebc08317b61"],
        },
    },
    "gsm8k": {
        "run": "gsm8k-gsm8k_main-matrix-s123-srcf56c424a09c5-c0c11b7d217a",
        "sha256": "39d3f482037008152fc06f1c4282463a05bed88698c0c0e53d8b032d84d0e5ac",
        "splits": {"test": [1319, "c1e921ce654207bdc5380d3d5facd8027f0ad767108fa6466192e055ac5c6257"]},
    },
}


def checked(path: Path, digest: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Frozen file changed: {path}")
    return data


def inputs(task: str, runs: Path) -> tuple[dict, dict]:
    cfg = protocol.resolve(load_config(Path(f"configs/{task}_main.yaml")))
    protocol.check_environment(cfg, 4)
    pin = PINS[task]
    root = runs / pin["run"]
    report = json.loads(checked(root / "summary.json", pin["sha256"]))
    metadata = json.loads((root / "run.json").read_bytes())
    checked(root / "resolved.yaml", report["config_hash"])
    checked(root / "requirements.lock.txt", cfg["environment_lock_sha256"])
    expected = dict(status="PASS", frozen=True, run_id=root.name, seeds=cfg["seeds"],
                    protocol_sha256=protocol.PROTOCOL_SHA256, train_sha256=cfg["train_sha256"],
                    val_sha256=cfg["val_sha256"], eval_seed=cfg["eval_seed"],
                    eval_generation=cfg["eval_generation"], verifier=cfg["verifier"],
                    initial_adapter_sha256=cfg["start"]["tasks"][task]["adapter_sha256"])
    if (not metadata or any(report[k] != v for k, v in [*expected.items(), *metadata.items()])
            or set(report["methods"]) != {f"{m}-s{s}" for m in cfg["methods"] for s in cfg["seeds"]}):
        raise ValueError(f"Unfrozen matrix: {root}")
    splits = json.loads(Path(cfg["manifest"]).read_bytes())["splits"]
    for name, (n, digest) in pin["splits"].items():
        if [splits[name]["count"], splits[name]["sha256"]] != [n, digest]:
            raise ValueError(f"Unexpected held-out manifest: {task}/{name}")
    if any(splits[s]["sha256"] != cfg[s + "_sha256"] for s in ("train", "val")):
        raise ValueError("Training or validation split changed")
    return cfg, report


def adapter(path: Path, names: list[str], expected: str) -> dict:
    import torch
    from safetensors.torch import load_file

    state = load_file(str(path / "adapter.safetensors"), device="cpu")
    digest = hashlib.sha256()
    if not names or set(names) != state.keys() or len(state) != len(names):
        raise ValueError("Adapter names differ")
    for name in names:
        if state[name].dtype != torch.float32:
            raise ValueError("Expected FP32 LoRA parameters")
        digest.update(state[name].numpy().tobytes())
    if digest.hexdigest() != expected:
        raise ValueError("Adapter differs from final validation")
    return state


def diagnostics(root: Path, manifest: dict, arm: dict, population: dict) -> dict:
    ledger = checked(root / "ledger.jsonl", manifest["cursor"]["ledger_sha256"])
    bins, calibration, points = {}, defaultdict(Counter), defaultdict(Counter)
    for line in ledger.splitlines():
        row = json.loads(line)
        tokens = row["budget_generated_tokens"]
        window = (tokens - 1) * 10 // arm["budget_generated_tokens"]
        bins[row["round"]] = window
        points[window]["tokens"] = tokens
        for stat in row.get("sampler_stats", {}).get("groups", {}).values():
            if "p_hat" in stat:
                p, n = stat["p_hat"], stat["trials"]
                cell = calibration[min(9, int(10 * p))]
                cell.update(predicted=p * n, correct=stat["correct"], trials=n)
    for rank, record in enumerate(manifest["ranks"]):
        directory = root / f"rank-{rank}"
        for log in ("samples.jsonl", "steps.jsonl"):
            for line in checked(directory / log, record["logs"][log]).splitlines():
                item = json.loads(line)
                point = points[bins[item["round"]]]
                if log == "samples.jsonl":
                    answers = item["completions"]
                    n = sum(a["generated_tokens"] for a in answers)
                    point.update(actions=n, answers=len(answers), entropy=n * item["entropy"],
                                 reward=len(answers) * item["reward_mean"],
                                 truncated=sum(a["finish_reason"] == "length" for a in answers))
                else:
                    n = item["valid_tokens"]
                    point.update(trained=n, **{k: item[k] * n for k in ("kl_ref_k3", "kl_old_new", "clip_fraction")})
    if (sum(x["actions"] for x in points.values()) != arm["budget_generated_tokens"]
            or sum(x["trained"] for x in points.values()) != arm["train_tokens"]):
        raise ValueError("Diagnostic token totals differ from training")
    curve = [dict(tokens=x["tokens"], reward=x["reward"] / x["answers"], entropy=x["entropy"] / x["actions"],
                  length=x["actions"] / x["answers"], truncation=x["truncated"] / x["answers"],
                  **{k: x[k] / x["trained"] if x["trained"] else None
                     for k in ("kl_ref_k3", "kl_old_new", "clip_fraction")}) for x in points.values()]
    coverage = {}
    for name, count in population.items():
        bucket = arm["training_by_bin"].get(name, dict(groups=0, unique=0, tokens=0))
        coverage[name] = dict(**bucket, population=count, coverage=bucket["unique"] / count,
                              exposure_ratio=(bucket["groups"] / arm["groups"]) / (count / sum(population.values())))
    return dict(curve=curve, bins=coverage,
                calibration=[dict(decile=i, trials=c["trials"], predicted=c["predicted"] / c["trials"],
                                  observed=c["correct"] / c["trials"]) for i, c in sorted(calibration.items())],
                **{k: arm[k] for k in ("subset_greedy_curve", "mixed_per_million", "zero_variance_rate",
                                       "discarded_tokens", "budget_generated_tokens", "train_tokens",
                                       "gpu_hours", "steps", "rounds", "final_adapter_sha256")})


def preflight(runs: Path, task: str, cfg: dict, report: dict) -> dict:
    root = runs / report["run_id"]
    metadata = json.loads((root / "run.json").read_bytes())
    population = Counter(x["difficulty_bin"] for x in read_split(Path(cfg["manifest"]), "train"))
    validation = read_split(Path(cfg["manifest"]), "val")
    start = cfg["start"]
    spec = start["tasks"][task]
    checked(runs / start["run_id"] / spec["checkpoint"] / "adapter_model.safetensors", spec["adapter_sha256"])
    result = {}
    for key, arm in report["methods"].items():
        path, m = read_last(root / key)
        identity, cursor = m["identity"], m["cursor"]
        method, seed = arm["method"], arm["seed"]
        if (key != f"{method}-s{seed}" or arm["status"] != "PASS" or arm["stop_reason"] != "budget"
                or identity["run"] != dict(metadata, method=method, seed=seed)
                or identity["world_size"] != 4 or identity["sampler"] != method or identity["seed"] != seed
                or identity["reference_sha256"] != report["initial_adapter_sha256"]
                or identity["train_sha256"] != cfg["train_sha256"] or len(m["ranks"]) != 4
                or m["round"] != arm["rounds"] or cursor["global_step"] != arm["steps"]
                or any(cursor[k] != arm[k] for k in ("budget_generated_tokens", "accepted_tokens", "train_tokens"))):
            raise ValueError(f"Wrong final checkpoint: {task}/{key}")
        protocol._flags(root / key, "after", validation, arm["evaluation"]["after"], 4)
        adapter(path, m["parameters"], arm["final_adapter_sha256"])
        result[key] = diagnostics(root / key, m, arm, population)
    return result
