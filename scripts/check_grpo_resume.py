"""Compare a continuous two-rank GRPO run with a restart after round five."""

import json
import os
from pathlib import Path
import tempfile

import torch
from safetensors.torch import load_file

from efficient_r1.utils.checkpoint import read_last
from scripts.smoke_grpo_ddp import ROOT, launch


def _lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def compare(control: Path, resumed: Path) -> dict:
    """Check discrete rollout state exactly and FP32 optimizer/model values elementwise."""
    runs = (control, resumed)
    a, b = [json.loads((root / "summary.json").read_bytes()) for root in runs]
    _require(a["status"] == b["status"] == "PASS" and a["restored_round"] == 0
             and b["restored_round"] == 5, "Expected continuous and resumed runs")
    for key in ("source_sha256", "config_hash", "steps", "groups", "budget_generated_tokens",
                "accepted_tokens", "train_tokens", "correct", "mixed_groups", "changed_steps"):
        _require(a[key] == b[key], f"Run mismatch: {key}")
    (left, m1), (right, m2) = [read_last(root) for root in runs]
    _require(m1["cursor"] == m2["cursor"] and m2["round"] == 10
             and m2["cursor"]["global_step"] == b["steps"] == 20
             and m2["cursor"]["budget_generated_tokens"] == b["budget_generated_tokens"]
             and m2["cursor"]["train_tokens"] == b["train_tokens"], "Final cursor mismatch")
    _require(m1["identity"]["prompt_ids"] == m2["identity"]["prompt_ids"], "S0 draw mismatch")
    boundary = json.loads((resumed / "resumed-00000005.json").read_bytes())
    _require(boundary["global_step"] == boundary["policy_version"] == boundary["next_prompt"] == 10,
             "Expected five completed rounds with two ranks and two epochs")
    for rank in range(2):
        inputs = [_lines(r / f"rank-{rank}" / "samples.jsonl") for r in runs]
        _require(all(len(rows) == 10 for rows in inputs), "Missing or duplicate rounds")
        for x, y in zip(*inputs):
            for key in ("prompt_id", "round", "completions", "advantages", "rollout_version"):
                _require(x[key] == y[key], f"Rank {rank} round {x['round']} differs: {key}")
    logs = [_lines(r / "global_steps.jsonl") for r in runs]
    _require(all(len(rows) == 20 for rows in logs), "Missing or duplicate updates")
    for key in ("budget_generated_tokens", "accepted_tokens", "train_tokens"):
        _require(boundary[key] == logs[0][9][key], f"Boundary mismatch: {key}")
    for x, y in zip(*logs):
        for key in ("policy_version", "policy_step", "denominator", "valid_tokens",
                    "train_tokens", "budget_generated_tokens"):
            _require(x[key] == y[key], f"Step {x['policy_step']} mismatch: {key}")
    errors = {}

    def compare_tensor(name, u, v):
        torch.testing.assert_close(u, v, atol=1e-6, rtol=1e-5)
        errors[name] = max(errors.get(name, 0.), (u - v).abs().max().item())

    weights = [load_file(p / "adapter.safetensors") for p in (left, right)]
    _require(weights[0].keys() == weights[1].keys(), "LoRA keys differ")
    for name in weights[0]:
        compare_tensor("adapter", weights[0][name], weights[1][name])
    states = [torch.load(p / "training.pt", weights_only=True, map_location="cpu") for p in (left, right)]
    for x, y in zip(states[0]["rng"], states[1]["rng"], strict=True):
        _require(x["python"] == y["python"] and x["numpy"] == y["numpy"], "Host RNG mismatch")
        for key in ("cpu", "cuda"):
            if x[key] is not None or y[key] is not None:
                _require(torch.equal(x[key], y[key]), f"Torch {key} RNG mismatch")
    u, v = [s["optimizer"] for s in states]
    _require(u["param_groups"] == v["param_groups"] and u["state"].keys() == v["state"].keys(),
             "Optimizer groups differ")
    for key, item in states[0]["optimizer"]["state"].items():
        _require(item["step"].item() == v["state"][key]["step"].item() == 20, "AdamW step mismatch")
        for name in ("exp_avg", "exp_avg_sq"):
            compare_tensor(name, item[name], states[1]["optimizer"]["state"][key][name])
    return dict(boundary=boundary, final=m2["cursor"], samples_exact=True, rng_exact=True,
                adapter_bitwise_equal=a["final_adapter_sha256"] == b["final_adapter_sha256"],
                max_abs_error=errors, atol=1e-6, rtol=1e-5)


def main() -> None:
    if torch.cuda.device_count() < 2 or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise SystemExit("Launch once with at least two allocated GPUs")
    parent = ROOT / "artifacts" / "grpo-resume"
    parent.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="check-", dir=parent))
    report = folder / "report.json"
    print(f"report={report}", flush=True)
    data = {"status": "INCOMPLETE", "runs": {}}

    def run(tag, *extra):
        result = launch(2, folder, tag=tag, config="configs/grpo_resume.yaml", extra=extra)
        data["runs"][tag] = result
        _require(result["torchrun_exit"] == 0, f"See {result['log']}")
        if tag == "pause":
            return result["paused_run"]
        _require(result["summary"]["status"] == "PASS", f"Review {result['log']}")
        return result["summary"]["run_id"]

    try:
        control = run("continuous")
        paused = run("pause", "--stop-after-round", "5")
        resumed = run("resume", "--resume", paused)
        _require(resumed == paused and resumed != control, "Unexpected run IDs")
        root = ROOT / "artifacts" / "runs"
        data["comparison"] = compare(root / control, root / resumed)
        data["status"] = "PASS"
    except Exception as error:
        data["error"] = str(error)
        raise
    finally:
        report.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        print(f"report={report}", flush=True)
    print("grpo_resume=PASS")


if __name__ == "__main__":
    main()
