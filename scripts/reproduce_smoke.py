"""Offline clean-room Countdown S3 run. See scripts/reproduce_smoke.sh."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

from scripts.rebuild_offline import ROOT, install_locked

LOCK = ROOT / "requirements.lock.txt"
LOCK_SHA = "d6533556e65d6618217c25a15037a88ec93679a226937e61b0211d652d8f181b"
PILOT_SHA = "fcf5aee9ced72ae5dce2ab0a7744a44ce8f48cb23cdfc4cf7d925dd69aea1e50"
WORLD, PAUSE, ROUNDS = 2, 25, 30


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def installation(run: Path) -> int:
    """Verify pip's actual wheel selection against the complete hashed lock."""
    installed = json.loads((run / "installed.json").read_bytes())["install"]
    hashes = [x["download_info"]["archive_info"]["hashes"]["sha256"] for x in installed]
    expected = [line.split("--hash=sha256:")[1] for line in LOCK.read_text().splitlines()]
    require(digest(LOCK) == LOCK_SHA and sorted(hashes) == sorted(expected)
            and all(x["download_info"]["url"].startswith("file:") for x in installed),
            "Installed wheels do not match the offline lock")
    return len(hashes)


def smoke_config(run: Path) -> tuple[Path, dict]:
    from efficient_r1.trainers import countdown_main, pilot
    from efficient_r1.utils.config import load_config, resolved_yaml

    # Resolve the pinned training inputs without invoking any matrix or test evaluation.
    main = countdown_main.resolve(load_config(Path("configs/countdown_main.yaml")))
    base = Path("configs/pilot.yaml")
    countdown_main._check(base, PILOT_SHA)
    overrides = ["sampler.name=s3", f"train.rounds={ROUNDS}", "data.val_size=4",
                 f"checkpoint_every={PAUSE}"]
    path = run / "smoke.yaml"
    path.write_bytes(resolved_yaml(load_config(base, overrides)))
    cfg = pilot.resolve(load_config(path))
    require(main["environment_lock_sha256"] == LOCK_SHA and all(
        cfg[k] == main[k] for k in ("start", "loss", "train_sha256", "val_sha256", "models",
                                    "verifier", "eval_seed", "eval_generation", "system_prompt")),
        "Smoke inputs differ from main-v1")
    return path, cfg


def boundary(arm: Path) -> dict:
    from efficient_r1.utils.checkpoint import read_last

    _, saved = read_last(arm)
    cursor = saved["cursor"]
    require(saved["round"] == PAUSE and cursor["policy_version"] == cursor["global_step"] == 2 * PAUSE
            and saved["identity"]["sampler"] == "s3"
            and cursor["ledger_sha256"] == digest(arm / "ledger.jsonl"), "Wrong pause checkpoint")
    return dict(round=PAUSE, **cursor, weights=saved["sha256"]["adapter.safetensors"])


def verify(root: Path, config: dict, paused: dict, val: list[dict]) -> dict:
    from efficient_r1.evaluation.training_stats import adapter
    from efficient_r1.trainers import countdown_main, pilot_report
    from efficient_r1.utils.checkpoint import read_last
    from efficient_r1.utils.logging import open_run, _source_hash

    arm = root / "s3"
    require(open_run(root.parent, root.name) == config, "Resolved configuration changed")
    metadata = json.loads((root / "run.json").read_bytes())
    summary = json.loads((root / "summary.json").read_bytes())
    require(summary["status"] == "PASS" and summary["scope"] == "calibration"
            and summary["world_size"] == WORLD and summary["backend"] == config["backend"]
            and summary["source_sha256"] == _source_hash() and summary["lock_sha256"] == LOCK_SHA
            and set(summary["methods"]) == {"s3"} and all(summary[k] == v for k, v in metadata.items()),
            "Unexpected calibration identity or status")
    restored = json.loads((arm / f"resumed-{PAUSE:08d}.json").read_bytes())
    require(restored == {k: v for k, v in paused.items() if k != "weights"}, "Resume cursor mismatch")
    checkpoint, saved = read_last(arm)
    cursor = saved["cursor"]
    result = pilot_report.audit(arm, config)
    require(result == summary["methods"]["s3"], "Training logs disagree with summary")
    require(saved["round"] == result["rounds"] == ROUNDS
            and result["groups"] == WORLD * ROUNDS
            and cursor["global_step"] == cursor["policy_version"] == result["steps"] == 2 * ROUNDS
            and result["post_warmup_updates"] == 20 and result["changed_steps"] > 0
            and result["modes"].get("exploit", 0) > 0
            and cursor["train_tokens"] == 2 * cursor["accepted_tokens"] == 2 * cursor["budget_generated_tokens"]
            and cursor["budget_generated_tokens"] > paused["budget_generated_tokens"]
            and saved["sha256"]["adapter.safetensors"] != paused["weights"],
            "Incomplete updates, BDS selection, token accounting or weight change")
    adapter(checkpoint, saved["parameters"], result["final_adapter_sha256"])
    validation = {}
    for label in ("before", "after"):
        stats = result["evaluation"][label]
        flags = countdown_main._flags(arm, label, val, stats, WORLD)
        require(len(flags) == 4 and stats["questions"] == 4, "Unexpected validation size")
        validation[label] = dict(questions=len(flags), correct=sum(flags.values()),
                                 pass_at_1=stats["sampled"]["pass_at_1"], pass_at_4=stats["sampled"]["pass_at_4"],
                                 shards=[digest(arm / f"rank-{rank}" / f"{label}.json") for rank in range(WORLD)])
    return dict(run_id=root.name, config_hash=summary["config_hash"], source_sha256=summary["source_sha256"],
                seed=summary["seed"], eval_seed=summary["eval_seed"], world_size=WORLD, backend=config["backend"],
                pause=paused, restored_step=restored["global_step"], final=cursor, validation=validation,
                summary_sha256=digest(root / "summary.json"),
                **{k: result[k] for k in ("groups", "mixed_groups", "changed_steps", "modes", "rounds",
                                          "steps", "eval_tokens", "final_adapter_sha256", "rank_peaks")})


def worker(run: Path) -> None:
    import torch
    from efficient_r1.trainers import pilot
    from efficient_r1.trainers.online_loop import _write
    from scripts.smoke_grpo_ddp import launch

    require(Path(sys.prefix) == run / "venv" and sys.prefix != sys.base_prefix, "Expected fresh venv")
    require(torch.cuda.device_count() >= WORLD and torch.distributed.is_nccl_available()
            and torch.cuda.is_bf16_supported(), "Need two allocated BF16 GPUs and NCCL")
    path, cfg = smoke_config(run)
    _, val = pilot._data(cfg)
    start = cfg["start"]
    spec = start["tasks"]["countdown"]
    runs = ROOT / "artifacts" / "runs"
    initial = runs / start["run_id"] / spec["checkpoint"] / "adapter_model.safetensors"
    require(digest(initial) == spec["adapter_sha256"], "Countdown M1 adapter changed")
    # The training loader verifies the model snapshot, including tokenizer and base weights.
    first = launch(WORLD, run, tag="pause", config=str(path), extra=("--stop-after-round", str(PAUSE)))
    require(first["torchrun_exit"] == 0 and first.get("paused_run"), "See pause.log")
    # pilot appends the method and status to the paused_run line.
    run_id = first["paused_run"].split()[0]
    require(Path(run_id).name == run_id and run_id.startswith("countdown-pilot-s3-"), "Invalid paused run")
    root = runs / run_id
    paused = boundary(root / "s3")
    second = launch(WORLD, run, tag="resume", config=str(path), extra=("--resume", run_id))
    require(second["torchrun_exit"] == 0 and second.get("summary", {}).get("run_id") == run_id, "See resume.log")
    result = verify(root, dict(cfg, world_size=WORLD, backend="nccl"), paused, val)
    asset, = cfg["models"]
    _write(run / "verified.json", dict(result, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
           smoke_config_sha256=digest(path), model=asset["id"], revision=asset["revision"],
           base_sha256=start["base_sha256"], initial_adapter_sha256=spec["adapter_sha256"],
           train_sha256=cfg["train_sha256"], val_sha256=cfg["val_sha256"], verifier=cfg["verifier"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel_dirs", nargs="*", type=Path, help="Local wheel directories instead of wheelhouse/")
    args = parser.parse_args()
    require(sys.platform == "linux" and sys.version_info[:2] == (3, 11), "Use Linux Python 3.11")
    require(int(os.getenv("WORLD_SIZE", "1")) == 1, "Launch the shell script once, outside torchrun")
    require(digest(LOCK) == LOCK_SHA, "Expected the original main-v1 requirements.lock.txt")
    dirs = [x.resolve(strict=True) for x in (args.wheel_dirs or [ROOT / "wheelhouse"])]
    require(all(x.is_dir() for x in dirs), "Expected local wheel directories")
    artifacts = ROOT / "artifacts" / "reproduce"
    artifacts.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="check-", dir=artifacts))
    started = perf_counter()
    report = run / "report.json"
    print(f"report={report}", flush=True)
    data = dict(scope="reproduce-smoke-v1", status="FAILED", lock_sha256=LOCK_SHA,
                python=sys.version.split()[0], script_sha256=digest(Path(__file__)), stage="install")
    try:
        python = install_locked(run, LOCK, dirs)
        data["installed_wheels"] = installation(run)
        data["stage"] = "train_resume_evaluate"
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), VIRTUAL_ENV=str(run / "venv"))
        subprocess.run([python, "-B", "-c",
                        "from scripts.reproduce_smoke import worker; from pathlib import Path; "
                        "import sys; worker(Path(sys.argv[1]))", str(run)], cwd=ROOT, env=env, check=True)
        data.update(json.loads((run / "verified.json").read_bytes()), status="PASS", stage="complete")
    finally:
        data["elapsed_s"] = perf_counter() - started
        report.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"report={report}\nreproduce_smoke={data['status']}", flush=True)


if __name__ == "__main__":
    main()
