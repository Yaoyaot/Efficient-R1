"""Offline entry point for Efficient-R1."""

import argparse
import csv
import json
import os
from pathlib import Path
import platform

import yaml

from .utils.config import MAIN_TASKS, load_config, read_yaml_mapping
from .utils.logging import create_run, open_run
from .utils.rng import seed_everything


def run_experiments(args: argparse.Namespace) -> None:
    config = load_config(args.config, args.overrides)
    stop_after = getattr(args, "stop_after_round", None)
    minutes = getattr(args, "session_minutes", None)
    main_run = config["algorithm"]["name"] in MAIN_TASKS
    if minutes is not None and (minutes < 0 or not main_run):
        raise ValueError("--session-minutes requires E4 or E5 and a nonnegative integer (0 disables the timer)")
    if config["algorithm"]["name"] == "pilot" or main_run:
        if main_run and (args.overrides or stop_after is not None):
            raise ValueError("Frozen E4/E5 accepts no overrides or manual round cap")
        if args.command != "train" or args.seeds or (args.resume and args.overrides):
            raise ValueError("Use train with configured seeds and no overrides on resume")
        from .trainers.pilot import run_pilot

        run_pilot(config, args.runs_dir, resume=args.resume, stop_after=stop_after, session_minutes=minutes)
        return
    if config["algorithm"]["name"] == "ppo_smoke":
        if args.command != "train" or args.seeds or (args.resume and args.overrides):
            raise ValueError("E2 requires train, one seed and no overrides on resume")
        from .trainers.e2 import run_e2

        run_e2(config, args.runs_dir, resume=args.resume, stop_after=stop_after)
        return
    if stop_after is not None and config["algorithm"]["name"] != "grpo_ddp":
        raise ValueError("--stop-after-round requires checkpointed GRPO DDP")
    if config["algorithm"]["name"] in ("grpo_smoke", "grpo_ddp"):
        if args.command != "train" or args.seeds or (args.resume and args.overrides):
            raise ValueError("GRPO requires train, one seed and no overrides on resume")
        if config["algorithm"]["name"] == "grpo_ddp":
            from .trainers.ddp import run_ddp

            run_ddp(config, args.runs_dir, resume=args.resume, stop_after=stop_after)
        else:
            if args.resume:
                raise ValueError("Single-device smoke does not write resumable checkpoints")
            from .trainers.online_loop import run_smoke

            run_smoke(config, args.runs_dir)
        return
    if config["algorithm"]["name"] == "sft":
        from .trainers.e1 import run_e1

        if args.command != "train" or args.seeds or (args.resume and args.overrides):
            raise ValueError("Use train for E1, one seed per run and no overrides on resume")
        run_e1(config, args.runs_dir, args.resume)
        return
    if getattr(args, "resume", None) is not None:
        raise ValueError("Training resume currently requires an SFT config")
    seed_override = any(item.startswith("train.seed=") for item in args.overrides)
    if args.seeds and seed_override:
        raise ValueError("Choose either --seeds or --set train.seed=...")
    extra = config["train"].pop("extra_seeds", [])
    if not isinstance(extra, list):
        raise ValueError("train.extra_seeds must be a list")
    seeds = args.seeds or [config["train"]["seed"]] + ([] if seed_override else extra)
    if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct seeds in [0, 4294967295]")

    for seed in seeds:
        config["train"]["seed"] = seed
        directory = create_run(args.runs_dir, config)
        print(f"run_dir={directory}", flush=True)
        try:
            if args.command == "predict":
                summary = predict(config, directory)
            elif config["data"]["task"] == "toy":
                summary = train_toy(config, directory)
            else:
                summary = train_bandit(config, directory)
            summary.update(seed=seed, python=platform.python_version())
            payload = json.dumps(summary, allow_nan=False, indent=2)
            staging = directory / "summary.json.tmp"
            staging.write_text(payload + "\n", encoding="utf-8")
            staging.replace(directory / "summary.json")
        except (KeyError, ValueError, FloatingPointError) as error:
            (directory / "error.txt").write_text(f"{type(error).__name__}: {error}\n", encoding="utf-8")
            raise
        key = "final_rmse" if args.command == "predict" else "final_p_right"
        print(f"seed={seed} {key}={json.dumps(summary[key])}")


def predict(config: dict, directory: Path) -> dict:
    import numpy as np

    from .algorithms.prediction import run_prediction, value_rmse
    from .envs.random_walk import LABELS

    truth, histories = run_prediction(config)
    final = {}
    staging = directory / "prediction.csv.tmp"
    with staging.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "method", "episode", *LABELS, "rmse"])
        for name, history in histories.items():
            errors = value_rmse(history, truth)
            for episode, values in enumerate(history):
                writer.writerow([config["train"]["seed"], name, episode, *values, errors[episode]])
            final[name] = float(errors[-1])
    staging.replace(directory / "prediction.csv")
    return {"episodes": config["train"]["episodes"], "truth": truth.tolist(),
            "final_rmse": final, "numpy": np.__version__}


def _write_rows(path: Path, rows: list[dict]) -> None:
    staging = path.with_suffix(".csv.tmp")
    with staging.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    staging.replace(path)


def train_toy(config: dict, directory: Path) -> dict:
    import torch

    from .trainers.toy import run_toy

    curves, steps = run_toy(config)
    _write_rows(directory / "toy.csv", [row for rows in curves.values() for row in rows])
    _write_rows(directory / "ppo_steps.csv", steps)
    return {
        "torch": str(torch.__version__),
        "final_p_right": {name: rows[-1]["p_right"] for name, rows in curves.items()},
        "mean_return": {name: sum(r["mean_return"] for r in rows) / len(rows)
                        for name, rows in curves.items()},
        "updates": {name: rows[-1]["updates"] for name, rows in curves.items()},
        "pulls_per_method": curves["ppo"][-1]["pulls"],
        "steps_with_clipping": sum(row["clip_fraction"] > 0 for row in steps),
    }


def train_bandit(config: dict, directory: Path) -> dict:
    import torch

    from .trainers.bandit import run_bandit

    diagnostic, curves = run_bandit(config)
    _write_rows(directory / "bandit.csv", [row for rows in curves.values() for row in rows])
    return {"torch": str(torch.__version__), "updates": config["train"]["updates"],
            "diagnostic": diagnostic,
            "final_p_right": {name: rows[-1]["p_right"] for name, rows in curves.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init-run", help="Save a resolved run or reopen its configuration")
    source = init.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="Local experiment YAML")
    source.add_argument("--resume", metavar="RUN_ID", help="Reopen a matching saved run")
    prediction = commands.add_parser("predict", help="Estimate the five random-walk state values on CPU")
    train = commands.add_parser("train", help="Run CPU experiments, E1 SFT, E2 PPO/GRPO or GRPO smoke")
    train.add_argument("--resume", metavar="RUN_ID", help="Continue E1, E2 PPO, GRPO DDP, pilot, E4 or E5")
    train.add_argument("--session-minutes", type=int, metavar="N",
                       help="E4/E5 soft time limit for this launch, including resume (default 110, 0 disables)")
    train.add_argument("--stop-after-round", type=int, help="Pause PPO, GRPO DDP or pilot after a whole round")
    report = commands.add_parser("report", help="Aggregate frozen final predictions without generation")
    report.add_argument("--run-dir", type=Path, required=True)
    report.add_argument("--evaluate", action="store_true", help="Run the one frozen four-GPU test matrix")
    report.add_argument("--resume", action="store_true", help="Continue the existing final matrix")
    report.add_argument("--session-minutes", type=int, help="Soft pause in minutes (default 110, 0 disables)")
    evaluation = commands.add_parser("evaluate", help="Evaluate offline M0 on the pinned validation sets")
    evaluation.add_argument("--config", type=Path, required=True)
    evaluation.add_argument("--runs-dir", type=Path, default=Path("artifacts/runs"))
    evaluation.add_argument("--smoke", action="store_true", help="Generate only for the first two rows per task")
    countdown = commands.add_parser("build-countdown", help="Build or recheck a local Countdown split")
    countdown.add_argument("--config", type=Path, default=Path("configs/countdown.yaml"))
    countdown.add_argument("--profile", choices=("pilot", "main"), default="pilot")
    countdown.add_argument("--output-dir", type=Path)
    gsm8k = commands.add_parser("build-gsm8k", help="Import pinned offline GSM8K files")
    gsm8k.add_argument("--assets", type=Path, default=Path("configs/assets.yaml"))
    gsm8k.add_argument("--config", type=Path, default=Path("configs/gsm8k.yaml"))
    gsm8k.add_argument("--output-dir", type=Path, default=Path("data/gsm8k-v1"))
    for command in (prediction, train):
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--seeds", type=int, nargs="+", help="One run per seed")
    for command in (init, prediction, train):
        command.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
        command.add_argument("--runs-dir", type=Path, default=Path("artifacts/runs"))
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      WANDB_MODE="disabled")
    try:
        if args.command == "report":
            from .evaluation.final import run

            run(args.run_dir, args.evaluate, args.resume, args.session_minutes)
            return
        if args.command == "evaluate":
            from .evaluation.evaluator import evaluate

            evaluate(load_config(args.config), args.runs_dir, smoke=args.smoke)
            return
        if args.command == "build-gsm8k":
            from .data.gsm8k import build_gsm8k

            # The assets file uses YAML merge keys for the shared Qwen files.
            asset = yaml.safe_load(args.assets.read_bytes())["gsm8k"]
            manifest = build_gsm8k(asset, read_yaml_mapping(args.config), args.output_dir)
            print(f"revision={manifest['source_revision']}")
            for split, entry in manifest["splits"].items():
                print(f"{split} count={entry['count']} sha256={entry['sha256']}")
            print(f"pilot_train={manifest['pilot']['count']} questions_truncated={manifest['questions_truncated']}")
            print(f"manifest={args.output_dir / 'manifest.json'}")
            print("gsm8k_build=PASS")
            return
        if args.command == "build-countdown":
            from .data.countdown import REVISION, build_countdown

            directory = args.output_dir or Path("data") / REVISION / args.profile
            manifest = build_countdown(read_yaml_mapping(args.config), args.profile, directory)
            for split, record in manifest["splits"].items():
                print(f"{split} count={record['count']} groups={record['groups']} sha256={record['sha256']}")
            print(f"manifest={directory / 'manifest.json'}")
            print("countdown_build=PASS")
            return
        if args.command in ("predict", "train"):
            run_experiments(args)
            return
        if args.resume is not None:
            if args.overrides:
                parser.error("--set requires --config. Start a new run for changed settings.")
            config = open_run(args.runs_dir, args.resume)
            directory = args.runs_dir / args.resume
        else:
            config = load_config(args.config, args.overrides)
            seed_everything(config["train"]["seed"])
            directory = create_run(args.runs_dir, config)
    except (OSError, ValueError, KeyError, FloatingPointError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(f"run_id={directory.name}")
    print(f"run_dir={directory}")
    print(f"seed={config['train']['seed']}")


if __name__ == "__main__":
    main()
