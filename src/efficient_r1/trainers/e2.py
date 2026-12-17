"""Paired single-device Countdown smoke with an actual PPO checkpoint reload."""

import gc
from importlib.metadata import version
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter
import uuid

import torch

from ..models.value_head import ActorCritic
from ..utils.checkpoint import RoundCheckpoints, read_last
from ..utils.config import read_yaml_mapping
from ..utils.logging import create_run, open_run
from ..utils.rng import seed_everything
from .online_loop import _load, _peaks, _write, resolve, run_rounds, training_rows


def resolve_e2(config: dict) -> dict:
    cfg = resolve(config)
    loss, alg = cfg["loss"], cfg["algorithm"]
    if (alg["name"] != "ppo_smoke" or cfg["checkpoint_every"] != 5
            or not 0 < loss["eps_low"] < 1 or loss["beta"] < 0 or alg["value_coef"] <= 0):
        raise ValueError("Invalid E2 loss or midpoint")
    cfg["gae"] = read_yaml_mapping(Path(alg["gae"]))
    cfg["ppo_loss"] = dict(clip_eps=loss["eps_low"], beta=loss["beta"],
                           value_coef=alg["value_coef"], reduction="token")
    return cfg


def _segment(root, config, rows, device, method, state, counter, *, restart=False, pause=None):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    directory = root / method
    if not restart:
        directory.mkdir()
    counter.zero_()
    state.clear()
    state.update(stage="load", method=method, restart=restart)
    (model,) = config["models"]
    asset = dict(model, files=dict(model["files"]))
    seed = config["train"]["seed"]
    seed_everything(seed)
    actor, ref, tokenizer = _load(asset, config, device, root.parent)
    checkpoints = None
    if method == "ppo":
        actor = ActorCritic(actor).eval()
        checkpoints = RoundCheckpoints(root, config, rows, device, resume=restart,
                                       stop_after=pause, stopping=lambda: False)
    # Critic initialization must not perturb the first sampling draw.
    seed_everything(seed)
    metadata = dict(json.loads((root / "run.json").read_bytes()), task="countdown",
                    model=model["label"], method=method, world_size=1)
    result = run_rounds(actor, ref, tokenizer, rows, config, directory=directory, metadata=metadata,
                        state=state, counter=counter, checkpoints=checkpoints)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    result["segment_seconds"] = perf_counter() - start
    if restart:
        result["restored_round"] = checkpoints.restored_round
    return result


def _records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def _metrics(root, method, result, ids, config):
    directory = root / method
    steps = _records(directory / "steps.jsonl")
    samples = _records(directory / "samples.jsonl")
    epochs = config["train"]["policy_epochs"]
    expected = len(ids) * epochs
    tokens = sum(len(c["token_ids"]) for group in samples for c in group["completions"])
    if ([s["prompt_id"] for s in samples] != ids or result["steps"] != expected
            or [s["policy_step"] for s in steps] != list(range(1, expected + 1))
            or [s["rollout_version"] for s in steps] != [i // epochs * epochs for i in range(expected)]
            or result["budget_generated_tokens"] != tokens or result["train_tokens"] != tokens * epochs
            or sum(s["valid_tokens"] for s in steps) != tokens * epochs):
        raise ValueError(f"{method} logs disagree with the E2 draw, steps or budget")
    active = result["rollout_s"] + result["train_s"]
    result.update(correctness=result["correct"] / result["completions"],
                  reward_mean=mean(s["reward_mean"] for s in samples),
                  active_seconds=active, generated_tokens_per_active_second=tokens / active,
                  generated_tokens_per_segment_second=tokens / result["segment_seconds"],
                  mean_grad_norm=mean(s["grad_norm"] for s in steps),
                  mean_clip_fraction=mean(s["clip_fraction"] for s in steps),
                  mean_ref_k3=mean(s["kl_ref_k3"] for s in steps))
    if method == "ppo":
        ev = [s["explained_variance"] for s in steps if s["explained_variance"] is not None]
        result.update(policy_only_grad_norm_first=steps[0]["policy_only_grad_norm"],
                      critic_grad_steps=sum(s["critic_grad_norm"] > 0 for s in steps),
                      critic_changed_steps=sum(s["critic_delta_l2"] > 0 for s in steps),
                      mean_value_loss=mean(s["value_loss"] for s in steps),
                      first_value_loss=steps[0]["value_loss"], last_value_loss=steps[-1]["value_loss"],
                      mean_explained_variance=mean(ev) if ev else None, ev_defined_steps=len(ev))
    return samples[0]["completions"]


def _experiment(config: dict, runs_dir: Path, device: torch.device, *, resume=None, stop_after=None):
    midpoint = config["checkpoint_every"]
    if stop_after is not None and (resume is not None or stop_after != midpoint):
        raise ValueError("E2 only pauses after round 5 on a fresh run")
    if resume is None:
        root = create_run(runs_dir, config)
    else:
        if open_run(runs_dir, resume) != config:
            raise ValueError("E2 configuration mismatch")
        root = runs_dir / resume
        if (root / "summary.json").exists():
            raise ValueError("E2 already completed")
    print(f"run_dir={root}", flush=True)
    state = {"stage": "data"}
    counter = torch.zeros((), dtype=torch.long, device=device)
    try:
        rows = training_rows(config)
        ids = [r["id"] for r in rows]
        if resume is None:
            grpo = _segment(root, config, rows, device, "grpo", state, counter)
            _write(root / "grpo" / "summary.json", grpo)
            first = _segment(root, config, rows, device, "ppo", state, counter, pause=midpoint)
            _write(root / "ppo" / "midpoint.json", first)
            if stop_after is not None:
                print(f"paused_run={root.name} e2_smoke=PAUSED")
                return
        if open_run(runs_dir, root.name) != config:
            raise ValueError("Configuration changed during E2")
        grpo = json.loads((root / "grpo" / "summary.json").read_bytes())
        first = json.loads((root / "ppo" / "midpoint.json").read_bytes())
        ppo = _segment(root, config, rows, device, "ppo", state, counter, restart=True)
        state["stage"] = "compare"
        _, final = read_last(root)
        if (ppo["restored_round"] != midpoint or final["round"] != len(ids)
                or final["cursor"]["global_step"] != ppo["steps"]
                or not any(k.startswith("critic.") for k in final["parameters"])):
            raise ValueError("Incomplete E2 checkpoint or missing critic")
        ppo["segment_seconds"] += first["segment_seconds"]
        arms = dict(grpo=grpo, ppo=ppo)
        initial = {key: _metrics(root, key, arm, ids, config) for key, arm in arms.items()}
        same_first = initial["ppo"] == initial["grpo"]
        review = [key for key, arm in arms.items() if arm["signal"] != "UPDATED"
                  or arm["first_ratio_max_deviation"] > config["loss"]["eps_low"]]
        if not same_first:
            review.append("first_sample_mismatch")
        if (ppo["policy_only_grad_norm_first"] <= 0 or not ppo["ev_defined_steps"]
                or min(ppo["critic_grad_steps"], ppo["critic_changed_steps"],
                       ppo["changed_steps"]) < ppo["steps"]):
            review.append("ppo_gradients_or_ev")
        keys = ["correctness", "reward_mean", "budget_generated_tokens", "active_seconds",
                "generated_tokens_per_active_second", "mean_clip_fraction", "mean_ref_k3",
                "segment_seconds", "generated_tokens_per_segment_second"]
        if device.type == "cuda":
            for arm in arms.values():
                arm["segment_gpu_hours"] = arm["segment_seconds"] / 3600
            keys += ["peak_mem_allocated", "peak_mem_reserved", "segment_gpu_hours"]
        summary = dict(json.loads((root / "run.json").read_bytes()), task="countdown", split="train",
                       scope="E2" if device.type == "cuda" else "synthetic_cpu",
                       gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                       torch=str(torch.__version__), cuda=torch.version.cuda, peft=version("peft"),
                       transformers=version("transformers"), model=config["models"][0]["id"],
                       revision=config["models"][0]["revision"], base_sha256=config["start"]["base_sha256"],
                       adapter_sha256=config["start"]["tasks"]["countdown"]["adapter_sha256"],
                       verifier=config["verifier"], train_sha256=config["train_sha256"], prompt_ids=ids,
                       train=config["train"], generation=config["generation"], gae=config["gae"],
                       budget_generated_tokens=sum(arm["budget_generated_tokens"] for arm in arms.values()),
                       grpo_loss=config["loss"], ppo_loss=config["ppo_loss"], first_sample_equal=same_first,
                       **arms, ppo_minus_grpo={key: ppo[key] - grpo[key] for key in keys},
                       review=review, status="REVIEW" if review else "PASS")
        for method, arm in arms.items():
            _write(root / method / "summary.json", arm)
        _write(root / "summary.json", summary)
    except Exception as error:
        _write(root / f"failure-{uuid.uuid4().hex}.json", dict(state, error=type(error).__name__,
               message=str(error), current_arm_generated_tokens=int(counter), **_peaks(device)))
        raise
    print(f"summary={root / 'summary.json'}")
    print(f"e2_smoke={summary['status']}")
    return summary


def run_e2(config: dict, runs_dir: Path, *, resume=None, stop_after=None) -> None:
    if (int(os.environ.get("WORLD_SIZE", "1")) != 1 or not torch.cuda.is_available()
            or not torch.cuda.is_bf16_supported()):
        raise ValueError("E2 requires a single process on an allocated BF16 CUDA device")
    device = torch.device("cuda", torch.cuda.current_device())
    _experiment(resolve_e2(config), runs_dir, device, resume=resume, stop_after=stop_after)
