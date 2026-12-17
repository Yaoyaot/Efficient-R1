"""Countdown S0 smoke and shared rank-local rollout loop."""

import copy
import gc
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter

import torch
from torch.nn.parallel import DistributedDataParallel as DDP
import yaml

from ..algorithms.grpo import group_advantage
from ..data.schema import read_split
from ..evaluation.evaluator import check_eval_settings, encode_prompts, score_tokens
from ..models.lora import attach_lora
from ..models.reference import load_m1_pair
from ..models.value_head import ActorCritic
from ..rewards.verifier import VERSION
from ..rollout.buffer import collect
from ..utils.config import MAIN_TASKS, load_config, read_yaml_mapping
from ..utils.logging import create_run
from ..utils.rng import seed_everything
from .grpo import update
from .ppo import build_targets, collect_ppo, update_ppo


def resolve(config: dict) -> dict:
    train, gen = config["train"], config["generation"]
    if (config["data"]["task"] != "countdown" or config["sampler"]["name"] != "s0"
            or train["rounds"] != 10 or train["policy_epochs"] != 2
            or train["microbatch_size"] not in (1, 2) or gen["group_size"] != 4
            or not 1 <= gen["max_new_tokens"] <= 384 or gen["max_prompt_tokens"] != 512
            or gen["temperature"] not in (0.8, 1.0)
            or not 0 < train["learning_rate"] <= 2e-5 or train["max_grad_norm"] != 1.0):
        raise ValueError("Expected the 10-round Countdown S0 smoke protocol")
    return resolve_assets(config)


def resolve_assets(config: dict) -> dict:
    algorithm = config["algorithm"]["name"]
    task = MAIN_TASKS.get(algorithm, "countdown")
    if config["data"]["task"] != task:
        raise ValueError("Training task and algorithm disagree")
    mask = read_yaml_mapping(Path(config["data"]["mask"]))
    evaluation = load_config(Path(mask["evaluation"]))
    check_eval_settings(evaluation)
    start = read_yaml_mapping(Path(config["start"]))
    loss = read_yaml_mapping(Path(config["algorithm"]["loss"]))
    if (start["lora"]["dropout"] != 0 or loss["reduction"] != "sequence"
            or loss["eps_low"] != loss["eps_high"]):
        raise ValueError("Expected zero dropout, symmetric clipping and sequence loss")
    assets = yaml.safe_load(Path(evaluation["assets"]).read_bytes())["models"]
    by_id = {item["id"]: item for item in assets}
    models = []
    # Keep filenames as values. Dots in keys are reserved for CLI overrides.
    for label, name in (("0.5B", "Qwen/Qwen2.5-0.5B-Instruct"), ("1.5B", evaluation["model"])):
        if label == "0.5B" and algorithm in ("grpo_ddp", "ppo_smoke", "pilot", *MAIN_TASKS):
            continue
        asset = by_id[name]
        files = [[key, value] for key, value in asset["files"].items()]
        models.append(dict(asset, label=label, files=files))
    if algorithm in ("pilot", *MAIN_TASKS):
        config = dict(config, val_sha256=evaluation["data"][task]["val_sha256"],
                      eval_generation=evaluation["generation"], eval_seed=evaluation["train"]["seed"])
    return dict(config, start=start, loss=loss, verifier=VERSION,
                models=models,
                system_prompt=evaluation["system_prompt"],
                manifest=evaluation["data"][task]["manifest"],
                train_sha256=mask["train_sha256"][task])


def training_rows(config: dict, world_size: int = 1) -> list[dict]:
    path = Path(config["manifest"])
    manifest = json.loads(path.read_bytes())
    if (manifest["task"] != "countdown"
            or manifest["splits"]["train"]["sha256"] != config["train_sha256"]):
        raise ValueError("Expected the pinned Countdown training split")
    rows = read_split(path, "train")
    return random.Random(config["train"]["seed"]).sample(rows, config["train"]["rounds"] * world_size)


def _load(asset, config, device, runs_dir):
    from scripts.prepare_assets import verify_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    start = config["start"]
    path = Path(asset["path"])
    snapshot = verify_model(asset, path)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    base = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.bfloat16).to(device)
    if asset["label"] == "0.5B":
        policy = attach_lora(base, start["lora"]).eval()
        reference = copy.deepcopy(policy).requires_grad_(False).eval()
    else:
        policy, reference = load_m1_pair(
            base, verified_base_sha256=snapshot["files"]["model.safetensors"]["sha256"],
            task=config["data"]["task"], start=start, runs_dir=runs_dir)
    return policy, reference, tokenizer


def _peaks(device):
    if device.type != "cuda":
        return {}
    return {"peak_mem_allocated": torch.cuda.max_memory_allocated(device),
            "peak_mem_reserved": torch.cuda.max_memory_reserved(device)}


def _write(path, record):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _log(stream, record):
    stream.write(json.dumps(record, allow_nan=False) + "\n")
    stream.flush()


def run_rounds(policy, reference, tokenizer, rows: list[dict], config: dict, *,
               directory: Path, metadata: dict, state: dict, counter: torch.Tensor,
               baseline_loss=None, checkpoints=None) -> dict:
    """Run each whole group through verification once and update twice on its fixed scores."""
    train, gen = config["train"], config["generation"]
    device = next(policy.parameters()).device
    # Autoregressive decoding takes a different number of forwards per rank.
    # Only the differentiable scoring pass may enter DDP.
    actor = policy.module if isinstance(policy, DDP) else policy
    ppo = isinstance(actor, ActorCritic)
    if ppo and (isinstance(policy, DDP) or baseline_loss is not None):
        raise ValueError("E2 PPO requires a single process and the project loss")
    collector = collect_ppo if ppo else collect
    end = (actor.actor if ppo else actor).generation_config.eos_token_id
    eos = {end} if isinstance(end, int) else set(end)
    if tokenizer.eos_token_id not in eos or tokenizer.pad_token_id is None:
        raise ValueError("Incompatible tokenizer EOS or padding")
    if (len(rows) != train["rounds"] or len(set(r["id"] for r in rows)) != len(rows)
            or any(r["split"] != "train" or r["task"] != "countdown" for r in rows)):
        raise ValueError("Expected one distinct Countdown training prompt per round")
    prompts = encode_prompts(rows, tokenizer, config)
    params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=train["learning_rate"], weight_decay=0.0)
    mixed = nonzero = changed = steps = trained = accepted = correct = truncated = 0
    rollout_seconds = train_seconds = 0.
    max_sampling_error = max_first_ratio_error = max_clip = max_second_ratio_error = 0.
    first_ref_error = first_kl = None
    offset = 0
    prior = {}
    if checkpoints is not None and checkpoints.resume:
        state["stage"] = "restore"
        prior = checkpoints.restore(actor, optimizer)
        offset = checkpoints.restored_round
        steps, trained = prior["steps"], prior["train_tokens"]
        accepted, mixed = prior["accepted_tokens"], prior["mixed_groups"]
        counter.fill_(accepted)
        changed, nonzero = prior["changed_steps"], prior["nonzero_grad_steps"]
        correct, truncated = prior["correct"], prior["truncated"]
        train_seconds, rollout_seconds = prior["train_s"], prior["rollout_s"]
        first_kl, first_ref_error = prior["initial_kl_ref"], prior["initial_ref_abs_max"]
        max_clip, max_sampling_error = prior["max_clip_fraction"], prior["sampling_old_abs_max"]
        max_first_ratio_error = prior["first_ratio_max_deviation"]
        max_second_ratio_error = prior["second_ratio_max_deviation"]

    def progress(completed):
        peaks = {key: max(value, prior.get(key, 0)) for key, value in _peaks(device).items()}
        return dict(steps=steps, budget_generated_tokens=accepted, accepted_tokens=accepted,
                    completions=completed * gen["group_size"], correct=correct, truncated=truncated,
                    rollout_s=rollout_seconds, train_s=train_seconds, initial_kl_ref=first_kl,
                    train_tokens=trained, mixed_groups=mixed, nonzero_grad_steps=nonzero,
                    changed_steps=changed, initial_ref_abs_max=first_ref_error,
                    sampling_old_abs_max=max_sampling_error, first_ratio_max_deviation=max_first_ratio_error,
                    second_ratio_max_deviation=max_second_ratio_error, max_clip_fraction=max_clip,
                    signal="UPDATED" if (ppo or mixed) and nonzero and changed else "NO_SIGNAL", **peaks)

    mode = "a" if offset else "x"
    with (directory / "samples.jsonl").open(mode, encoding="utf-8") as samples, (
            directory / "steps.jsonl").open(mode, encoding="utf-8") as logs:
        for index in range(offset + 1, len(rows) + 1):
            row, ids = rows[index - 1], prompts[index - 1]
            version = steps
            state.update(stage="rollout", round=index, prompt_id=row["id"], policy_step=steps)
            started = perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                rollout = collector(actor, reference, {row["id"]: ids}, **gen, eos_ids=eos,
                                    pad_id=tokenizer.pad_token_id, policy_version=version,
                                    generated_counter=counter, score_batch_size=train["microbatch_size"])
            batch = rollout.batch
            state["stage"] = "verify"
            scored = [score_tokens(row, tokens, tokenizer, eos, gen["max_new_tokens"])
                      for tokens in batch.completion_ids()]
            lengths = [s["generated_tokens"] for s in scored]
            accepted += sum(lengths)
            if (lengths != batch.lengths.tolist() or accepted != counter.item()
                    or tuple(s["finish_reason"] for s in scored) != batch.finish_reasons):
                raise RuntimeError("Generation, verification and action mask disagree")
            rewards = torch.tensor([s["reward"] for s in scored], device=device)
            mixed += int(bool((rewards != rewards[0]).any()))
            if ppo:
                targets = build_targets(rewards, rollout.old_values, batch.action_mask, **config["gae"])
                adv = targets.advantages
                if not torch.allclose(targets.returns[targets.done], rewards, atol=1e-6):
                    raise RuntimeError("Terminal value target disagrees with verifier")
            else:
                adv = group_advantage(rewards[None]).flatten()
            signal = bool(adv.any())
            correct += sum(s["correctness"] for s in scored)
            truncated += batch.finish_reasons.count("length")
            gap = (batch.sampling_logp - rollout.old_logp)[batch.action_mask]
            error = gap.abs()
            if index == 1:
                first_ref_error = (rollout.old_logp - rollout.ref_logp).abs().max().item()
                if first_ref_error != 0.:
                    raise RuntimeError(f"Policy and reference disagree at initialization: {first_ref_error}")
            common = dict(metadata, round=index, prompt_id=row["id"], rollout_version=version,
                          budget_generated_tokens=accepted, accepted_tokens=accepted,
                          reward_mean=rewards.mean().item(), reward_std=rewards.std(correction=0).item(),
                          correctness=sum(s["correctness"] for s in scored) / len(scored),
                          zero_adv_group_rate=float(not signal), entropy=batch.entropy_mean,
                          completion_len_mean=sum(lengths) / len(lengths),
                          completion_len_p95=sorted(lengths)[math.ceil(.95 * len(lengths)) - 1],
                          trunc_rate=batch.finish_reasons.count("length") / len(scored),
                          sampling_old_abs_max=error.max().item(), sampling_old_abs_mean=error.mean().item(),
                          sampler_stats={"drawn": 1, "accepted": 1, "discarded": 0})
            max_sampling_error = max(max_sampling_error, common["sampling_old_abs_max"])
            sample = dict(common, prompt_token_ids=ids, completions=scored)
            if ppo:
                # Aligned to each completion's actual token IDs, including sampled EOS.
                fields = dict(advantages=adv, returns=targets.returns, rewards=targets.rewards,
                              old_values=rollout.old_values, old_logp=rollout.old_logp,
                              ref_logp=rollout.ref_logp)
                for key, tensor in fields.items():
                    sample[key] = [x.tolist() for x in tensor[batch.action_mask].cpu().split(lengths)]
            else:
                sample["advantages"] = adv.tolist()
            if isinstance(policy, DDP):
                # Row-major, aligned to the concatenated unpadded completion IDs (EOS included).
                sample["sampling_minus_old"] = gap.tolist()
            _log(samples, sample)
            rollout_s = perf_counter() - started
            rollout_seconds += rollout_s
            for epoch in range(1, train["policy_epochs"] + 1):
                state.update(stage="update", policy_epoch=epoch, policy_step=steps)
                started = perf_counter()
                if ppo:
                    result = update_ppo(policy, optimizer, rollout, targets, rollout_version=version,
                                        train=train, loss=config["ppo_loss"], probe_policy=steps == 0)
                else:
                    result = update(policy, optimizer, rollout, adv, rollout_version=version,
                                    train=train, loss=config["loss"], baseline_loss=baseline_loss)
                train_s = perf_counter() - started
                train_seconds += train_s
                if steps == 0:
                    first_kl = result["kl_ref_k3"]
                steps += 1
                trained += result["valid_tokens"]
                nonzero += int(result["grad_norm"] > 0)
                changed += int(result["adapter_delta_l2"] > 0)
                deviation = max(abs(result[k] - 1) for k in ("ratio_min", "ratio_max"))
                if epoch == 1:
                    max_first_ratio_error = max(max_first_ratio_error, deviation)
                else:
                    max_second_ratio_error = max(max_second_ratio_error, deviation)
                max_clip = max(max_clip, result["clip_fraction"])
                _log(logs, dict(common, **result, policy_epoch=epoch, policy_version=steps - 1,
                                policy_step=steps, train_tokens=trained, kl_ref=result["kl_ref_k3"],
                                rollout_s=rollout_s if epoch == 1 else 0.,
                                train_s=train_s, **_peaks(device)))
            prefix = f"rank={metadata['rank']} " if "rank" in metadata else ""
            print(f"{prefix}round={index} steps={steps} generated={accepted} mixed_groups={mixed} "
                  f"changed_steps={changed}", flush=True)
            if checkpoints is not None:
                state.update(stage="checkpoint", policy_step=steps)
                if checkpoints.boundary(index, actor, optimizer, progress(index)):
                    return progress(index)
    if trained != accepted * train["policy_epochs"] or steps != len(rows) * train["policy_epochs"]:
        raise RuntimeError("Incomplete training window or inconsistent action count")
    return progress(len(rows))


def _run_model(config, asset, rows, device, runs_dir, directory, metadata, state, counter, baseline_factory):
    seed_everything(config["train"]["seed"])
    policy, reference, tokenizer = _load(asset, config, device, runs_dir)
    baseline = baseline_factory(policy, tokenizer, directory, config) if baseline_factory else None
    seed_everything(config["train"]["seed"])
    return run_rounds(policy, reference, tokenizer, rows, config, directory=directory,
                      metadata=dict(metadata, model=asset["label"]), state=state, counter=counter,
                      baseline_loss=baseline)


def run_smoke(config: dict, runs_dir: Path, *, baseline_factory=None) -> None:
    import peft
    import transformers

    if int(os.environ.get("WORLD_SIZE", "1")) != 1 or not torch.cuda.is_available():
        raise ValueError("GRPO smoke requires a single process on an allocated CUDA device")
    if not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 unavailable on this device")
    config = resolve(config)
    config["backend"] = "trl-0.19.0-loss" if baseline_factory else "project"
    device = torch.device("cuda", torch.cuda.current_device())
    root = create_run(runs_dir, config)
    print(f"run_dir={root}", flush=True)
    metadata = dict(json.loads((root / "run.json").read_bytes()), task="countdown", world_size=1,
                    backend=config["backend"])
    state = {"stage": "data"}
    counter = None
    started = perf_counter()
    summary = dict(metadata, verifier=VERSION, train_sha256=config["train_sha256"],
                   generation=config["generation"], loss=config["loss"], train=config["train"],
                   torch=str(torch.__version__), peft=peft.__version__, transformers=transformers.__version__,
                   gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda, models={})
    try:
        rows = training_rows(config)
        summary["prompt_ids"] = [r["id"] for r in rows]
        for model in config["models"]:
            label = model["label"]
            asset = dict(model, files=dict(model["files"]))
            state = {"stage": "load", "model": label}
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            counter = torch.zeros((), dtype=torch.long, device=device)
            directory = root / label
            directory.mkdir()
            print(f"model={label}", flush=True)
            result = _run_model(config, asset, rows, device, runs_dir, directory, metadata, state,
                                counter, baseline_factory)
            result.update(revision=asset["revision"], base_sha256=asset["files"]["model.safetensors"],
                          adapter_sha256=(config["start"]["tasks"]["countdown"]["adapter_sha256"]
                                          if label == "1.5B" else None))
            summary["models"][label] = result
            _write(directory / "summary.json", result)
            print(label, json.dumps(result, allow_nan=False), flush=True)
            counter = None
        summary["elapsed_seconds"] = perf_counter() - started
        summary["budget_generated_tokens"] = sum(
            m["budget_generated_tokens"] for m in summary["models"].values())
        review = [name for name, model in summary["models"].items()
                  if (model["signal"] != "UPDATED" and (name == "1.5B" or model["mixed_groups"]))
                  or model["first_ratio_max_deviation"] > config["loss"]["eps_low"]]
        summary["review_models"] = review
        summary["status"] = "REVIEW" if review else "PASS"
        _write(root / "summary.json", summary)
    except Exception as error:
        _write(root / "failure.json", dict(state, error=type(error).__name__, message=str(error),
               current_model_generated_tokens=int(counter) if counter is not None else 0,
               completed=summary["models"], **_peaks(device)))
        raise
    print(f"summary={root / 'summary.json'}")
    print(f"grpo_smoke={summary['status']}")
