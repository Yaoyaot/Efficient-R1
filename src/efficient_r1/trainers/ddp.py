"""One-node, one-Countdown-group-per-rank DDP smoke with shared local artifacts."""

from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter
import uuid

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from ..distributed.schedule import rank_rows
from ..utils.checkpoint import RoundCheckpoints, stop_requests
from ..utils.logging import create_run, open_run
from ..utils.rng import seed_everything
from .online_loop import _load, _log, _peaks, _write, resolve, run_rounds, training_rows


@torch.no_grad()
def _adapter_digest(policy):
    params = [p for p in policy.parameters() if p.requires_grad]
    weights = torch.nn.utils.parameters_to_vector(params).cpu().numpy()
    return hashlib.sha256(weights.tobytes()).hexdigest()


def _merge_steps(root, paths, config, prompt_ids):
    """Reduce local diagnostics by their own counts, once all workers have closed the logs."""
    workers = [[json.loads(line) for line in (path / "steps.jsonl").read_bytes().splitlines()]
               for path in paths]
    epochs = config["train"]["policy_epochs"]
    expected = config["train"]["rounds"] * epochs
    if any(len(worker) != expected for worker in workers):
        raise RuntimeError("Missing worker steps")
    generated = trained = 0
    max_clip = 0.0
    with (root / "global_steps.jsonl").open("x", encoding="utf-8") as out:
        for i, logs in enumerate(zip(*workers)):
            index, epoch = divmod(i, epochs)
            tokens = sum(x["valid_tokens"] for x in logs)
            count = len(paths) * config["generation"]["group_size"]
            denominator = count if config["loss"]["reduction"] == "sequence" else tokens
            if any(x["policy_step"] != i + 1 or x["policy_version"] != i
                   or x["rollout_version"] != index * epochs or x["round"] != index + 1
                   or x["policy_epoch"] != epoch + 1 or x["rank"] != rank
                   or x["prompt_id"] != prompt_ids[index * len(paths) + rank]
                   or x["global_valid_tokens"] != tokens or x["denominator"] != denominator
                   for rank, x in enumerate(logs)):
                raise RuntimeError(f"Worker schedule or normalization mismatch at step {i+1}")
            if epoch == 0:
                generated += tokens
            trained += tokens
            if (generated != sum(x["budget_generated_tokens"] for x in logs)
                    or generated != sum(x["accepted_tokens"] for x in logs)
                    or trained != sum(x["train_tokens"] for x in logs)):
                raise RuntimeError(f"Token accounting mismatch at step {i+1}")
            first = logs[0]
            same = ("loss", "grad_norm", "adapter_delta_l2")
            if any(not math.isclose(x[k], first[k], abs_tol=1e-6, rel_tol=1e-5)
                   for x in logs for k in same):
                raise RuntimeError(f"Worker updates diverged at step {i+1}")
            metrics = {k: sum(x[k] * x["valid_tokens"] for x in logs) / tokens
                       for k in ("ratio_mean", "clip_fraction", "outside_fraction", "kl_ref",
                                 "kl_old_new", "entropy", "sampling_old_abs_mean")}
            max_clip = max(max_clip, metrics["clip_fraction"])
            record = {k: first[k] for k in (*same, "round", "policy_step", "policy_epoch",
                                             "rollout_version", "policy_version", "run_id")}
            _log(out, dict(record, **metrics, denominator=denominator, valid_tokens=tokens,
                           budget_generated_tokens=generated, accepted_tokens=generated, train_tokens=trained,
                           ratio_min=min(x["ratio_min"] for x in logs),
                           ratio_max=max(x["ratio_max"] for x in logs),
                           mixed_groups=sum(int(not x["zero_adv_group_rate"]) for x in logs)))
    return generated, trained, max_clip


def summarize(root: Path, config: dict, prompt_ids: list[str], elapsed: float) -> dict:
    size = config["world_size"]
    paths = [root / f"rank-{i}" for i in range(size)]
    ranks = [json.loads((p / "summary.json").read_bytes()) for p in paths]
    if (len(set(prompt_ids)) != len(prompt_ids)
            or any(r["prompt_ids"] != prompt_ids[i::size] or r["rank"] != i
                   for i, r in enumerate(ranks))):
        raise RuntimeError("Repeated or misplaced prompt group")
    for field in ("steps", "nonzero_grad_steps", "changed_steps", "final_adapter_sha256"):
        if len({r[field] for r in ranks}) != 1:
            raise RuntimeError(f"Workers disagree on {field}")
    generated, trained, max_clip = _merge_steps(root, paths, config, prompt_ids)
    totals = {k: sum(r[k] for r in ranks) for k in (
        "budget_generated_tokens", "accepted_tokens", "train_tokens", "mixed_groups",
        "completions", "correct", "truncated")}
    if (generated != totals["budget_generated_tokens"] or generated != totals["accepted_tokens"]
            or trained != totals["train_tokens"] or trained != generated * config["train"]["policy_epochs"]):
        raise RuntimeError("Inconsistent global budget")
    gaps = sorted(abs(v) for p in paths for line in (p / "samples.jsonl").read_bytes().splitlines()
                  for v in json.loads(line)["sampling_minus_old"])
    if len(gaps) != generated:
        raise RuntimeError("Expected one sampling discrepancy per action")
    peaks = {key: max(r[key] for r in ranks) for key in (
        "peak_mem_allocated", "peak_mem_reserved", "first_ratio_max_deviation",
        "second_ratio_max_deviation") if key in ranks[0]}
    updates = {key: ranks[0][key] for key in ("steps", "changed_steps", "nonzero_grad_steps",
                                               "final_adapter_sha256")}
    ok = (totals["mixed_groups"] and updates["changed_steps"] and updates["nonzero_grad_steps"]
          and peaks["first_ratio_max_deviation"] <= config["loss"]["eps_low"])
    return dict(json.loads((root / "run.json").read_bytes()), **totals, **peaks, **updates,
                status="PASS" if ok else "REVIEW", world_size=size, backend=config["backend"],
                task="countdown", model=config["models"][0]["id"], verifier=config["verifier"],
                base_sha256=config["start"]["base_sha256"], train_sha256=config["train_sha256"],
                initial_adapter_sha256=config["start"]["tasks"]["countdown"]["adapter_sha256"],
                generation=config["generation"], train=config["train"], loss=config["loss"],
                groups=len(prompt_ids), adapter_match=True, training_wall_s=elapsed, max_clip_fraction=max_clip,
                generated_tokens_per_second=generated / elapsed, sampling_old_abs_max=gaps[-1],
                sampling_old_abs_mean=sum(gaps) / len(gaps),
                sampling_old_abs_p99=gaps[math.ceil(.99 * len(gaps)) - 1],
                ranks=ranks)


def _worker(config, runs_dir, device, *, resume=None, stop_after=None):
    rank, size = dist.get_rank(), dist.get_world_size()
    config = dict(config, world_size=size, backend=dist.get_backend())
    every = config.get("checkpoint_every", 0)
    if type(every) is not int or not 0 <= every <= config["train"]["rounds"]:
        raise ValueError("Invalid checkpoint interval")
    if (resume is not None or stop_after is not None) and not every:
        raise ValueError("Use configs/grpo_resume.yaml to enable checkpoints")
    if stop_after is not None and not 1 <= stop_after < config["train"]["rounds"]:
        raise ValueError("Pause only at an intermediate round")
    name = [resume]
    if resume is None and rank == 0:
        name[0] = create_run(runs_dir, config).name
    dist.broadcast_object_list(name, src=0)
    if open_run(runs_dir, name[0]) != config:
        raise ValueError("Workers require identical configuration, backend and world size")
    root = runs_dir / name[0]
    if (root / "summary.json").exists():
        raise ValueError("This run has already completed")
    if rank == 0:
        print(f"run_dir={root}", flush=True)
    directory = root / f"rank-{rank}"
    if resume is None:
        directory.mkdir()
    state = {"stage": "load", "rank": rank}
    counter = torch.zeros((), dtype=torch.long, device=device)
    try:
        draw = training_rows(config, size)
        rows = rank_rows(draw, rank, size, config["train"]["rounds"])
        metadata = json.loads((root / "run.json").read_bytes())
        seed = config["train"]["seed"]
        seed_everything(seed)
        (model,) = config["models"]
        asset = dict(model, files=dict(model["files"]))
        policy, reference, tokenizer = _load(asset, config, device, runs_dir)
        devices = [device.index] if device.type == "cuda" else None
        ddp = DDP(policy, device_ids=devices, broadcast_buffers=False).eval()
        local_seed = (seed + rank) % 2**32
        seed_everything(local_seed)
        metadata.update(task="countdown", model=model["label"], backend=config["backend"],
                        rank=rank, world_size=size, sampling_seed=local_seed)
        dist.barrier()
        started = perf_counter()
        checkpoints = None
        with stop_requests(bool(every)) as stopping:
            if every:
                checkpoints = RoundCheckpoints(root, config, draw, device, resume=resume is not None,
                                                stop_after=stop_after, stopping=stopping)
            result = run_rounds(ddp, reference, tokenizer, rows, config, directory=directory,
                                metadata=metadata, state=state, counter=counter, checkpoints=checkpoints)
        state["stage"] = "finish"
        dist.barrier()
        elapsed = perf_counter() - started
        if checkpoints is not None:
            if checkpoints.paused:
                if rank == 0:
                    print(f"paused_run={root.name}", flush=True)
                    print(f"world_size={size} steps={result['steps']} grpo_ddp=PAUSED", flush=True)
                return
            elapsed += checkpoints.previous_seconds
        result.update(rank=rank, sampling_seed=local_seed, prompt_ids=[r["id"] for r in rows],
                      final_adapter_sha256=_adapter_digest(ddp), device=str(device))
        _write(directory / "summary.json", result)
        dist.barrier()
        if rank == 0:
            state["stage"] = "aggregate"
            summary = summarize(root, config, [r["id"] for r in draw], elapsed)
            summary["torch"] = str(torch.__version__)
            if checkpoints is not None:
                summary["restored_round"] = checkpoints.restored_round
            if device.type == "cuda":
                import peft
                import transformers

                summary.update(cuda=torch.version.cuda, nccl=torch.cuda.nccl.version(),
                               gpu=torch.cuda.get_device_name(device), peft=peft.__version__,
                               transformers=transformers.__version__)
            _write(root / "summary.json", summary)
        dist.barrier()
        if rank == 0:
            print(f"summary={root / 'summary.json'}", flush=True)
            print(f"world_size={size} steps={summary['steps']} changed={summary['changed_steps']} "
                  f"grpo_ddp={summary['status']}", flush=True)
    except Exception as error:
        filename = "failure.json" if resume is None else f"resume-failure-{uuid.uuid4().hex}.json"
        _write(directory / filename, dict(state, error=type(error).__name__, message=str(error),
                                          generated_tokens=int(counter), **_peaks(device)))
        raise


def run_ddp(config: dict, runs_dir: Path, *, resume=None, stop_after=None) -> None:
    size = int(os.environ.get("WORLD_SIZE", "0"))
    local = int(os.environ.get("LOCAL_RANK", "-1"))
    if (size not in (2, 4) or int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != size
            or not 0 <= local < size or torch.cuda.device_count() < size or not dist.is_nccl_available()):
        raise ValueError("Use torchrun on one node with 2 or 4 allocated GPUs and NCCL")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if not torch.cuda.is_bf16_supported():
        raise ValueError(f"BF16 unavailable on {device}")
    resolved = resolve(config)
    torch.cuda.reset_peak_memory_stats(device)
    dist.init_process_group("nccl", timeout=timedelta(minutes=5), device_id=device)
    try:
        _worker(resolved, runs_dir, device, resume=resume, stop_after=stop_after)
    finally:
        dist.destroy_process_group()
