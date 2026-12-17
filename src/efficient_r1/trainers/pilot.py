"""Shared GRPO worker for Countdown pilots and the frozen E4/E5 matrices."""

from datetime import timedelta
import gc
import json
import os
from pathlib import Path
import random
from time import perf_counter
import uuid

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from ..algorithms.grpo import group_advantage
from ..data.schema import read_split
from ..distributed.sampler import commit_round, select_round
from ..evaluation.evaluator import encode_prompts, evaluate_batch, score_tokens
from ..evaluation.metrics import summarize
from ..rollout.buffer import collect
from ..sampling.bds import BDSSampler
from ..sampling.budget import GroupReport, GroupUsage
from ..sampling.difficulty import DifficultySampler
from ..sampling.post_filter import PostFilterSampler
from ..sampling.uniform import UniformSampler
from ..utils.checkpoint import RoundCheckpoints, read_last, stop_requests
from ..utils.config import MAIN_TASKS, read_yaml_mapping
from ..utils.logging import _source_hash, create_run, open_run
from ..utils.rng import seed_everything
from ..utils.sft_checkpoint import _capture_rng, _restore_rng
from . import countdown_main as main_protocol
from .ddp import _adapter_digest
from .grpo import update
from .online_loop import _load, _log, _peaks, _write, resolve_assets
from .pilot_report import audit, combine

_METHODS = dict(s0=UniformSampler, s1=PostFilterSampler, s2=DifficultySampler, s3=BDSSampler)


def resolve(config: dict) -> dict:
    train, gen, data = config["train"], config["generation"], config["data"]
    sampler = config["sampler"]
    scope = config.get("scope", "calibration")
    if scope == "budget_pilot":
        if (sampler["name"] != "pair" or train["budget"] != 200000 or "rounds" in train
                or (data["train_size"], data["val_size"]) != (1000, 100)
                or not 1 <= config["session_minutes"] <= 110 or config["checkpoint_every"] != 100):
            raise ValueError("Expected paired 200k pilot without a fixed round cap")
    elif (scope != "calibration" or not 1 <= train["rounds"] <= 45
          or not 1 <= config["checkpoint_every"] <= 45 or not 1 <= train["budget"] <= 30000
          or not 1 <= data["train_size"] <= 1000 or not 1 <= data["val_size"] <= 16):
        raise ValueError("Expected the bounded Countdown calibration protocol")
    if (data["task"] != "countdown" or sampler["name"] not in ("pair", *_METHODS)
            or train["policy_epochs"] != 2 or train["microbatch_size"] not in (1, 2)
            or not 0 < train["learning_rate"] <= 2e-5 or train["max_grad_norm"] != 1.
            or gen["group_size"] != 4
            or gen["max_prompt_tokens"] != 512 or gen["max_new_tokens"] != 384
            or gen["temperature"] != 0.8):
        raise ValueError("Unexpected Countdown GRPO protocol")
    settings = {k: read_yaml_mapping(Path(sampler[k])) for k in ("post_filter", "difficulty", "bds")}
    return resolve_assets(dict(config, sampler=dict(name=sampler["name"], **settings)))


def _data(cfg):
    path = Path(cfg["manifest"])
    manifest = json.loads(path.read_bytes())
    data = cfg["data"]
    if manifest["task"] != data["task"]:
        raise ValueError("Manifest task differs from training task")
    subsets = []
    for split in ("train", "val"):
        if manifest["splits"][split]["sha256"] != cfg[split + "_sha256"]:
            raise ValueError(f"Unpinned {split} split")
        rows = read_split(path, split)
        if cfg.get("scope") in MAIN_TASKS:
            if len(rows) != data[split + "_size"]:
                raise ValueError(f"Unexpected {data['task']} {split} count")
            subsets.append(rows)
        else:
            rng = random.Random(f"pilot:{data['subset_seed']}:{split}")
            subsets.append(rng.sample(rows, data[split + "_size"]))
    return subsets


def _controller(cfg, rows, root, state):
    train, gen, options = cfg["train"], cfg["generation"], cfg["sampler"]
    method = options["name"]
    extra = {"s0": {}, "s1": options["post_filter"], "s2": options["difficulty"],
             "s3": {**options["difficulty"], **options["bds"]}}[method]
    return _METHODS[method](rows, root / "ledger.jsonl", seed=train["seed"], world_size=cfg["world_size"],
                            limit=train["budget"], policy_epochs=train["policy_epochs"],
                            group_size=gen["group_size"], max_new_tokens=gen["max_new_tokens"],
                            resume=state, **extra)


class PilotCheckpoints(RoundCheckpoints):
    """Generated tokens include all attempts. Only accepted groups reach AdamW."""

    def _cursor(self, index, records):
        state = records[0]["progress"]["sampler"]["budget"]
        epochs = self.config["train"]["policy_epochs"]
        if (index != state["rounds"] or len(records) != self.size
                or not 1 <= index <= self.config["train"]["rounds"]):
            raise ValueError("Invalid pilot checkpoint boundary")
        steps = state["policy_step"]
        for rank, entry in enumerate(records):
            p = entry["progress"]
            if (entry["rank"] != rank or p["steps"] != steps
                    or p["train_tokens"] != p["accepted_tokens"] * epochs
                    or not 0 <= p["accepted_tokens"] <= p["budget_generated_tokens"]):
                raise ValueError("Pilot worker cursor mismatch")
        totals = {k: sum(x["progress"][k] for x in records)
                  for k in ("budget_generated_tokens", "accepted_tokens", "train_tokens")}
        if any(totals[k] != state[k] for k in ("budget_generated_tokens", "accepted_tokens")):
            raise ValueError("Sampler and worker totals differ")
        return dict(global_step=steps, policy_version=steps, ledger_sha256=state["ledger_sha256"], **totals)


def _validate(actor, tokenizer, rows, cfg, eos, directory, label, device):
    # Use the same eval streams at both endpoints. Keep rollout RNG independent of validation.
    dist.barrier()
    started = perf_counter()
    rng = _capture_rng(device)
    try:
        seed_everything((cfg["eval_seed"] + dist.get_rank()) % 2**32)
        local = rows[dist.get_rank()::dist.get_world_size()]
        prompts = encode_prompts(local, tokenizer, cfg)
        gen = cfg["eval_generation"]
        size = gen["batch_size"]
        records = []
        for i in range(0, len(local), size):
            if cfg.get("scope") == "gsm8k_main" and dist.get_rank() == 0 and i % (size * 10) == 0:
                print(f"{directory.parent.name} validation={label} rank0={i}/{len(local)}", flush=True)
            records.extend(evaluate_batch(local[i:i+size], prompts[i:i+size], tokenizer, actor, gen, eos))
        _write(directory / f"{label}.json", records)
        shards = [None] * dist.get_world_size()
        dist.all_gather_object(shards, records)
        result = summarize([r for shard in shards for r in shard])
        if result["questions"] != len(rows):
            raise RuntimeError("Missing validation questions")
        return dict(result, seconds=perf_counter() - started)
    finally:
        _restore_rng(rng, device)


def _sample(actor, ref, tokenizer, row, ids, cfg, version, eos, counter):
    gen = cfg["generation"]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=counter.is_cuda):
        r = collect(actor, ref, {row["id"]: ids}, **gen, eos_ids=eos,
                    pad_id=tokenizer.pad_token_id, policy_version=version, generated_counter=counter,
                    score_batch_size=cfg["train"]["microbatch_size"])
    batch = r.batch
    usage, = GroupUsage.from_samples(batch)
    answers = [score_tokens(row, t, tokenizer, eos, gen["max_new_tokens"]) for t in batch.completion_ids()]
    if (tuple(a["generated_tokens"] for a in answers) != usage.lengths
            or tuple(a["finish_reason"] for a in answers) != usage.finish_reasons
            or (version == 0 and not torch.equal(r.old_logp, r.ref_logp))):
        raise RuntimeError("Verifier, action lengths or initial reference mismatch")
    rewards = torch.tensor([a["reward"] for a in answers], dtype=torch.float32, device=counter.device)
    adv = group_advantage(rewards[None]).flatten()
    gap = (batch.sampling_logp - r.old_logp)[batch.action_mask].abs()
    record = dict(prompt_id=row["id"], difficulty_bin=row["difficulty_bin"], rollout_version=version,
                  completions=answers, advantages=adv.tolist(), entropy=batch.entropy_mean,
                  reward_mean=rewards.mean().item(), sampling_old_abs_max=gap.max().item(),
                  sampling_old_abs=gap.tolist())
    return GroupReport(usage, tuple(a["correctness"] for a in answers)), (r, adv), record


def _warmup_report(cfg, cp, progress, generated):
    """Estimate E5 time from the first real S0 rounds without extra generation."""
    peaks = ("peak_mem_allocated", "peak_mem_reserved")
    if cp.device.type == "cuda":
        maximum = torch.tensor([progress[k] for k in peaks], device=cp.device, dtype=torch.long)
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    if cp.rank != 0:
        return
    root = cp.root.parent
    baseline = json.loads((root / "baseline.json").read_bytes())
    data = cfg["data"]
    arms = len(cfg["seeds"]) * len(cfg["methods"])
    speed = generated / progress["train_wall_s"]
    train_seconds = (arms * cfg["train"]["budget"] - generated) / speed
    eval_seconds = arms * (data["interim_val_size"] + data["val_size"]) * baseline["seconds"] / baseline["questions"]
    estimate = dict(arm=cp.root.name, rounds=cfg["sampler"]["difficulty"]["warmup_rounds"],
                    generated_tokens=generated, train_wall_s=progress["train_wall_s"],
                    generated_tokens_per_second=speed, baseline_seconds=baseline["seconds"],
                    estimated_remaining_train_s=train_seconds, estimated_remaining_validation_s=eval_seconds,
                    estimated_remaining_e5_hours=(train_seconds + eval_seconds) / 3600)
    if cp.device.type == "cuda":
        estimate.update(zip(peaks, maximum.tolist()))
    _write(root / "warmup.json", estimate)
    print(f"warmup={root / 'warmup.json'} {json.dumps(estimate)}", flush=True)


def _rounds(cfg, rows, actor, ref, tokenizer, eos, ddp, opt, cp, counts, counter, state, val):
    train = cfg["train"]
    prompts = encode_prompts(rows, tokenizer, cfg)
    pool = {r["id"]: (r, ids) for r, ids in zip(rows, prompts, strict=True)}
    sampler = None
    if cp.rank == 0:
        sampler = _controller(cfg, rows, cp.root, counts.pop("sampler", None))
    mode = "a" if cp.resume else "x"
    dist.barrier()
    started = perf_counter()
    with (cp.directory / "samples.jsonl").open(mode, encoding="utf-8") as samples, (
            cp.directory / "steps.jsonl").open(mode, encoding="utf-8") as steps:

        def generate(key, version):
            if version != counts["steps"]:
                raise RuntimeError("Stale sampler policy version")
            report, payload, record = _sample(actor, ref, tokenizer, *pool[key], cfg, version, eos, counter)
            _log(samples, dict(record, rank=cp.rank, round=index))
            counts["budget_generated_tokens"] += sum(report.usage.lengths)
            return report, payload

        for index in range(cp.restored_round + 1, train["rounds"] + 1):
            state.update(stage="sample", round=index)
            tick = perf_counter()
            selection = select_round(sampler, generate)
            if selection is None:
                raise RuntimeError("No global reservation at a scheduled round")
            decision, payload = selection
            del selection
            sampled = perf_counter()
            if int(counter) != counts["budget_generated_tokens"]:
                raise RuntimeError("Uncharged generation")
            version = counts["steps"]
            if not decision.skipped:
                state.update(stage="update")
                rollout, adv = payload
                key = decision.accepted_ids[cp.rank]
                if rollout.batch.prompt_ids != (key,):
                    raise RuntimeError("Rank received the wrong group")
                counts["accepted_tokens"] += int(rollout.batch.lengths.sum())
                for epoch in range(1, train["policy_epochs"] + 1):
                    result = update(ddp, opt, rollout, adv, rollout_version=version, train=train, loss=cfg["loss"])
                    counts["steps"] += 1
                    counts["train_tokens"] += result["valid_tokens"]
                    _log(steps, dict(result, round=index, rank=cp.rank, prompt_id=key, policy_epoch=epoch,
                                     rollout_version=version, policy_step=counts["steps"],
                                     policy_version=counts["steps"] - 1))
                del rollout, adv
            del payload
            updated = perf_counter()
            state.update(stage="commit")
            row = commit_round(sampler, policy_steps=counts["steps"] - version)
            done = [False, 0]
            if cp.rank == 0:
                done[0] = not sampler.budget.can_reserve(cp.size)
                done[1] = row["budget_generated_tokens"]
                counts["timings"].append(dict(rollout_s=sampled - tick, train_s=updated - sampled,
                                              round_s=perf_counter() - tick))
                print(f"{cp.root.name} round={index} steps={row['policy_step']} "
                      f"tokens={row['budget_generated_tokens']}/{train['budget']}", flush=True)
            dist.broadcast_object_list(done, src=0)
            if cfg.get("scope") in MAIN_TASKS:
                counts["budget_exhausted"] = done[0]
            if ("interim_tokens" in cfg and done[1] >= cfg["interim_tokens"] and "interim" not in counts):
                counts["train_wall_s"] += perf_counter() - started
                state.update(stage="validation_interim")
                subset = main_protocol.subset(val, cfg["data"])
                metrics = _validate(actor, tokenizer, subset, cfg, eos, cp.directory, "interim", cp.device)
                counts.update(interim=metrics, interim_round=index, interim_tokens=done[1])
                started = perf_counter()
            for k, v in _peaks(cp.device).items():
                counts[k] = max(v, counts.get(k, 0))
            progress = dict(counts, train_wall_s=counts["train_wall_s"] + perf_counter() - started)
            if (cfg.get("scope") == "gsm8k_main" and train["seed"] == cfg["seeds"][0]
                    and cfg["sampler"]["name"] == "s0" and index == cfg["sampler"]["difficulty"]["warmup_rounds"]):
                _warmup_report(cfg, cp, progress, done[1])
            if cp.rank == 0:
                progress["sampler"] = sampler.state_dict()
            if cp.boundary(index, actor, opt, progress, exhausted=done[0]) or done[0]:
                break
    dist.barrier()
    counts["train_wall_s"] += perf_counter() - started


def _arm(cfg, root, device, rows, val, stopping, stop_after, state, counter):
    started = perf_counter()
    rank = dist.get_rank()
    resume = (root / "checkpoints" / "last.json").exists()
    cp = PilotCheckpoints(root, cfg, rows, device, resume=resume, stop_after=stop_after, stopping=stopping)
    if not resume:
        cp.directory.mkdir()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    seed = cfg["train"]["seed"]
    seed_everything(seed)
    model, = cfg["models"]
    actor, ref, tokenizer = _load(dict(model, files=dict(model["files"])), cfg, device, root.parent.parent)
    ddp = DDP(actor, device_ids=[device.index] if device.type == "cuda" else None, broadcast_buffers=False).eval()
    opt = torch.optim.AdamW([p for p in actor.parameters() if p.requires_grad],
                            lr=cfg["train"]["learning_rate"], weight_decay=0.)
    tokenizer.padding_side = "left"
    end = actor.generation_config.eos_token_id
    eos = {end} if isinstance(end, int) else set(end)
    if tokenizer.eos_token_id not in eos or tokenizer.pad_token_id is None:
        raise ValueError("Incompatible tokenizer EOS or padding")
    seed_everything((seed + rank) % 2**32)
    main = cfg.get("scope") in MAIN_TASKS
    if resume:
        state.update(stage="restore")
        counts = cp.restore(actor, opt)
        counter.fill_(counts["budget_generated_tokens"])
    else:
        state.update(stage="validation_before")
        counts = dict(steps=0, budget_generated_tokens=0, train_tokens=0,
                      accepted_tokens=0, timings=[], train_wall_s=0.)
        if not main:
            counts["before"] = _validate(actor, tokenizer, val, cfg, eos, cp.directory, "before", device)
        elif seed == cfg["seeds"][0] and cfg["sampler"]["name"] == cfg["methods"][0]:
            before = _validate(actor, tokenizer, val, cfg, eos, cp.directory, "before", device)
            if rank == 0:
                _write(root.parent / "baseline.json", before)
            dist.barrier()
    if not counts.get("budget_exhausted"):
        _rounds(cfg, rows, actor, ref, tokenizer, eos, ddp, opt, cp, counts, counter, state, val)
    else:
        # The final training checkpoint was published before the session paused.
        counts.pop("sampler", None)
    if cp.paused:
        _write(cp.directory / f"pause-{state['round']}.json",
               dict(seconds=perf_counter() - started, train_wall_s=counts["train_wall_s"]))
        return False
    state.update(stage="validation_after")
    counts["after"] = _validate(actor, tokenizer, val, cfg, eos, cp.directory, "after", device)
    counts["final_adapter_sha256"] = _adapter_digest(actor)
    pauses = [json.loads(p.read_bytes()) for p in cp.directory.glob("pause-*.json")]
    counts["active_s"] = perf_counter() - started + sum(p["seconds"] for p in pauses)
    for k, v in _peaks(device).items():
        counts[k] = max(v, counts.get(k, 0))
    _write(cp.directory / "summary.json", counts)
    dist.barrier()
    if rank == 0:
        state.update(stage="audit")
        _write(root / "summary.json", audit(root, cfg))
    dist.barrier()
    return True


def _expired(deadline):
    return deadline is not None and perf_counter() >= deadline


def _worker(cfg, runs_dir, device, *, resume=None, stop_after=None, session_minutes=None):
    size, rank = dist.get_world_size(), dist.get_rank()
    cfg = dict(cfg, world_size=size, backend=dist.get_backend())
    train, gen = cfg["train"], cfg["generation"]
    main = cfg.get("scope") in MAIN_TASKS
    budget_run = main or cfg.get("scope") == "budget_pilot"
    marker = cfg["scope"] if budget_run else "pilot_calibration"
    started = perf_counter()
    deadline = None
    if session_minutes is not None and (not main or type(session_minutes) is not int or session_minutes < 0):
        raise ValueError("Expected nonnegative E4/E5 session minutes")
    if budget_run:
        # This launch's timer must not change the frozen config or checkpoint identity.
        minutes = cfg["session_minutes"] if session_minutes is None else session_minutes
        if minutes:
            deadline = started + 60 * minutes
        # Even immediate EOS costs one token per answer. This loop bound cannot
        # end a pilot earlier than the ledger's full-batch reservation rule.
        train = dict(train, rounds=train["budget"] // (size * gen["group_size"]))
        cfg = dict(cfg, train=train)
    if (train["budget"] < size * gen["group_size"] * gen["max_new_tokens"]
            or (stop_after is not None and not 1 <= stop_after < train["rounds"])):
        raise ValueError("Need room for a full global round and a valid pause boundary")
    rows, val = _data(cfg)
    name = [resume]
    if rank == 0 and resume is None:
        name[0] = create_run(runs_dir, cfg).name
    dist.broadcast_object_list(name, src=0)
    root = runs_dir / name[0]
    if open_run(runs_dir, name[0]) != cfg or (root / "summary.json").exists():
        raise ValueError("Completed run or mismatched configuration, backend or world size")
    metadata = json.loads((root / "run.json").read_bytes())
    if rank == 0:
        print(f"run_dir={root}", flush=True)
        if main:
            source = _source_hash()
            print(f"session_minutes={minutes} auto_pause={'on' if minutes else 'off'}", flush=True)
    choice = cfg["sampler"]["name"]
    methods = ("s0", "s3") if choice == "pair" else (choice,)
    matrix = ([(f"{m}-s{s}", m, s) for s in cfg["seeds"] for m in cfg["methods"]] if main
              else [(m, m, train["seed"]) for m in methods])

    def session(status, current=None):
        segments = sorted(root.glob("session-*.json"))
        elapsed = perf_counter() - started
        total = elapsed + sum(json.loads(p.read_bytes())["seconds"] for p in segments)
        completed = [key for key, _, _ in matrix if (root / key / "summary.json").exists()]
        record = dict(status=status, session_minutes=minutes, source_sha256=source,
                      seconds=elapsed, cumulative_s=total, current=current, completed=completed,
                      gpu_hours=total * size / 3600 if device.type == "cuda" else None)
        costs = {}
        for key in completed:
            arm = json.loads((root / key / "summary.json").read_bytes())
            costs[key] = {k: arm[k] for k in ("budget_generated_tokens", "train_wall_s", "eval_seconds", "active_s")}
        record["arm_costs"] = costs
        if (root / "baseline.json").exists():
            record["baseline_seconds"] = json.loads((root / "baseline.json").read_bytes())["seconds"]
        if current and (root / current / "checkpoints/last.json").exists():
            _, manifest = read_last(root / current)
            record.update(round=manifest["round"], cursor=manifest["cursor"])
        path = root / f"session-{len(segments) + 1:03d}.json"
        _write(path, record)
        print(f"session={path} completed={len(completed)}/{len(matrix)}", flush=True)
        return record

    def pause(key):
        if rank == 0:
            if main:
                session("PAUSED", key)
            print(f"paused_run={root.name} method={key} {marker}=PAUSED", flush=True)
        dist.barrier()

    with stop_requests(True) as requested:
        def stopping():
            return requested() or _expired(deadline)

        for key, method, seed in matrix:
            path = root / key
            if (path / "summary.json").exists():
                continue
            # An arm may finish during the time buffer. Do not load another M1.
            stop = torch.tensor(int(stopping()), device=device)
            dist.all_reduce(stop, op=dist.ReduceOp.MAX)
            if stop.item():
                pause(key)
                return
            if rank == 0 and not path.exists():
                path.mkdir()
                _write(path / "run.json", dict(metadata, method=method, seed=seed))
            dist.barrier()
            state = dict(method=method, rank=rank, stage="load")
            counter = torch.zeros((), dtype=torch.long, device=device)
            settings = dict(cfg, sampler=dict(cfg["sampler"], name=method), train=dict(train, seed=seed))
            try:
                complete = _arm(settings, path, device, rows, val, stopping, stop_after, state, counter)
                if not complete:
                    pause(key)
                    return
            except Exception as error:
                _write(path / f"failure-{rank}-{uuid.uuid4().hex}.json",
                       dict(state, error=type(error).__name__, message=str(error),
                            generated_tokens=int(counter), **_peaks(device)))
                raise
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if rank == 0:
        if main:
            summary = main_protocol.report(root, cfg, matrix, val)
            if cfg["scope"] == "gsm8k_main":
                summary["warmup"] = json.loads((root / "warmup.json").read_bytes())
            summary["session"] = session(summary["status"])
            summary["session_minutes"] = minutes
            summary["session_minutes_history"] = [
                json.loads(p.read_bytes()).get("session_minutes", cfg["session_minutes"])
                for p in sorted(root.glob("session-*.json"))]
        else:
            summary = combine(root, cfg, methods)
        if device.type == "cuda":
            summary.update(gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda,
                           nccl=torch.cuda.nccl.version())
        _write(root / "summary.json", summary)
        print(f"summary={root / 'summary.json'}", flush=True)
        print(f"{marker}={summary['status']}", flush=True)
    dist.barrier()


def run_pilot(config: dict, runs_dir: Path, *, resume=None, stop_after=None,
              session_minutes: int | None = None) -> None:
    size = int(os.environ.get("WORLD_SIZE", "0"))
    local = int(os.environ.get("LOCAL_RANK", "-1"))
    if (size not in (2, 4) or int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != size
            or not 0 <= local < size or torch.cuda.device_count() < size or not dist.is_nccl_available()):
        raise ValueError("Use torchrun on one node with 2 or 4 allocated GPUs and NCCL")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if not torch.cuda.is_bf16_supported():
        raise ValueError(f"BF16 unavailable on {device}")
    if config["algorithm"]["name"] in MAIN_TASKS:
        cfg = main_protocol.resolve(config)
        main_protocol.check_environment(cfg, size)
    else:
        cfg = resolve(config)
    if cfg.get("scope") == "budget_pilot" and size != 4:
        raise ValueError("The 200k pilot requires four allocated GPUs")
    # Longer GSM8K answers can leave early ranks waiting at the validation gather.
    timeout = timedelta(minutes=20 if cfg.get("scope") == "gsm8k_main" else 5)
    dist.init_process_group("nccl", timeout=timeout, device_id=device)
    try:
        _worker(cfg, runs_dir, device, resume=resume, stop_after=stop_after, session_minutes=session_minutes)
    finally:
        dist.destroy_process_group()
