"""E6: independent M1 rounds for strong scaling, followed by fixed-action gradient probes."""

from dataclasses import fields
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint

from ..algorithms.grpo import group_advantage, grpo_loss
from ..evaluation.evaluator import encode_prompts, score_tokens
from ..rollout.buffer import Rollout
from ..rollout.generate import Samples, generate
from ..rollout.logprobs import score_actions
from ..utils.config import read_yaml_mapping
from ..utils.rng import seed_everything
from .grpo import update
from .online_loop import _load, _log, _peaks, _write, resolve_assets, training_rows


def resolve(config: dict) -> dict:
    plan = read_yaml_mapping(Path(config["protocol"]))
    for pin in plan["pins"].values():
        raw = Path(pin["path"]).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != pin["sha256"]:
            raise ValueError(f"Protocol input changed: {pin['path']}")
    warm, measured = config["warmup_rounds"], config["measured_rounds"]
    if (config["algorithm"]["name"] != "profile" or config["data"]["task"] != "countdown"
            or type(warm) is not int or type(measured) is not int or warm < 1 or measured < 20
            or plan["world_size"] != 4 or plan["train"]["microbatch_size"] != 1
            or plan["train"]["policy_epochs"] != 2 or plan["generation"]["group_size"] != 4):
        raise ValueError("Expected four global groups, a warmup and at least 20 measured E6 rounds")
    train = dict(plan["train"], seed=config["train"]["seed"], rounds=warm + measured)
    gen = {k: plan["generation"][k] for k in ("group_size", "temperature", "max_prompt_tokens", "max_new_tokens")}
    resolved = resolve_assets(dict(config, train=train, generation=gen, global_groups=plan["world_size"]))
    resolved["models"] = [m for m in resolved["models"] if m["label"] == "1.5B"]
    return resolved


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def _warmup_done(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _digest(records):
    return hashlib.sha256(json.dumps(records, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _join(groups, pad_id):
    """Right-pad after EOS. Column j of the action mask still scores input j+1."""
    first = groups[0]
    width = max(g.input_ids.shape[1] for g in groups)
    if dist.is_initialized():
        # Match the number of padded positions processed by the scoring passes.
        largest = first.input_ids.new_tensor(width)
        dist.all_reduce(largest, op=dist.ReduceOp.MAX)
        width = int(largest)

    def cat(name, value=0):
        return torch.cat([nn.functional.pad(getattr(g, name), (0, width - g.input_ids.shape[1]), value=value)
                          for g in groups])

    lengths = torch.cat([g.lengths for g in groups])
    samples = Samples(tuple(k for g in groups for k in g.prompt_ids), first.group_size,
                      first.policy_version, first.temperature, cat("input_ids", pad_id),
                      cat("attention_mask"), cat("action_mask"), lengths,
                      tuple(reason for g in groups for reason in g.finish_reasons), cat("sampling_logp"),
                      sum(g.entropy_mean * int(g.lengths.sum()) for g in groups) / int(lengths.sum()))
    if not torch.equal(samples.action_mask.sum(1), lengths):
        raise RuntimeError("Invalid padded action lengths")
    return samples


@torch.no_grad()
def _snapshot(actor, ref, batch):
    def score(model):
        return torch.cat([score_actions(model, batch.input_ids[i:i+1], batch.attention_mask[i:i+1],
                                        batch.action_mask[i:i+1], batch.temperature)
                          for i in range(len(batch.input_ids))])
    rollout = Rollout(batch, score(actor), score(ref))
    if not torch.equal(rollout.old_logp, rollout.ref_logp):
        raise RuntimeError("Each E6 round must start at M1")
    return rollout


def _save_batch(path, rollout, adv):
    batch = {f.name: getattr(rollout.batch, f.name) for f in fields(Samples)}
    torch.save(dict(batch=batch, old=rollout.old_logp, ref=rollout.ref_logp, advantages=adv), path)


def _read_batch(path, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    return Rollout(Samples(**saved["batch"]), saved["old"], saved["ref"]), saved["advantages"]


@torch.no_grad()
def _reset(params, initial, optimizer):
    # Exclude restoration from timed steps. Keep the allocated AdamW buffers warm.
    optimizer.zero_grad(set_to_none=True)
    for p, value in zip(params, initial, strict=True):
        p.copy_(value)
        if p in optimizer.state:
            for buffer in optimizer.state[p].values():
                buffer.zero_()


def _scale(cfg, path, rank, size, device, actor, ref, tokenizer, rows, progress):
    train, gen = cfg["train"], cfg["generation"]
    q = cfg["global_groups"]
    if size not in (1, 2, 4) or len(rows) != train["rounds"] * q:
        raise ValueError("Unexpected profile topology or workload")
    policy = actor
    if size > 1:
        policy = DDP(actor, device_ids=[device.index] if device.type == "cuda" else None,
                     broadcast_buffers=False).eval()
    params = [p for p in actor.parameters() if p.requires_grad]
    initial = [p.detach().cpu().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=train["learning_rate"], weight_decay=train["weight_decay"])
    end = actor.generation_config.eos_token_id
    eos = {end} if isinstance(end, int) else set(end)
    pad = tokenizer.pad_token_id
    if tokenizer.eos_token_id not in eos or pad is None:
        raise ValueError("Invalid EOS or padding")
    prompts = encode_prompts(rows, tokenizer, cfg)
    counter = torch.zeros((), dtype=torch.long, device=device)
    total = 0
    with (path / f"rank-{rank}.jsonl").open("x", encoding="utf-8") as stream:
        for i in range(train["rounds"]):
            progress.update(round=i + 1, stage="reset")
            _reset(params, initial, opt)
            slots = range(i*q + rank, (i+1)*q, size)
            if i == cfg["warmup_rounds"]:
                _warmup_done(device)
            if size > 1:
                dist.barrier()
            start = _sync(device)
            progress["stage"] = "generate"
            groups = []
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                for j in slots:
                    # One G-wide draw at a time on every topology. RNG belongs to the global slot.
                    torch.manual_seed(train["seed"] + j)
                    groups.append(generate(actor, {rows[j]["id"]: prompts[j]}, **gen, policy_version=0,
                                           eos_ids=eos, pad_id=pad, generated_counter=counter))
                generated_at = _sync(device)
                progress["generated_tokens"] = int(counter)
                progress["stage"] = "score"
                batch = _join(groups, pad)
                rollout = _snapshot(actor, ref, batch)
            scored = [score_tokens(rows[j], tokens, tokenizer, eos, gen["max_new_tokens"])
                      for j, group in zip(slots, groups, strict=True) for tokens in group.completion_ids()]
            lengths = [s["generated_tokens"] for s in scored]
            total += sum(lengths)
            if (total != int(counter) or batch.lengths.tolist() != lengths
                    or tuple(s["finish_reason"] for s in scored) != batch.finish_reasons):
                raise RuntimeError("Generation, masks and verifier disagree")
            rewards = torch.tensor([s["reward"] for s in scored], device=device).view(len(groups), -1)
            adv = group_advantage(rewards).flatten()
            scored_at = _sync(device)
            progress["stage"] = "update"
            updates = [update(policy, opt, rollout, adv, rollout_version=0, train=train, loss=cfg["loss"])
                       for _ in range(train["policy_epochs"])]
            end_at = _sync(device)
            if any(u["valid_tokens"] != sum(lengths) or u["denominator"] != q * gen["group_size"]
                   for u in updates):
                raise RuntimeError("GRPO update accounting mismatch")
            tape = None
            if size == 1:
                target = path / f"batch-{i}.pt"
                _save_batch(target, rollout, adv)
                tape = hashlib.sha256(target.read_bytes()).hexdigest()
            identities = {rows[j]["id"]: _digest((prompts[j], g.completion_ids()))
                          for j, g in zip(slots, groups, strict=True)}
            _log(stream, dict(round=i+1, groups=identities, generated=sum(lengths), tape=tape,
                              padded_width=batch.input_ids.shape[1],
                              generate_s=generated_at-start, score_s=scored_at-generated_at,
                              update_s=end_at-scored_at, wall_s=end_at-start, updates=updates))
            del groups, rollout, batch, adv
    return dict(trainable_parameters=sum(p.numel() for p in params), generated_including_warmup=total)


class _CheckpointLayer(nn.Module):
    """Recompute decoder blocks under eval mode. No dropout or KV cache in backward."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.attention_type = layer.attention_type

    def forward(self, *args, **kwargs):
        return checkpoint(self.layer, *args, use_reentrant=False, **kwargs)


def _probe_model(actor, lora, recompute):
    if not lora:
        # Merge the SFT delta before unfreezing. No full AdamW state in this probe.
        actor = actor.float().merge_and_unload().requires_grad_(True)
    base = actor.get_base_model() if lora else actor
    layers = base.model.layers
    first = layers[0]
    if recompute:
        for i, block in enumerate(layers):
            layers[i] = _CheckpointLayer(block)
    return actor.eval(), first


def _backward(actor, rollout, adv, loss):
    # Same sequence objective as one policy epoch. No optimizer, generation or DDP.
    batch = rollout.batch
    actor.zero_grad(set_to_none=True)
    count = len(adv)
    for i in range(count):
        rows = slice(i, i+1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=batch.input_ids.is_cuda):
            new = rollout.score_new(actor, rollout_version=0, rows=rows)
        result = grpo_loss(new, rollout.old_logp[rows], rollout.ref_logp[rows],
                           adv[rows], batch.action_mask[rows], **loss)
        (result.numerator / count).backward()


def _probe(cfg, path, device, actor, lora, recompute, progress):
    actor, first = _probe_model(actor, lora, recompute)
    params = [p for p in actor.parameters() if p.requires_grad]
    visits = []
    handle = first.register_forward_pre_hook(lambda *_: visits.append(1))
    if device.type == "cuda":
        torch.cuda.empty_cache()
    try:
        with (path / "rank-0.jsonl").open("x", encoding="utf-8") as stream:
            for i in range(cfg["train"]["rounds"]):
                progress.update(stage="load_batch", round=i+1)
                source = path.parent / "scale-1" / f"batch-{i}.pt"
                rollout, adv = _read_batch(source, device)
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
                visits.clear()
                if i == cfg["warmup_rounds"]:
                    _warmup_done(device)
                progress["stage"] = "backward"
                start = _sync(device)
                _backward(actor, rollout, adv, cfg["loss"])
                seconds = _sync(device) - start
                if len(visits) != len(adv) * (2 if recompute else 1):
                    raise RuntimeError("Unexpected decoder recomputation count")
                if any(p.grad is None for p in params):
                    raise RuntimeError("Missing trainable gradient")
                norm = torch.stack([p.grad.detach().norm() for p in params]).norm()
                if not torch.isfinite(norm):
                    raise FloatingPointError("Non-finite profile gradient")
                _log(stream, dict(round=i+1, sha256=digest, train_tokens=int(rollout.batch.lengths.sum()),
                                  seconds=seconds, grad_norm=float(norm), first_layer_calls=len(visits)))
                del rollout, adv
    finally:
        handle.remove()
    return dict(trainable_parameters=sum(p.numel() for p in params), lora=lora, recompute=recompute)


def worker(cfg: dict, root: Path, case: str, device: torch.device) -> None:
    """Run in a fresh process. Even an OOM leaves the completed cases intact."""
    path = root / case
    rank = dist.get_rank() if dist.is_initialized() else 0
    size = dist.get_world_size() if dist.is_initialized() else 1
    state = dict(rank=rank, world_size=size, case=case, stage="load", device=str(device))
    try:
        if device.type == "cuda":
            free, capacity = torch.cuda.mem_get_info(device)
            state.update(gpu=torch.cuda.get_device_name(device), free_before_load=free, capacity=capacity)
        seed_everything(cfg["train"]["seed"])
        model, = cfg["models"]
        actor, ref, tok = _load(dict(model, files=dict(model["files"])), cfg, device, root.parent)
        if case.startswith("scale-"):
            if case != f"scale-{size}":
                raise ValueError("Launch size differs from requested topology")
            rows = training_rows(cfg, cfg["global_groups"])
            result = _scale(cfg, path, rank, size, device, actor, ref, tok, rows, state)
        else:
            del ref
            gc.collect()
            if size != 1:
                raise ValueError("Gradient probes require one worker")
            result = _probe(cfg, path, device, actor, case.startswith("lora-"), case.endswith("-gc"), state)
        state.update(stage="complete", **result, **_peaks(device))
        _write(path / f"rank-{rank}.json", state)
    except Exception as exc:
        state.update(error=type(exc).__name__, message=str(exc), **_peaks(device))
        _write(path / f"failure-{rank}.json", state)
        raise
