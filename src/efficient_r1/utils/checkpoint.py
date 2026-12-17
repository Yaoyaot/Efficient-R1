"""Atomic S0 checkpoints at complete PPO or synchronized GRPO round boundaries."""

from contextlib import contextmanager
from importlib.metadata import version
import json
from pathlib import Path
import re
import signal
import tempfile
from time import perf_counter

import torch
import torch.distributed as dist

from .config import MAIN_TASKS
from .sft_checkpoint import _capture_rng, _digest, _restore_rng


@contextmanager
def stop_requests(enabled: bool):
    """A handler only raises a flag. All workers vote at the next completed round."""
    requested = False

    def request(*_):
        nonlocal requested
        requested = True

    handlers = {}
    try:
        if enabled:
            for sig in (signal.SIGINT, signal.SIGTERM):
                handlers[sig] = signal.signal(sig, request)
        yield lambda: requested
    finally:
        for sig, old in handlers.items():
            signal.signal(sig, old)


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _trainable(policy):
    return {k: p for k, p in policy.named_parameters() if p.requires_grad}


def _log_hashes(directory):
    return {key: _digest(directory / key) for key in ("samples.jsonl", "steps.jsonl")}


def _validate_optimizer(saved, optimizer, steps):
    groups = saved["param_groups"]
    if groups != optimizer.state_dict()["param_groups"] or len(groups) != 1:
        raise ValueError("AdamW parameter order or settings mismatch")
    ids = groups[0]["params"]
    if steps == 0 and not saved["state"]:
        return  # S1 can skip every round before the first checkpoint.
    if set(saved["state"]) != set(ids):
        raise ValueError("Incomplete AdamW state")
    for key, param in zip(ids, optimizer.param_groups[0]["params"], strict=True):
        state = saved["state"][key]
        if state["step"].item() != steps:
            raise ValueError("AdamW step mismatch")
        for name in ("exp_avg", "exp_avg_sq"):
            x = state[name]
            if x.shape != param.shape or x.dtype != param.dtype or not torch.isfinite(x).all():
                raise ValueError(f"Invalid AdamW {name}")


def read_last(root: Path) -> tuple[Path, dict]:
    """Verify the published pointer, manifest and payload before deserializing."""
    base = root / "checkpoints"
    ref = json.loads((base / "last.json").read_bytes())
    if not re.fullmatch(r"round-[0-9]{8}", ref["name"]):
        raise ValueError("Invalid checkpoint name")
    path = base / ref["name"]
    if _digest(path / "manifest.json") != ref["manifest_sha256"]:
        raise ValueError("Checkpoint manifest SHA256 mismatch")
    manifest = json.loads((path / "manifest.json").read_bytes())
    if path.name != f"round-{manifest['round']:08d}" or manifest["format"] != 1:
        raise ValueError("Invalid checkpoint round or format")
    for name in ("adapter.safetensors", "training.pt"):
        if _digest(path / name) != manifest["sha256"][name]:
            raise ValueError(f"Checkpoint SHA256 mismatch: {name}")
    return path, manifest


class RoundCheckpoints:
    """Rank zero publishes shared state. Each rank contributes its own counters and RNG."""

    def __init__(self, root, config, draw, device, *, resume, stop_after, stopping):
        self.root, self.config, self.device = root, config, device
        self.distributed = config["algorithm"]["name"] in ("grpo_ddp", "pilot", *MAIN_TASKS)
        self.rank, self.size = (dist.get_rank(), dist.get_world_size()) if self.distributed else (0, 1)
        self.directory = root / (f"rank-{self.rank}" if self.distributed else "ppo")
        self.resume, self.stop_after, self.stopping = resume, stop_after, stopping
        self.started = perf_counter()
        self.previous_seconds = 0.
        self.restored_round = 0
        self.paused = False
        self.identity = dict(run=json.loads((root / "run.json").read_bytes()),
                             world_size=self.size, backend=dist.get_backend() if self.distributed else "single",
                             torch=str(torch.__version__), cuda=torch.version.cuda,
                             peft=version("peft"), transformers=version("transformers"),
                             base_sha256=config["start"]["base_sha256"],
                             reference_sha256=config["start"]["tasks"][config["data"]["task"]]["adapter_sha256"],
                             device_type=device.type, train_sha256=config["train_sha256"],
                             sampler=config["sampler"]["name"], seed=config["train"]["seed"],
                             prompt_ids=[r["id"] for r in draw])

    def _cursor(self, index, records):
        train = self.config["train"]
        steps = index * train["policy_epochs"]
        if not 1 <= index <= train["rounds"] or len(records) != self.size:
            raise ValueError("Invalid round or worker count")
        for rank, record in enumerate(records):
            progress = record["progress"]
            if (record["rank"] != rank or progress["steps"] != steps
                    or progress["completions"] != index * self.config["generation"]["group_size"]
                    or progress["accepted_tokens"] != progress["budget_generated_tokens"]
                    or progress["train_tokens"] != progress["accepted_tokens"] * train["policy_epochs"]):
                raise ValueError("Inconsistent rank, step or token budget")
        return dict(policy_version=steps, global_step=steps, next_prompt=index * self.size,
                    **{k: sum(r["progress"][k] for r in records)
                       for k in ("budget_generated_tokens", "accepted_tokens", "train_tokens")})

    def _publish(self, index, policy, optimizer, records):
        from safetensors.torch import save_file

        base = self.root / "checkpoints"
        base.mkdir(exist_ok=True)
        name = f"round-{index:08d}"
        if (base / name).exists():
            raise FileExistsError(f"Refusing to overwrite {name}")
        cursor = self._cursor(index, records)
        params = _trainable(policy)
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            stage = Path(tmp) / name
            stage.mkdir()
            save_file({k: p.detach().cpu().contiguous() for k, p in params.items()},
                      stage / "adapter.safetensors")
            torch.save(dict(optimizer=optimizer.state_dict(), cursor=cursor,
                            rng=[record.pop("rng") for record in records]), stage / "training.pt")
            hashes = {k: _digest(stage / k) for k in ("adapter.safetensors", "training.pt")}
            manifest = dict(format=1, round=index, identity=self.identity, cursor=cursor,
                            parameters=list(params), ranks=records, sha256=hashes,
                            elapsed=self.previous_seconds + perf_counter() - self.started)
            _write_json(stage / "manifest.json", manifest)
            ref = dict(name=name, manifest_sha256=_digest(stage / "manifest.json"))
            _write_json(Path(tmp) / "last.json", ref)
            stage.rename(base / name)
            (Path(tmp) / "last.json").replace(base / "last.json")

    def boundary(self, index, policy, optimizer, progress, *, exhausted=False) -> bool:
        stop = torch.tensor(int(self.stopping() or index == self.stop_after), device=self.device)
        if self.distributed:
            dist.all_reduce(stop, op=dist.ReduceOp.MAX)
        final = exhausted or index == self.config["train"]["rounds"]
        # E4/E5 can defer the full 500-question validation to the next allocation.
        self.paused = bool(stop.item()) and (not final or self.config.get("scope") in MAIN_TASKS)
        if not (self.paused or final or index % self.config["checkpoint_every"] == 0):
            return False
        rng = _capture_rng(self.device)
        try:
            local = dict(rank=self.rank, progress=progress, logs=_log_hashes(self.directory), rng=rng)
            records = [local]
            if self.distributed:
                records = [None] * self.size
                dist.all_gather_object(records, local)
            if self.rank == 0:
                self._publish(index, policy, optimizer, records)
            if self.distributed:
                dist.barrier()
        finally:
            _restore_rng(rng, self.device)
        return self.paused

    @torch.no_grad()
    def restore(self, policy, optimizer) -> dict:
        from safetensors.torch import load_file

        path, manifest = read_last(self.root)
        index = manifest["round"]
        if manifest["identity"] != self.identity or index >= self.config["train"]["rounds"]:
            raise ValueError("Incompatible or already completed online run")
        if self.stop_after is not None and self.stop_after <= index:
            raise ValueError("Stop round must follow the restored round")
        cursor = self._cursor(index, manifest["ranks"])
        local = manifest["ranks"][self.rank]
        if _log_hashes(self.directory) != local["logs"]:
            raise ValueError("Log prefix changed or contains uncommitted work; preserving original files")
        saved = torch.load(path / "training.pt", weights_only=True, map_location="cpu")
        if cursor != manifest["cursor"] or cursor != saved["cursor"] or len(saved["rng"]) != self.size:
            raise ValueError("Invalid checkpoint cursor, budget or rank RNG count")
        _validate_optimizer(saved["optimizer"], optimizer, cursor["global_step"])
        params = _trainable(policy)
        weights = load_file(path / "adapter.safetensors", device="cpu")
        if (list(params) != manifest["parameters"] or params.keys() != weights.keys()
                or any(x.shape != params[k].shape or x.dtype != params[k].dtype
                       or not torch.isfinite(x).all() for k, x in weights.items())):
            raise ValueError("Invalid trainable parameters in checkpoint")
        for k, param in params.items():
            param.copy_(weights[k])
        optimizer.load_state_dict(saved["optimizer"])
        self.previous_seconds = manifest["elapsed"]
        self.restored_round = index
        if self.distributed:
            dist.barrier()
        if self.rank == 0:
            _write_json(self.root / f"resumed-{index:08d}.json", dict(round=index, **cursor))
        _restore_rng(saved["rng"][self.rank], self.device)
        return local["progress"]
