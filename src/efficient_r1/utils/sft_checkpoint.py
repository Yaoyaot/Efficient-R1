"""Immutable single-device LoRA checkpoints at completed SFT updates."""

import hashlib
import json
import os
from pathlib import Path
import random
import re
import tempfile

import numpy as np
import torch

from ..trainers.sft_loop import SFTLoop
from .logging import _source_hash


def _digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _identity(loop: SFTLoop, base_sha256: str) -> dict:
    """Bind optimizer parameter order, exact encoded data and frozen base to the run."""
    import peft
    import transformers

    if not re.fullmatch("[0-9a-f]{64}", base_sha256):
        raise ValueError("Expected the verified SHA256 of the frozen base")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Single-device SFT checkpoints only")
    data = hashlib.sha256()
    for row in loop.examples:
        data.update(json.dumps([row.question_id, row.prompt_length, row.input_ids]).encode() + b"\n")
    adapter = loop.model.peft_config["default"]
    return {
        "version": 1, "source_sha256": _source_hash(), "base_sha256": base_sha256,
        "examples_sha256": data.hexdigest(), "pad_token_id": loop.pad_token_id,
        "examples": len(loop.examples), "settings": loop.settings, "total_steps": loop.total_steps,
        "device_type": loop.device.type, "torch": str(torch.__version__),
        "peft": peft.__version__, "transformers": transformers.__version__,
        "lora": {"rank": adapter.r, "alpha": adapter.lora_alpha, "dropout": adapter.lora_dropout,
                 "targets": sorted(adapter.target_modules)},
        "trainable": [name for name, p in loop.model.named_parameters() if p.requires_grad],
    }


def _capture_rng(device: torch.device) -> dict:
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    return {"python": random.getstate(), "numpy": (kind, keys.tolist(), pos, has_gauss, cached),
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def _restore_rng(state: dict, device: torch.device) -> None:
    random.setstate(state["python"])
    kind, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def _cursor(loop: SFTLoop, step: int) -> dict:
    if type(step) is not int or not 1 <= step <= loop.total_steps:
        raise ValueError("Invalid checkpoint update number")
    epoch, offset = divmod(step, loop.steps_per_epoch)
    # The same seed + epoch permutation as SFTLoop.run, including short final windows.
    lengths = [len(x.input_ids) - x.prompt_length for x in loop.examples]
    count = offset * loop.window_size
    tokens = sum(lengths) * epoch
    random.Random(loop.settings["seed"] + epoch).shuffle(lengths)
    return {"step": step, "epoch_index": epoch, "next_example": count,
            "examples_seen": epoch * len(lengths) + count,
            "supervised_tokens": tokens + sum(lengths[:count])}


def _read_refs(root: Path) -> dict:
    path = root / "refs.json"
    return json.loads(path.read_bytes()) if path.exists() else {}


def save_checkpoint(loop: SFTLoop, root: Path, *, base_sha256: str, best: bool = False) -> Path:
    """Publish a new checkpoint and update last/best together. The caller selects best."""
    if not loop.at_update_boundary or not loop.completed_steps:
        raise ValueError("Save only after a completed optimizer update")
    cursor = _cursor(loop, loop.completed_steps)
    if cursor["supervised_tokens"] != loop.supervised_tokens:
        raise ValueError("Inconsistent SFT token count")
    identity = _identity(loop, base_sha256)
    root.mkdir(parents=True, exist_ok=True)
    refs = _read_refs(root)
    name = f"step-{loop.completed_steps:08d}"
    destination = root / name
    if destination.exists() or refs.get("last", "") >= name:
        raise FileExistsError(f"Refusing to overwrite or rewind {destination}")
    rng = _capture_rng(loop.device)
    try:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp) / name
            stage.mkdir()
            loop.model.save_pretrained(stage, safe_serialization=True, save_embedding_layers=False)
            torch.save({"optimizer": loop.optimizer.state_dict(), "scheduler": loop.scheduler.state_dict(),
                        "cursor": cursor, "rng": rng}, stage / "training.pt")
            files = ("adapter_model.safetensors", "adapter_config.json", "training.pt")
            manifest = {"identity": identity, "cursor": cursor,
                        "sha256": {f: _digest(stage / f) for f in files}}
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            stage.rename(destination)
            refs["last"] = name
            if best:
                refs["best"] = name
            index = Path(tmp) / "refs.json"
            index.write_text(json.dumps(refs), encoding="utf-8")
            index.replace(root / "refs.json")
    finally:
        # Saving must not advance the training RNG streams, even if serialization fails.
        _restore_rng(rng, loop.device)
    return destination


def restore_checkpoint(loop: SFTLoop, root: Path, *, base_sha256: str, ref: str = "last") -> Path:
    """Restore into a freshly constructed loop on the verified original base."""
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    if loop.completed_steps or not loop.at_update_boundary or loop.optimizer.state:
        raise ValueError("Restore requires a fresh SFT loop")
    refs = _read_refs(root)
    if ref not in ("last", "best") or not re.fullmatch(r"step-\d{8}", refs.get(ref, "")):
        raise ValueError(f"Missing or invalid checkpoint reference: {ref}")
    path = root / refs[ref]
    manifest = json.loads((path / "manifest.json").read_bytes())
    if manifest["identity"] != _identity(loop, base_sha256):
        raise ValueError("SFT checkpoint identity mismatch: base, data, settings, source or environment")
    for name in ("adapter_model.safetensors", "adapter_config.json", "training.pt"):
        if _digest(path / name) != manifest["sha256"][name]:
            raise ValueError(f"Checkpoint SHA256 mismatch: {name}")
    state = torch.load(path / "training.pt", map_location="cpu", weights_only=True)
    cursor = _cursor(loop, int(path.name[5:]))
    if cursor != state["cursor"] or cursor != manifest["cursor"]:
        raise ValueError("Invalid SFT cursor or token count")
    scheduler = state["scheduler"]
    groups = state["optimizer"]["param_groups"]
    if (scheduler["last_epoch"] != cursor["step"]
            or scheduler["_last_lr"] != [group["lr"] for group in groups]):
        raise ValueError("Optimizer and scheduler are out of sync")
    weights = load_file(path / "adapter_model.safetensors", device="cpu")
    expected = get_peft_model_state_dict(loop.model, save_embedding_layers=False)
    if weights.keys() != expected.keys() or any(
        v.shape != expected[k].shape or v.dtype != expected[k].dtype or not torch.isfinite(v).all()
        for k, v in weights.items()
    ):
        raise ValueError("Incompatible or non-finite adapter weights")
    set_peft_model_state_dict(loop.model, weights)
    loop.optimizer.load_state_dict(state["optimizer"])
    loop.scheduler.load_state_dict(scheduler)
    loop.completed_steps = cursor["step"]
    loop.supervised_tokens = cursor["supervised_tokens"]
    # Restore last, since creating models and loading adapters can consume random numbers.
    _restore_rng(state["rng"], loop.device)
    return path
