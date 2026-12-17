"""Construct independent policy and frozen reference from the task's selected M1."""

import copy
import hashlib
from pathlib import Path

import torch
from torch import nn

from .lora import attach_lora


def load_m1_pair(base: nn.Module, *, verified_base_sha256: str, task: str,
                 start: dict, runs_dir: Path) -> tuple[nn.Module, nn.Module]:
    """Caller verifies the base snapshot before loading. Only read the pinned adapter bytes."""
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load

    if verified_base_sha256 != start["base_sha256"] or task not in start["tasks"]:
        raise ValueError("Unexpected E1 base or task")
    if start["lora"]["dropout"] != 0:
        raise ValueError("RL requires zero dropout")
    spec = start["tasks"][task]
    path = runs_dir / start["run_id"] / spec["checkpoint"] / "adapter_model.safetensors"
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != spec["adapter_sha256"]:
        raise ValueError(f"{task}: E1 adapter SHA256 mismatch")
    weights = load(payload)
    policy = attach_lora(base, start["lora"])
    expected = get_peft_model_state_dict(policy, save_embedding_layers=False)
    if weights.keys() != expected.keys() or any(
        w.shape != expected[k].shape or w.dtype != expected[k].dtype or not torch.isfinite(w).all()
        for k, w in weights.items()
    ):
        raise ValueError("Incompatible or non-finite M1 LoRA weights")
    set_peft_model_state_dict(policy, weights)
    policy.eval()
    # Copy before building the optimizer. Disabling the adapter would restore M0.
    reference = copy.deepcopy(policy).requires_grad_(False).eval()
    return policy, reference
