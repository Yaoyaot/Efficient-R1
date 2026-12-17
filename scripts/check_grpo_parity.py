"""Offline E3 fixed-batch comparisons. TRL is an optional, separate CPU baseline."""

import argparse
import copy
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import tempfile

import numpy as np
import torch

from efficient_r1.algorithms.grpo import group_advantage, grpo_loss
from efficient_r1.rollout.logprobs import action_log_probs
from efficient_r1.utils.config import read_yaml_mapping
from efficient_r1.utils.logging import _source_hash


ATOL, RTOL = 1e-6, 1e-5
SEED, STEPS, LR = 42, 3, 0.1


def fixed_batch() -> tuple[np.ndarray, torch.Tensor, torch.Tensor]:
    """Three prompt groups. ID zero is both EOS and padding, distinguished by length."""
    rewards = np.array([[1, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 0]], dtype=np.float64)
    sequences = [[3, 0], [4, 5, 0], [0], [5, 3, 4, 0],
                 [4, 0], [3, 5, 4, 0], [5, 0], [0],
                 [0], [5, 0], [3, 4, 0], [4, 3, 5, 0]]
    ids = torch.zeros((len(sequences), 6), dtype=torch.long)
    ids[:, 0] = 1
    ids[:, 1] = torch.arange(len(sequences)) // 4 + 2
    mask = torch.zeros_like(ids[:, 1:], dtype=torch.bool)
    for index, seq in enumerate(sequences):
        ids[index, 2:2 + len(seq)] = torch.tensor(seq)
        mask[index, 1:1 + len(seq)] = True
    return rewards, ids, mask


def reference_advantage(rewards: np.ndarray) -> np.ndarray:
    """Population normalization computed independently in float64."""
    centered = rewards - rewards.mean(axis=1, keepdims=True)
    return centered / (np.sqrt((centered ** 2).mean(axis=1, keepdims=True)) + 1e-6)


def normalization_gap() -> dict:
    """Reproduce the pinned TRL reward scaling formula, outside the loss comparison."""
    rewards, _, _ = fixed_batch()
    x = torch.tensor(rewards, dtype=torch.float32)
    sample = (x - x.mean(1, keepdim=True)) / (x.std(1, correction=1, keepdim=True) + 1e-4)
    population = group_advantage(x)
    return {"project": population.tolist(), "trl_019_formula": sample.tolist(),
            "max_abs": float((population - sample).abs().max())}


def scalar_loss(new: np.ndarray, old: np.ndarray, ref: np.ndarray, advantages: np.ndarray,
                mask: np.ndarray, settings: dict) -> float:
    """One action at a time, without torch, autograd or the vectorized loss."""
    total = 0.0
    for row, adv in enumerate(advantages):
        row_sum = 0.0
        for col in np.flatnonzero(mask[row]):
            ratio = math.exp(new[row, col] - old[row, col])
            # The pessimistic branch bounds opposite directions for opposite signs.
            if adv > 0:
                ratio = min(ratio, 1 + settings["eps_high"])
            elif adv < 0:
                ratio = max(ratio, 1 - settings["eps_low"])
            delta = ref[row, col] - new[row, col]
            row_sum += -adv * ratio + settings["beta"] * (math.exp(delta) - 1 - delta)
        total += row_sum / mask[row].sum() if settings["reduction"] == "sequence" else row_sum
    return float(total / (len(mask) if settings["reduction"] == "sequence" else mask.sum()))


def _difference(actual, expected) -> float:
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise AssertionError("Shape mismatch or non-finite comparison")
    np.testing.assert_allclose(a, b, atol=ATOL, rtol=RTOL)
    return float(np.max(np.abs(a - b)))


def numpy_case(settings: dict) -> dict:
    rewards, _, mask = fixed_batch()
    valid = mask.numpy()
    old = np.full(valid.shape, -2., dtype=np.float64)
    ratios = np.array([.55, 1.45, .95, 1.05])
    new = old + np.log(np.resize(ratios, valid.shape))
    ref = old + np.linspace(-.15, .15, old.size).reshape(old.shape)
    baseline = reference_advantage(rewards).ravel()

    def objective(values):
        return scalar_loss(values, old, ref, baseline, valid, settings)

    # Points are strictly away from the clip boundaries. Probe even ignored positions.
    h = 1e-5
    gradient = np.empty_like(new)
    for index in np.ndindex(new.shape):
        change = np.zeros_like(new)
        change[index] = h
        gradient[index] = (objective(new + change) - objective(new - change)) / (2 * h)

    adv = group_advantage(torch.tensor(rewards, dtype=torch.float32)).flatten()
    current = torch.tensor(new, dtype=torch.float32, requires_grad=True)
    out = grpo_loss(current, torch.tensor(old, dtype=torch.float32),
                    torch.tensor(ref, dtype=torch.float32), adv, mask, **settings)
    loss = out.mean()
    loss.backward()
    return {"settings": settings, "h": h, "loss": loss.item(), "valid_tokens": out.valid_tokens,
            "advantage_max_abs": _difference(adv.numpy(), baseline),
            "loss_abs": _difference(loss.item(), objective(new)),
            "gradient_max_abs": _difference(current.grad.numpy(), gradient),
            "clip_fraction": out.diagnostics["clip_fraction"]}


def _trainer(directory: Path, settings: dict):
    """Build the pinned baseline entirely from a tiny local Qwen2 and a synthetic vocabulary."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    from trl import GRPOConfig, GRPOTrainer

    torch.manual_seed(SEED)
    base = directory / "tiny"
    config = Qwen2Config(vocab_size=8, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, use_cache=False,
                         pad_token_id=0, eos_token_id=0, bos_token_id=1, attention_dropout=0.)
    Qwen2ForCausalLM(config).save_pretrained(base)
    model = Qwen2ForCausalLM.from_pretrained(base, local_files_only=True)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({str(i): i for i in range(8)}, unk_token="7")),
        pad_token="0", eos_token="0", bos_token="1", unk_token="7")
    args = GRPOConfig(
        output_dir=str(directory / "trainer"), use_cpu=True, report_to="none",
        bf16=False, fp16=False, gradient_checkpointing=False, seed=SEED,
        per_device_train_batch_size=12, num_generations=4, num_iterations=STEPS,
        max_prompt_length=2, max_completion_length=4, temperature=1., top_p=1., top_k=0,
        beta=settings["beta"], epsilon=settings["eps_low"], epsilon_high=settings["eps_high"],
        scale_rewards=False, loss_type="grpo" if settings["reduction"] == "sequence" else "bnpo")

    def fixed_rewards(**kwargs):
        raise RuntimeError("E3 supplies fixed advantages, never generate or rescore rewards")

    return GRPOTrainer(model=model, args=args, processing_class=tokenizer, reward_funcs=fixed_rewards)


def trl_case(directory: Path, settings: dict) -> dict:
    """Compare actual TRL compute_loss, all parameter gradients and three SGD updates."""
    if version("trl") != "0.19.0":
        raise RuntimeError("Use the isolated TRL 0.19.0 baseline")
    trainer = _trainer(directory, settings)
    baseline = trainer.model.eval()
    policy = copy.deepcopy(baseline)
    rewards, ids, mask = fixed_batch()
    attention = torch.cat((torch.ones_like(ids[:, :2]), mask[:, 1:].long()), dim=1)
    adv = group_advantage(torch.tensor(rewards, dtype=torch.float32)).flatten()
    with torch.no_grad():
        # Identical frozen inputs for both paths, never recomputed after an update.
        logits = baseline(input_ids=ids, attention_mask=attention).logits
        old = logits[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
        ref = old.clone()
    inputs = {"prompt_ids": ids[:, :2], "prompt_mask": attention[:, :2],
              "completion_ids": ids[:, 2:], "completion_mask": mask[:, 1:].long(),
              "advantages": adv.clone(),
              "old_per_token_logps": old[:, 1:], "ref_per_token_logps": ref[:, 1:]}
    optimizers = [torch.optim.SGD(m.parameters(), lr=LR) for m in (policy, baseline)]
    params = dict(policy.named_parameters())
    targets = dict(baseline.named_parameters())
    if params.keys() != targets.keys():
        raise AssertionError("Parameter names differ")
    steps = []
    for i in range(STEPS):
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        logits = policy(input_ids=ids, attention_mask=attention).logits
        current = action_log_probs(logits, ids, mask, temperature=1.)
        out = grpo_loss(current, old, ref, adv, mask, **settings)
        loss = out.mean()
        other = trainer.compute_loss(baseline, inputs)
        loss.backward()
        other.backward()
        loss_error = _difference(loss.item(), other.item())
        grad_error = max(_difference(p.grad.numpy(), targets[name].grad.numpy())
                         for name, p in params.items())
        for optimizer in optimizers:
            optimizer.step()
        weight_error = max(_difference(p.detach().numpy(), targets[name].detach().numpy())
                           for name, p in params.items())
        steps.append({"update": i + 1, "loss": loss.item(), "trl_loss": other.item(),
                      "loss_abs": loss_error,
                      "gradient_max_abs": grad_error, "parameter_max_abs": weight_error,
                      "clip_fraction": out.diagnostics["clip_fraction"],
                      "kl_ref_k3": out.diagnostics["kl_ref_k3"]})
    if not any(s["clip_fraction"] > 0 for s in steps) or not any(s["kl_ref_k3"] > 0 for s in steps):
        raise AssertionError("Expected both clipping and a nonzero KL after updating the policy")
    return {"loss_type": trainer.loss_type, "settings": settings, "steps": steps,
            "parameters": sum(p.numel() for p in params.values())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trl", action="store_true", help="Also run the pinned third-party baseline")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      WANDB_MODE="disabled")
    torch.set_num_threads(1)
    parent = Path("artifacts/grpo-parity")
    parent.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(dir=parent, prefix="check-")).resolve()
    print(f"run_dir={run}", flush=True)
    default = read_yaml_mapping(Path("configs/grpo_loss.yaml"))
    settings = [default, dict(default, reduction="token")]
    packages = ["numpy", "torch"]
    if args.trl:
        packages += ["transformers", "trl", "accelerate", "datasets", "tokenizers"]
    report = {"scope": "synthetic_cpu", "python": platform.python_version(),
              "versions": {p: version(p) for p in packages}, "source_sha256": _source_hash(),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "atol": ATOL, "rtol": RTOL, "numpy": [], "trl": [], "status": "RUNNING",
              "normalization_gap": normalization_gap()}
    path = run / "report.json"
    try:
        for cfg in settings + [dict(default, eps_low=.1, eps_high=.3, beta=0.)]:
            report["numpy"].append(numpy_case(cfg))
        if args.trl:
            report["protocol"] = dict(temperature=1., seed=SEED, num_iterations=STEPS, lr=LR,
                                      optimizer="SGD", scale_rewards=False,
                                      advantages="external population std + 1e-6", group_size=4)
            for cfg in settings:
                with tempfile.TemporaryDirectory(dir=run) as scratch:
                    report["trl"].append(trl_case(Path(scratch), cfg))
        report["status"] = "PASS"
    except Exception as exc:
        report.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"report={path}")
    print("grpo_parity=PASS" if args.trl else "numpy_parity=PASS")


if __name__ == "__main__":
    main()
