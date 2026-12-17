"""LLM PPO snapshots and terminal-reward credit assignment for a whole rollout."""

from collections import defaultdict
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor, nn

from ..algorithms.gae import compute_gae
from ..algorithms.ppo import ppo_loss
from ..models.value_head import ActorCritic
from ..rollout.generate import Samples, generate
from ..rollout.logprobs import score_actions


@dataclass(frozen=True)
class PPOTargets:
    rewards: Tensor
    done: Tensor
    advantages: Tensor
    returns: Tensor


def _global_normalize(raw: Tensor, mask: Tensor) -> Tensor:
    """Two passes avoid subtracting nearly equal second moments. Weight by action count."""
    # FP32 summation can turn a constant batch into a spurious policy signal.
    valid = raw[mask].double()
    stats = torch.stack((valid.sum(), mask.sum().double()))
    dist.all_reduce(stats)
    mean = stats[0] / stats[1]
    squared = (valid - mean).square().sum()
    dist.all_reduce(squared)
    std = (squared / stats[1]).sqrt()
    if not torch.isfinite(mean) or not torch.isfinite(std):
        raise FloatingPointError("Non-finite global advantage statistics")
    normalized = (valid - mean) / std.clamp_min(1e-8)
    return torch.zeros_like(raw).masked_scatter(mask, normalized.to(raw.dtype))


@torch.no_grad()
def build_targets(final_rewards: Tensor, old_values: Tensor, mask: Tensor, *,
                  gamma: float, gae_lambda: float, normalize: bool) -> PPOTargets:
    """Call once per complete batch, before splitting it for policy/value updates."""
    if (mask.ndim != 2 or mask.dtype != torch.bool or not mask.numel()
            or old_values.shape != mask.shape or final_rewards.shape != mask.shape[:1]
            or not old_values.is_floating_point() or not final_rewards.is_floating_point()
            or not (old_values.device == final_rewards.device == mask.device)):
        raise ValueError("Expected floating rewards [B], values [B,T] and boolean mask [B,T]")
    if type(normalize) is not bool:
        raise ValueError("normalize must be boolean")
    # Both EOS and a sampled token at the task length limit end the episode.
    done = mask.clone()
    done[:, :-1] &= ~mask[:, 1:]
    if not (done.sum(1) == 1).all():
        raise ValueError("Expected one contiguous, nonempty answer per row")
    rewards = torch.zeros_like(mask, dtype=torch.float32).masked_scatter(done, final_rewards.float())
    distributed = normalize and dist.is_initialized() and dist.get_world_size() > 1
    advantages, returns = compute_gae(rewards, old_values.float(), done, mask, gamma, gae_lambda,
                                      normalize=normalize and not distributed)
    if distributed:
        advantages = _global_normalize(advantages, mask)
    return PPOTargets(rewards, done, advantages, returns)


@dataclass(frozen=True)
class PPORollout:
    batch: Samples
    old_logp: Tensor
    ref_logp: Tensor
    old_values: Tensor

    def score_new(self, model: nn.Module, *, rollout_version: int,
                  rows: slice = slice(None)) -> tuple[Tensor, Tensor]:
        if rollout_version != self.batch.policy_version:
            raise ValueError("Stale rollout version")
        b = self.batch
        return model(b.input_ids[rows], b.attention_mask[rows], b.action_mask[rows], b.temperature)


@torch.no_grad()
def collect_ppo(model: ActorCritic, reference: nn.Module, prompts: dict[str, list[int]], *,
                score_batch_size: int, **sampling) -> PPORollout:
    """Generate locally, snapshot policy and value together, and retain the fixed M1 scores."""
    if (model.training or reference.training or reference is model.actor
            or any(p.requires_grad for p in reference.parameters())):
        raise ValueError("Expected an eval actor-critic and separate frozen eval reference")
    if type(score_batch_size) is not int or score_batch_size < 1:
        raise ValueError("Invalid scoring microbatch")
    batch = generate(model.actor, prompts, **sampling)
    old, ref, values = [], [], []
    for start in range(0, len(batch.input_ids), score_batch_size):
        rows = slice(start, start + score_batch_size)
        args = (batch.input_ids[rows], batch.attention_mask[rows],
                batch.action_mask[rows], batch.temperature)
        logp, value = model(*args)
        old.append(logp)
        values.append(value)
        ref.append(score_actions(reference, *args))
    return PPORollout(batch, torch.cat(old), torch.cat(ref), torch.cat(values))


def explained_variance(values: Tensor, targets: Tensor) -> float | None:
    """Population EV on the concatenated valid actions, before the optimizer step."""
    variance = targets.double().var(correction=0)
    if variance == 0:
        return None
    residual = targets.double() - values.double()
    return (1 - residual.var(correction=0) / variance).item()


def update_ppo(model: ActorCritic, optimizer: torch.optim.Optimizer, rollout: PPORollout,
               targets: PPOTargets, *, rollout_version: int, train: dict, loss: dict,
               probe_policy: bool = False) -> dict:
    """Single-device E2. One AdamW step, one denominator across all microbatches."""
    mask = rollout.batch.action_mask
    tokens = int(mask.sum())
    micro = train["microbatch_size"]
    actor = [p for p in model.actor.parameters() if p.requires_grad]
    critic = list(model.critic.parameters())
    params = actor + critic
    if (not actor or any(p.dtype != torch.float32 for p in params) or micro < 1
            or loss["reduction"] != "token" or loss["value_coef"] <= 0 or loss["beta"] < 0):
        raise ValueError("Expected FP32 LoRA and critic, token mean and valid loss coefficients")
    optimizer.zero_grad(set_to_none=True)
    stats = defaultdict(float)
    stats["ratio_min"] = float("inf")
    predictions = []
    # Only the first update needs an isolated LoRA gradient to rule out critic-only changes.
    policy_grads = [torch.zeros_like(p) for p in actor] if probe_policy else []
    for start in range(0, len(mask), micro):
        rows = slice(start, start + micro)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mask.is_cuda):
            new, values = rollout.score_new(model, rollout_version=rollout_version, rows=rows)
        part = ppo_loss(new, rollout.old_logp[rows], targets.advantages[rows], values,
                        targets.returns[rows], mask[rows], clip_eps=loss["clip_eps"],
                        ref_logp=rollout.ref_logp[rows])
        predictions.append(values.detach()[mask[rows]])
        if probe_policy:
            grads = torch.autograd.grad(part.policy_sum / tokens, actor, retain_graph=True)
            for accum, grad in zip(policy_grads, grads, strict=True):
                accum.add_(grad)
        objective = (part.policy_sum + loss["value_coef"] * part.value_sum
                     + loss["beta"] * part.ref_kl_sum) / tokens
        if not torch.isfinite(objective):
            raise FloatingPointError("Non-finite PPO objective")
        objective.backward()
        stats["loss"] += objective.item()
        stats["policy_loss"] += part.policy_sum.item() / tokens
        stats["value_loss"] += part.value_sum.item() / tokens
        for key, value in part.diagnostics.items():
            if key == "ratio_min":
                stats[key] = min(stats[key], value)
            elif key == "ratio_max":
                stats[key] = max(stats[key], value)
            else:
                stats[key] += value * part.count / tokens
    if any(p.grad is None for p in params):
        raise RuntimeError("Missing PPO LoRA or value head gradient")
    vector = nn.utils.parameters_to_vector
    if probe_policy:
        stats["policy_only_grad_norm"] = vector(policy_grads).norm().item()
    stats["critic_grad_norm"] = vector([p.grad for p in critic]).norm().item()
    stats["actor_grad_norm"] = vector([p.grad for p in actor]).norm().item()
    norm = nn.utils.clip_grad_norm_(params, train["max_grad_norm"], error_if_nonfinite=True)
    with torch.no_grad():
        before_actor, before_critic = vector(actor), vector(critic)
        optimizer.step()
        delta = (vector(actor) - before_actor).norm()
        head_delta = (vector(critic) - before_critic).norm()
        if not torch.isfinite(delta + head_delta):
            raise FloatingPointError("Non-finite PPO parameter update")
    return dict(stats, denominator=tokens, valid_tokens=tokens, global_valid_tokens=tokens,
                grad_norm=norm.item(), adapter_delta_l2=delta.item(), critic_delta_l2=head_delta.item(),
                explained_variance=explained_variance(torch.cat(predictions), targets.returns[mask]))
