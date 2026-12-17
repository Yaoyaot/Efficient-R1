"""PPO critic sharing the actor's LoRA representation at pre-action positions."""

import torch
from torch import Tensor, nn

from ..rollout.logprobs import action_log_probs, positions, validate_scoring_inputs


class ValueHead(nn.Module):
    """Project hidden[:, t] to the value before sampling input_ids[:, t+1]."""

    def __init__(self, hidden_size: int, *, device: torch.device | None = None):
        super().__init__()
        if type(hidden_size) is not int or hidden_size <= 0:
            raise ValueError("Expected a positive hidden size")
        self.projection = nn.Linear(hidden_size, 1, device=device, dtype=torch.float32)

    def forward(self, hidden: Tensor, actions: Tensor) -> Tensor:
        if (hidden.ndim != 3 or hidden.size(-1) != self.projection.in_features
                or not hidden.is_floating_point() or actions.dtype != torch.bool
                or actions.shape != hidden[:, :-1].shape[:2] or not actions.numel()
                or not (hidden.device == actions.device == self.projection.weight.device)
                or not actions.any(dim=1).all()):
            raise ValueError("Expected hidden [B,L,H] and nonempty boolean actions [B,L-1]")
        if self.projection.weight.dtype != torch.float32:
            raise ValueError("Keep the value head in FP32")
        # Select before projection so ignored padding cannot contaminate weight gradients.
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            valid = self.projection(hidden[:, :-1][actions].float()).squeeze(-1)
        if not torch.isfinite(valid).all():
            raise FloatingPointError("Non-finite value at a valid action")
        return valid.new_zeros(actions.shape).masked_scatter(actions, valid)


class ActorCritic(nn.Module):
    """Wrap the existing actor after LoRA attachment. Both losses can update LoRA."""

    def __init__(self, actor: nn.Module):
        super().__init__()
        self.actor = actor
        self.critic = ValueHead(actor.config.hidden_size, device=next(actor.parameters()).device)

    def forward(self, ids: Tensor, attention: Tensor, actions: Tensor,
                temperature: float) -> tuple[Tensor, Tensor]:
        if self.training:
            raise ValueError("Call eval() for PPO scoring, including gradient updates")
        validate_scoring_inputs(self.actor, ids, attention, actions)
        output = self.actor(input_ids=ids, attention_mask=attention.long(),
                            position_ids=positions(attention), use_cache=False,
                            output_hidden_states=True, return_dict=True)
        logp = action_log_probs(output.logits, ids, actions, temperature)
        values = self.critic(output.hidden_states[-1], actions)
        return logp, values
