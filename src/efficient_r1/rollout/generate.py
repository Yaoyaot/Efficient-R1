"""Rank-local groups sampled from the full temperature-scaled Qwen distribution."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

from .logprobs import log_distribution, positions


@dataclass(frozen=True)
class Samples:
    prompt_ids: tuple[str, ...]  # One ID per group. Its G rows are consecutive.
    group_size: int
    policy_version: int
    temperature: float
    input_ids: Tensor
    attention_mask: Tensor
    action_mask: Tensor
    lengths: Tensor
    finish_reasons: tuple[str, ...]
    sampling_logp: Tensor
    entropy_mean: float

    def completion_ids(self) -> list[list[int]]:
        """Return actual generated IDs including the first EOS, without decoding."""
        tokens = self.input_ids[:, 1:][self.action_mask]
        return [row.tolist() for row in tokens.cpu().split(self.lengths.tolist())]


@torch.no_grad()
def generate(model: nn.Module, prompts: dict[str, list[int]], *, group_size: int,
             policy_version: int, temperature: float, max_prompt_tokens: int,
             max_new_tokens: int, eos_ids: set[int], pad_id: int,
             generated_counter: Tensor | None = None) -> Samples:
    """Left-pad prompts. Track whether each row was active *before* sampling each token."""
    if model.training or not prompts or not eos_ids or any(not p for p in prompts.values()):
        raise ValueError("Expected eval mode, nonempty prompts and EOS IDs")
    if (any(type(v) is not int or v < 1 for v in (group_size, max_prompt_tokens, max_new_tokens))
            or type(policy_version) is not int or policy_version < 0):
        raise ValueError("Invalid group size, length limit or policy version")
    width = max(map(len, prompts.values()))
    if width > max_prompt_tokens or width + max_new_tokens > model.config.max_position_embeddings:
        raise ValueError("Prompt or context too long, refusing truncation")
    vocab = model.config.vocab_size
    if any(type(i) is not int or not 0 <= i < vocab for i in (*eos_ids, pad_id)):
        raise ValueError("Invalid EOS or pad ID")
    if any(type(i) is not int or not 0 <= i < vocab for p in prompts.values() for i in p):
        raise ValueError("Invalid prompt token ID")
    device = next(model.parameters()).device
    eos = torch.tensor(sorted(eos_ids), device=device)
    tensors = [torch.tensor(p, dtype=torch.long, device=device) for p in prompts.values()]
    ids = pad_sequence(tensors, batch_first=True, padding_value=pad_id, padding_side="left")
    lengths = torch.tensor(list(map(len, prompts.values())), device=device)
    visible = torch.arange(width, device=device)[None, :] >= width - lengths[:, None]
    ids = ids.repeat_interleave(group_size, dim=0)
    visible = visible.repeat_interleave(group_size, dim=0)
    active = torch.ones(len(ids), dtype=torch.bool, device=device)
    cache = None
    current = ids
    logps = []
    entropy = torch.zeros((), device=device)
    for _ in range(max_new_tokens):
        output = model(input_ids=current, attention_mask=visible.long(),
                       position_ids=positions(visible)[:, -current.size(1):],
                       past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = output.past_key_values
        if cache is None:
            raise RuntimeError("Rollout requires a KV cache")
        # No top-k, nucleus filtering, repetition penalties or forced end tokens.
        dist = log_distribution(output.logits[:, -1], temperature)
        probabilities = dist.exp()
        token = torch.multinomial(probabilities, 1).squeeze(1)
        if generated_counter is not None:
            generated_counter.add_(active.sum())  # Count even if rescoring or training later fails.
        entropy -= (probabilities * dist).sum(1).masked_fill(~active, 0).sum()
        logps.append(dist.gather(1, token[:, None]).squeeze(1).masked_fill(~active, 0.0))
        current = torch.where(active, token, pad_id)[:, None]
        ids = torch.cat((ids, current), dim=1)
        visible = torch.cat((visible, active[:, None]), dim=1)
        active = active & ~torch.isin(token, eos)
        if not active.any():
            break

    actions = visible[:, 1:].clone()
    actions[:, :width - 1] = False
    sampled = torch.zeros(actions.shape, dtype=torch.float32, device=device)
    sampled[:, width - 1:] = torch.stack(logps, dim=1)
    reasons = tuple("length" if live else "eos" for live in active.tolist())
    return Samples(tuple(prompts), group_size, policy_version, temperature, ids, visible,
                   actions, actions.sum(1), reasons, sampled, (entropy / actions.sum()).item())
