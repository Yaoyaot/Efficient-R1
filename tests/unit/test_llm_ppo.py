"""Offline LLM PPO contracts, including a tiny Qwen2 with real PEFT matrices."""

import copy
from datetime import timedelta
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from efficient_r1.algorithms.ppo import ppo_loss
from efficient_r1.models.lora import attach_lora
from efficient_r1.models.value_head import ActorCritic, ValueHead
from efficient_r1.trainers.ppo import build_targets, collect_ppo
from efficient_r1.utils.config import read_yaml_mapping


ROOT = Path(__file__).resolve().parents[2]
SETTINGS = read_yaml_mapping(ROOT / "configs/ppo_gae.yaml")


def test_value_uses_only_pre_action_hidden_even_under_autocast():
    head = ValueHead(1)
    with torch.no_grad():
        head.projection.weight.fill_(1)
        head.projection.bias.zero_()
    hidden = torch.tensor([[[float("nan")], [2.], [3.], [7.], [8.]]],
                          dtype=torch.bfloat16, requires_grad=True)
    mask = torch.tensor([[False, True, True, False]])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        values = head(hidden, mask)
    torch.testing.assert_close(values, torch.tensor([[0., 2., 3., 0.]]))
    values.sum().backward()
    assert hidden.grad.flatten().tolist() == [0, 1, 1, 0, 0]
    assert head.projection.weight.grad.item() == 5.


def test_last_valid_reward_eos_length_limit_and_one_token():
    # First row ends before padding, second reaches the task limit, third gets reward zero.
    mask = torch.tensor([[0, 1, 1, 0], [0, 0, 1, 1], [0, 1, 0, 0]], dtype=torch.bool)
    old = torch.tensor([[0., .2, .6, float("nan")], [0., 0., .2, .6], [0., .3, 0., 0.]],
                       requires_grad=True)
    final = torch.tensor([1., 1., 0.], requires_grad=True)
    raw = build_targets(final, old, mask, **dict(SETTINGS, normalize=False))
    assert raw.done.tolist() == [[0, 0, 1, 0], [0, 0, 0, 1], [0, 1, 0, 0]]
    assert raw.rewards.tolist() == [[0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]]
    torch.testing.assert_close(raw.advantages[mask], torch.tensor([.78, .4, .78, .4, -.3]))
    torch.testing.assert_close(raw.returns[mask], torch.tensor([.98, 1., .98, 1., 0.]))
    normalized = build_targets(final, old, mask, **SETTINGS)
    assert torch.equal(normalized.returns, raw.returns)
    assert normalized.advantages[mask].mean().item() == pytest.approx(0., abs=1e-6)
    assert normalized.advantages[mask].std(correction=0).item() == pytest.approx(1.)
    for x in (raw.rewards, raw.advantages, raw.returns, normalized.advantages):
        assert not x.requires_grad and x.dtype == torch.float32
        assert not x[~mask].any()


def test_constant_advantage_and_zero_terminal_bootstrap():
    mask = torch.tensor([[False, True], [True, False]])
    result = build_targets(torch.ones(2), torch.full((2, 2), .75), mask, **SETTINGS)
    assert not result.advantages.any()
    assert torch.equal(result.returns, mask.float())


@pytest.mark.parametrize("mask", [[[False, False, False]], [[True, False, True]]])
def test_reject_missing_or_discontinuous_actions(mask):
    with pytest.raises(ValueError, match="contiguous"):
        build_targets(torch.ones(1), torch.zeros(1, 3), torch.tensor(mask), **SETTINGS)


def test_reject_misalignment_broadcast_and_nonfinite_actions():
    mask = torch.tensor([[True, False]])
    with pytest.raises(ValueError, match="hidden"):
        ValueHead(2)(torch.ones(1, 2, 2), mask)
    with pytest.raises(FloatingPointError, match="Non-finite"):
        ValueHead(2)(torch.full((1, 3, 2), float("nan")), mask)
    with pytest.raises(ValueError, match="rewards"):
        build_targets(torch.ones(1, 1), torch.zeros(1, 2), mask, **SETTINGS)
    with pytest.raises(ValueError, match="Non-finite"):
        build_targets(torch.tensor([float("inf")]), torch.zeros(1, 2), mask, **SETTINGS)


@pytest.fixture
def pair(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            base = Qwen2ForCausalLM(Qwen2Config(
                vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                num_attention_heads=4, num_key_value_heads=2, attention_dropout=0.,
                pad_token_id=0, eos_token_id=0, bos_token_id=1, use_cache=False))
            actor = attach_lora(base, read_yaml_mapping(ROOT / "configs/rl_start.yaml")["lora"])
            yield ActorCritic(actor).eval(), copy.deepcopy(actor).requires_grad_(False).eval()
    finally:
        torch.set_num_threads(previous)


def test_same_prefix_same_value_no_lookahead(pair):
    model, _ = pair
    ids = torch.tensor([[0, 3, 4, 5, 0], [3, 4, 9, 0, 0]])
    visible = torch.tensor([[0, 1, 1, 1, 1], [1, 1, 1, 1, 0]], dtype=torch.bool)
    actions = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 0]], dtype=torch.bool)
    _, values = model(ids, visible, actions, .8)
    torch.testing.assert_close(values[0, 2], values[1, 1], atol=1e-6, rtol=1e-5)
    assert not values[~actions].any()
    with pytest.raises(ValueError, match="eval"):
        model.train()(ids, visible, actions, .8)


def test_rollout_snapshots_and_critic_gradient_into_lora(pair):
    model, ref = pair
    rollout = collect_ppo(model, ref, {"p": [1, 2], "q": [3]}, score_batch_size=2,
                          group_size=2, policy_version=7, temperature=.8, max_prompt_tokens=8,
                          max_new_tokens=4, eos_ids={0}, pad_id=0)
    mask = rollout.batch.action_mask
    old = (rollout.old_logp, rollout.ref_logp, rollout.old_values)
    frozen = [x.clone() for x in old]
    assert all(x.shape == mask.shape and not x.requires_grad for x in old)
    torch.testing.assert_close(rollout.old_logp, rollout.ref_logp)
    with pytest.raises(ValueError, match="Stale"):
        rollout.score_new(model, rollout_version=8)
    targets = build_targets(torch.tensor([1., 0., 0., 1.]), rollout.old_values, mask, **SETTINGS)
    logp, values = rollout.score_new(model, rollout_version=7)
    torch.testing.assert_close(values, rollout.old_values, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(logp, rollout.old_logp, atol=1e-6, rtol=1e-5)
    assert logp.requires_grad and values.requires_grad
    loss = ppo_loss(logp, rollout.old_logp, targets.advantages, values, targets.returns, mask)
    # Isolate the critic path: no policy loss in this backward.
    (loss.value_sum / loss.count).backward()
    assert model.critic.projection.weight.grad.norm() > 0
    assert any(p.grad is not None and p.grad.norm() > 0
               for name, p in model.actor.named_parameters() if "lora_B" in name)
    assert all(p.grad is None for p in model.actor.parameters() if not p.requires_grad)
    assert all(p.grad is None for p in ref.parameters())
    torch.optim.SGD(model.parameters(), lr=.01).step()
    new_logp, new_values = rollout.score_new(model, rollout_version=7, rows=slice(0, 2))
    assert not torch.equal(new_values, frozen[2][:2])
    assert not torch.equal(new_logp, frozen[0][:2])
    assert all(torch.equal(x, y) for x, y in zip(old, frozen))


def _normalize_worker(rank, uri):
    dist.init_process_group("gloo", init_method=uri, world_size=2, rank=rank,
                            timeout=timedelta(seconds=60))
    try:
        mask = torch.tensor([[True, bool(rank), bool(rank)]])
        result = build_targets(torch.tensor([float(rank)]), torch.zeros(1, 3), mask,
                               gamma=1., gae_lambda=1., normalize=True)
        # Global raw advantages [0,1,1,1], mean 3/4, variance 3/16.
        expected = 1 / 3**.5 if rank else -(3**.5)
        torch.testing.assert_close(result.advantages, mask.float() * expected)
        torch.testing.assert_close(result.returns, mask.float() * rank)

        # A constant non-binary fraction must stay centered even with unequal counts.
        mask = torch.ones(1, 6 if rank else 1, dtype=torch.bool)
        constant = build_targets(torch.tensor([.1]), torch.zeros(mask.shape), mask,
                                 gamma=1., gae_lambda=1., normalize=True)
        assert constant.advantages.dtype == torch.float32
        assert not constant.advantages.any()
    finally:
        dist.destroy_process_group()


def test_global_normalization_with_unequal_lengths(tmp_path):
    path = tmp_path / "rendezvous"
    uri = "file:///" + path.as_posix() if os.name == "nt" else path.as_uri()
    mp.spawn(_normalize_worker, args=(uri,), nprocs=2, join=True)
