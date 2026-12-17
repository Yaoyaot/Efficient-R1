"""Hand-computed GRPO objectives, gradients and rollout boundaries on CPU."""

import math
from pathlib import Path

import pytest
import torch

from efficient_r1.algorithms.grpo import group_advantage, grpo_loss
from efficient_r1.rollout.logprobs import action_log_probs
from efficient_r1.utils.config import read_yaml_mapping


def test_population_std_per_prompt_and_permutations():
    rewards = torch.tensor([[1., 0., 1., 0.], [0., 0., 0., 1.]], requires_grad=True)
    result = group_advantage(rewards)
    expected = torch.stack((
        torch.tensor([.5, -.5, .5, -.5]) / (.5 + 1e-6),
        torch.tensor([-.25, -.25, -.25, .75]) / (math.sqrt(3) / 4 + 1e-6),
    ))
    torch.testing.assert_close(result, expected, atol=2e-7, rtol=0)
    assert not result.requires_grad
    order = [3, 1, 0, 2]
    torch.testing.assert_close(group_advantage(rewards.flip(0)[:, order]), result.flip(0)[:, order])


def test_constant_groups_are_exactly_zero():
    rewards = torch.tensor([[0.] * 4, [1.] * 4, [0.1] * 4], dtype=torch.bfloat16)
    out = group_advantage(rewards)
    assert out.dtype == torch.float32 and not out.any()


@pytest.mark.parametrize("rewards", [torch.zeros(2), torch.zeros(0, 4), torch.ones(2, 1)])
def test_reject_incomplete_groups(rewards):
    with pytest.raises(ValueError, match="rewards"):
        group_advantage(rewards)


@pytest.mark.parametrize("ratio,adv,objective,gradient,clipped", [
    (1.3, 1., 1.2, 0., 1.),
    (1.3, -1., -1.3, 1.3, 0.),
    (0.7, 1., 0.7, -0.7, 0.),
    (0.7, -1., -0.8, 0., 1.),
    (1., 1., 1., -1., 0.),
    (1., -1., -1., 1., 0.),
    (1.3, 0., 0., 0., 0.),
])
def test_clip_depends_on_sign_and_only_new_has_grad(ratio, adv, objective, gradient, clipped):
    old = torch.tensor([[math.log(.5)]], requires_grad=True)
    new = torch.tensor([[math.log(.5 * ratio)]], requires_grad=True)
    ref = old.detach().clone().requires_grad_()
    weights = torch.tensor([adv], requires_grad=True)
    out = grpo_loss(new, old, ref, weights, torch.tensor([[True]]), beta=0)
    assert out.mean().item() == pytest.approx(-objective)
    assert out.diagnostics["clip_fraction"] == clipped
    assert out.diagnostics["outside_fraction"] == float(ratio != 1)
    assert out.diagnostics["kl_old_new"] == pytest.approx(-math.log(ratio))
    assert out.diagnostics["kl_ref_k3"] == pytest.approx(1 / ratio - 1 + math.log(ratio))
    out.mean().backward()
    assert new.grad.item() == pytest.approx(gradient)
    assert old.grad is None and ref.grad is None and weights.grad is None


def test_asymmetric_bounds():
    old = torch.full((2, 1), -1.)
    new = old + torch.tensor([[1.3], [.7]]).log()
    out = grpo_loss(new, old, new, torch.tensor([1., -1.]), old.bool(), eps_low=.1, eps_high=.4)
    assert out.mean().item() == pytest.approx((-1.3 + .9) / 2)
    assert out.diagnostics["clip_fraction"] == .5


@pytest.mark.parametrize("beta", [0., .01])
def test_zero_advantage_group_can_still_update_from_kl(beta):
    adv = group_advantage(torch.ones(1, 2)).flatten()
    new = torch.full((2, 1), math.log(.25), requires_grad=True)
    ref = torch.full_like(new, math.log(.5), requires_grad=True)
    old = new.detach().clone().requires_grad_()
    out = grpo_loss(new, old, ref, adv, new.bool(), beta=beta)
    assert out.diagnostics["kl_old_new"] == 0
    assert out.diagnostics["kl_ref_k3"] == pytest.approx(1 - math.log(2))
    assert out.mean().item() == pytest.approx(beta * (1 - math.log(2)))
    out.mean().backward()
    # d k3 / d new_logp = 1 - exp(ref - new) = -1 per valid action.
    torch.testing.assert_close(new.grad, torch.full_like(new, -beta / 2))
    assert old.grad is None and ref.grad is None


@pytest.mark.parametrize("delta", [-8., -1e-4, 0., 1e-4, 8.])
def test_k3_nonnegative_and_stable_near_zero(delta):
    new = torch.full((1, 1), -10.)
    ref = new + delta
    x = (ref - new).item()
    out = grpo_loss(new, new, ref, torch.zeros(1), new.bool(), beta=1)
    assert out.mean().item() >= -1e-10
    assert out.mean().item() == pytest.approx(math.expm1(x) - x, rel=1e-5, abs=1e-10)


@pytest.mark.parametrize("reduction,denominator,loss,short_grad,long_grad", [
    ("sequence", 2, 0., -.5, 1/6),
    ("token", 4, .5, -.25, .25),
])
def test_variable_lengths_padding_and_accumulation(reduction, denominator, loss, short_grad, long_grad):
    mask = torch.tensor([[False, True, False, False], [False, True, True, True]])
    new = torch.full(mask.shape, -1.).masked_fill(~mask, torch.nan).requires_grad_()
    old = new.detach().clone()
    adv = torch.tensor([1., -1.])
    out = grpo_loss(new, old, old, adv, mask, reduction=reduction)
    assert out.denominator == denominator and out.valid_tokens == 4
    assert out.mean().item() == pytest.approx(loss, abs=1e-7)
    out.mean().backward()
    expected = torch.tensor([[0., short_grad, 0., 0.], [0., long_grad, long_grad, long_grad]])
    torch.testing.assert_close(new.grad, expected)
    new.grad = None
    for i in range(2):
        rows = slice(i, i + 1)
        part = grpo_loss(new[rows], old[rows], old[rows], adv[rows], mask[rows], reduction=reduction)
        (part.numerator / denominator).backward()
    torch.testing.assert_close(new.grad, expected)


def test_rollout_to_loss_uses_only_answer_predictions():
    cfg = read_yaml_mapping(Path(__file__).resolve().parents[2] / "configs/grpo_loss.yaml")
    ids = torch.tensor([[1, 2, 3, 0], [1, 2, 4, 0]])
    mask = torch.tensor([[False, True, True], [False, True, True]])
    logits = torch.zeros(2, 4, 5, requires_grad=True)
    new = action_log_probs(logits, ids, mask, .8)
    adv = group_advantage(torch.tensor([[1., 0.]])).flatten()
    out = grpo_loss(new, new.detach(), new.detach(), adv, mask, **cfg)
    assert out.diagnostics["ratio_mean"] == 1 and out.diagnostics["kl_ref_k3"] == 0
    assert out.mean().item() == 0
    out.mean().backward()
    assert logits.grad[0, 1, 3] < 0 < logits.grad[1, 1, 4]
    assert logits.grad[0, 2, 0] < 0 < logits.grad[1, 2, 0]
    assert not logits.grad[:, [0, 3]].any()


def test_fp32_under_autocast():
    x = torch.full((2, 3), -.5, dtype=torch.bfloat16, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        adv = group_advantage(torch.tensor([[1, 0]])).flatten()
        out = grpo_loss(x, x.detach(), x.detach(), adv, x.bool())
    assert out.numerator.dtype == adv.dtype == torch.float32
    out.mean().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


@pytest.mark.parametrize("settings", [
    {"beta": -1}, {"beta": math.nan}, {"eps_low": 1}, {"eps_high": math.inf},
    {"eps_low": -.1}, {"eps_high": -.1}, {"reduction": "batch"},
])
def test_bad_settings(settings):
    x = torch.full((2, 2), -1.)
    with pytest.raises(ValueError):
        grpo_loss(x, x, x, x[:, 0], x.bool(), **settings)


def test_shapes_cannot_silently_broadcast():
    x = torch.full((2, 3), -1.)
    adv = torch.ones(2)
    for old, weights, mask in [(x[:1], adv, x.bool()), (x, adv[:, None], x.bool()),
                               (x, adv, x.long()), (x, adv, ~x.bool())]:
        with pytest.raises(ValueError):
            grpo_loss(x, old, x, weights, mask)


def test_nonfinite_rewards_actions_and_exponent_overflow_fail_loudly():
    with pytest.raises(FloatingPointError):
        group_advantage(torch.tensor([[0., torch.nan]]))
    x = torch.tensor([[-1.]])
    for new, old, ref in [(x * torch.nan, x, x), (x, x * 1000, x),
                          (x * 1000, x * 1000, x), (x, x, x * torch.inf)]:
        with pytest.raises(FloatingPointError):
            grpo_loss(new, old, ref, torch.ones(1), x.bool(), beta=0)
