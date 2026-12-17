import itertools

import pytest
import torch

from efficient_r1.algorithms.gae import compute_gae
from efficient_r1.algorithms.reinforce import terminal_returns


@pytest.mark.parametrize("normalize", [False, True])
def test_spec_example_and_frozen_targets(normalize):
    rewards = torch.tensor([[0., 1.]], dtype=torch.float64, requires_grad=True)
    values = torch.tensor([[.2, .4]], dtype=torch.float64, requires_grad=True)
    done = torch.tensor([[False, True]])
    mask = torch.ones_like(done)
    advantages, targets = compute_gae(rewards, values, done, mask, normalize=normalize)
    expected = [[1., -1.]] if normalize else [[.77, .6]]
    torch.testing.assert_close(advantages, values.new_tensor(expected))
    torch.testing.assert_close(targets, values.new_tensor([[.97, 1.]]))
    assert not advantages.requires_grad and not targets.requires_grad
    torch.testing.assert_close(values, values.new_tensor([[.2, .4]]))
    torch.testing.assert_close(rewards, rewards.new_tensor([[0., 1.]]))


def test_done_blocks_next_value_and_advantage_in_a_packed_row():
    rewards = torch.tensor([[0., 1., 8.]])
    values = torch.tensor([[.2, .4, 5.]])
    done = torch.tensor([[False, True, False]])
    advantages, targets = compute_gae(rewards, values, done, torch.ones_like(done))
    torch.testing.assert_close(advantages, torch.tensor([[.77, .6, 3.]]))
    torch.testing.assert_close(targets, torch.tensor([[.97, 1., 8.]]))


def test_mask_gaps_and_length_limit_end_recursion_without_done():
    rewards = torch.tensor([[0., 1., float("nan"), 4.], [9., 2., 3., 9.]])
    values = torch.tensor([[.2, .4, float("inf"), 1.], [8., 1., 2., 8.]])
    mask = torch.tensor([[True, True, False, True], [False, True, True, False]])
    advantages, targets = compute_gae(rewards, values, torch.zeros_like(mask), mask)
    torch.testing.assert_close(advantages, torch.tensor([[.77, .6, 0., 3.], [0., 3.95, 1., 0.]]))
    torch.testing.assert_close(targets, torch.tensor([[.97, 1., 0., 4.], [0., 4.95, 3., 0.]]))


def test_lambda_zero_is_one_step_td_with_discount():
    rewards = torch.tensor([[0., 0., 1.]])
    values = torch.tensor([[.2, .4, .6]])
    done = torch.tensor([[False, False, True]])
    advantages, targets = compute_gae(rewards, values, done, torch.ones_like(done),
                                      gamma=.5, gae_lambda=0.)
    torch.testing.assert_close(advantages, torch.tensor([[0., -.1, .4]]))
    torch.testing.assert_close(targets, torch.tensor([[.2, .3, 1.]]))


@pytest.mark.parametrize("gamma", [0., .8, 1.])
def test_lambda_one_matches_discounted_terminal_returns(gamma):
    mask = torch.tensor([[True, True, True], [True, True, False]])
    done = torch.tensor([[False, False, True], [False, True, False]])
    rewards = torch.tensor([[0., 0., 1.], [0., -2., 0.]])
    values = torch.tensor([[.4, -.3, .8], [.5, -.5, 10.]])
    expected = terminal_returns(torch.tensor([1., -2.]), mask, gamma)
    advantages, targets = compute_gae(rewards, values, done, mask, gamma=gamma, gae_lambda=1.)
    torch.testing.assert_close(targets, expected)
    torch.testing.assert_close(advantages, (expected - values).masked_fill(~mask, 0))


def test_normalization_pools_only_valid_tokens_across_unequal_lengths():
    rewards = torch.tensor([[1., 2.], [3., 1000.]])
    mask = torch.tensor([[True, True], [True, False]])
    advantages, targets = compute_gae(rewards, torch.zeros_like(rewards), mask, mask, normalize=True)
    scale = (3 / 2) ** .5
    torch.testing.assert_close(advantages, torch.tensor([[-scale, 0.], [scale, 0.]]))
    torch.testing.assert_close(targets, torch.tensor([[1., 2.], [3., 0.]]))


def test_forward_mixture_of_n_step_returns_matches_reverse_gae():
    generator = torch.Generator().manual_seed(42)
    rewards = torch.randn(32, 16, dtype=torch.float64, generator=generator)
    values = torch.randn(32, 16, dtype=torch.float64, generator=generator)
    done = torch.rand(32, 16, generator=generator) < .2
    mask = torch.rand(32, 16, generator=generator) < .8

    # Independently enumerate increasingly long returns from each valid action.
    for gamma, lam in itertools.product((0., .8, 1.), (0., .3, .95, 1.)):
        expected = torch.zeros_like(values)
        for b, start in mask.nonzero().tolist():
            total = 0.
            for t in range(start, rewards.size(1)):
                n = t + 1 - start
                total += gamma ** (n - 1) * rewards[b, t].item()
                weight = lam ** (n - 1)
                if t + 1 == rewards.size(1) or done[b, t] or not mask[b, t + 1]:
                    expected[b, start] += weight * total
                    break
                bootstrapped = total + gamma ** n * values[b, t + 1]
                expected[b, start] += (1 - lam) * weight * bootstrapped

        advantages, targets = compute_gae(rewards, values, done, mask, gamma, lam)
        torch.testing.assert_close(targets, expected, atol=1e-12, rtol=0)
        torch.testing.assert_close(advantages, (expected - values).masked_fill(~mask, 0),
                                   atol=1e-12, rtol=0)


@pytest.mark.parametrize("batch_size", [1, 3])
def test_constant_or_singleton_advantage_stays_finite_in_mixed_precision(batch_size):
    rewards = torch.ones(batch_size, 1, dtype=torch.bfloat16)
    mask = torch.ones_like(rewards, dtype=torch.bool)
    advantages, targets = compute_gae(rewards, rewards * .5, mask, mask, normalize=True)
    torch.testing.assert_close(advantages, torch.zeros_like(rewards, dtype=torch.float32))
    torch.testing.assert_close(targets, rewards.float())


def test_invalid_shapes_types_and_empty_trajectories_are_rejected():
    x = torch.ones(2, 2)
    mask = x.bool()
    with pytest.raises(ValueError, match="nonempty"):
        compute_gae(x[:0], x[:0], mask[:0], mask[:0])
    with pytest.raises(ValueError, match="shape"):
        compute_gae(x, x[:, :1], mask, mask)
    with pytest.raises(ValueError, match="floating"):
        compute_gae(x.long(), x, mask, mask)
    with pytest.raises(ValueError, match="boolean"):
        compute_gae(x, x, mask, x)
    with pytest.raises(ValueError, match="valid action"):
        compute_gae(x, x, mask, torch.tensor([[True, True], [False, False]]))


@pytest.mark.parametrize("kwargs", [{"gamma": -.1}, {"gae_lambda": 1.1}, {"gamma": float("nan")}])
def test_invalid_discount_or_trace_decay(kwargs):
    x = torch.ones(1, 1)
    with pytest.raises(ValueError, match="gamma"):
        compute_gae(x, x, x.bool(), x.bool(), **kwargs)


def test_nonfinite_inputs_at_valid_positions_are_rejected():
    x = torch.ones(1, 2)
    for rewards, values in [(x * float("nan"), x), (x, x * float("inf"))]:
        with pytest.raises(ValueError, match="Non-finite"):
            compute_gae(rewards, values, x.bool(), x.bool())
