"""Offline E3 reference checks. Run scripts.check_grpo_parity --trl in the baseline env."""

import math

import numpy as np
import pytest

from scripts.check_grpo_parity import (
    ATOL, RTOL, fixed_batch, normalization_gap, numpy_case, reference_advantage, scalar_loss,
)


def test_hand_computed_population_and_sample_scaling():
    rewards, ids, mask = fixed_batch()
    assert ids.shape == (12, 6) and mask.shape == (12, 5)
    assert mask.sum().item() == 29
    # The first zero in a completion is real EOS, later zero IDs are padding.
    assert ids[0, 2:].tolist() == [3, 0, 0, 0]
    assert mask[0].tolist() == [False, True, True, False, False]
    expected = np.array([.5, -.5, .5, -.5]) / (.5 + 1e-6)
    np.testing.assert_allclose(reference_advantage(rewards)[0], expected, atol=1e-12)
    gap = normalization_gap()
    np.testing.assert_allclose(gap["project"][0], expected, atol=ATOL, rtol=RTOL)
    assert gap["trl_019_formula"][0][0] == pytest.approx(.5 / (math.sqrt(1/3) + 1e-4))
    assert gap["max_abs"] > .2
    assert gap["project"][2] == gap["trl_019_formula"][2] == [0.] * 4


@pytest.mark.parametrize("reduction,expected", [("sequence", -.2), ("token", .4/3)])
def test_reference_with_hand_computed_clip_and_kl(reduction, expected):
    # First row contributes -1.2 once, second row +0.8 twice. Each action has x=log(2).
    mask = np.array([[True, False], [True, True]])
    old = np.full((2, 2), -2.)
    new = old + np.log([[1.3, np.nan], [.7, .7]])
    ref = new + math.log(2)
    cfg = dict(reduction=reduction, beta=.01, eps_low=.2, eps_high=.2)
    result = scalar_loss(new, old, ref, np.array([1., -1.]), mask, cfg)
    assert result == pytest.approx(expected + .01 * (1 - math.log(2)), abs=1e-12)


@pytest.mark.parametrize("reduction,low,high,beta", [
    ("sequence", .2, .2, .01),
    ("token", .2, .2, .01),
    ("sequence", .1, .3, 0.),
])
def test_all_action_gradients_match_central_differences(reduction, low, high, beta):
    result = numpy_case(dict(reduction=reduction, eps_low=low, eps_high=high, beta=beta))
    assert result["valid_tokens"] == 29
    assert 0 < result["clip_fraction"] < 1
    assert result["gradient_max_abs"] <= ATOL
    assert result["loss_abs"] <= ATOL
