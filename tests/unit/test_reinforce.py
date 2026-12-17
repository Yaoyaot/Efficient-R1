import csv
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from efficient_r1.algorithms.reinforce import leave_one_out, reinforce_loss, terminal_returns
from efficient_r1.envs.bandit import TwoArmBandit
from efficient_r1.trainers.bandit import RewardEMA, action_log_probs, run_bandit
from efficient_r1.utils.config import load_config


PROJECT = Path(__file__).resolve().parents[2]
CONFIG = PROJECT / "configs/bandit.yaml"


def test_known_optimum_and_deterministic_rewards():
    env = TwoArmBandit(0.2, 0.8)
    assert env.expected_return(.5) == pytest.approx(.5)
    assert env.exact_gradient(.5) == pytest.approx(.15)
    assert TwoArmBandit(.8, .2).exact_gradient(.5) == pytest.approx(-.15)
    assert TwoArmBandit(.3, .3).exact_gradient(.8) == 0
    actions, rewards = TwoArmBandit(0, 1).sample(.5, (8, 4), torch.Generator().manual_seed(7))
    assert actions.dtype == torch.long and actions.shape == (8, 4)
    torch.testing.assert_close(rewards, actions.double())


def test_terminal_discount_padding_and_trajectory_reduction():
    rewards = torch.tensor([1., 2.], requires_grad=True)
    mask = torch.tensor([[True, True, False], [False, True, False]])
    returns = terminal_returns(rewards, mask, gamma=.5)
    assert not returns.requires_grad
    torch.testing.assert_close(returns, torch.tensor([[.5, 1., 0.], [0., 2., 0.]]))
    scores = torch.tensor([[-2., -1., float("nan")], [0., -3., 0.]], requires_grad=True)
    baseline = torch.zeros_like(returns, requires_grad=True)
    loss = reinforce_loss(scores, returns.requires_grad_(), baseline, mask)
    assert loss.item() == pytest.approx(4.)
    loss.backward()
    torch.testing.assert_close(scores.grad, torch.tensor([[-.25, -.5, 0.], [0., -1., 0.]]))
    assert rewards.grad is None and returns.grad is None and baseline.grad is None


@pytest.mark.parametrize("action,reward,expected", [(1, 1, .25), (0, 1, -.25), (1, 0, -.25), (0, 0, .25)])
def test_single_sample_ascent_direction(action, reward, expected):
    theta = torch.tensor(0., dtype=torch.float64, requires_grad=True)
    scores = action_log_probs(theta, torch.tensor([[action]]))
    loss = reinforce_loss(scores, torch.full_like(scores, reward), torch.full_like(scores, .5),
                          torch.ones_like(scores, dtype=torch.bool))
    loss.backward()
    assert -theta.grad.item() == pytest.approx(expected)


def test_enumerate_all_pairs_and_show_bias_of_inclusive_mean():
    # At theta=0, enumerate (action, reward, joint probability) for two independent pulls.
    outcomes = [(0, 0, .4), (0, 1, .1), (1, 0, .1), (1, 1, .4)]
    gradients = dict.fromkeys(("none", "prior", "loo", "inclusive"), 0.)
    for first, second in itertools.product(outcomes, repeat=2):
        actions = torch.tensor([[first[0]], [second[0]]])
        rewards = torch.tensor([[first[1]], [second[1]]], dtype=torch.float64)
        baselines = {"none": torch.zeros_like(rewards), "prior": torch.full_like(rewards, .3),
                     "loo": leave_one_out(rewards.T).T, "inclusive": rewards.mean().expand_as(rewards)}
        for name, baseline in baselines.items():
            theta = torch.tensor(0., dtype=torch.float64, requires_grad=True)
            scores = action_log_probs(theta, actions)
            loss = reinforce_loss(scores, rewards, baseline, torch.ones_like(actions, dtype=torch.bool))
            loss.backward()
            gradients[name] -= first[2] * second[2] * theta.grad.item()
    assert gradients == pytest.approx({"none": .15, "prior": .15, "loo": .15, "inclusive": .075})


def test_ema_uses_previous_batches_only():
    ema = RewardEMA(.5)
    ones = torch.ones(2, 4, requires_grad=True)
    zeros = torch.zeros_like(ones)
    torch.testing.assert_close(ema.observe(ones), zeros)
    previous = ema.observe(zeros)
    assert not previous.requires_grad
    torch.testing.assert_close(previous, ones * .5)
    torch.testing.assert_close(ema.observe(ones), ones * .25)


def test_leave_one_out_excludes_self_and_other_groups():
    rewards = torch.tensor([[0., 1., 1.], [1., 1., 1.]], requires_grad=True)
    baseline = leave_one_out(rewards)
    assert not baseline.requires_grad
    torch.testing.assert_close(baseline, torch.tensor([[1., .5, .5], [1., 1., 1.]]))
    with pytest.raises(ValueError):
        leave_one_out(torch.zeros(2, 1))


def test_invalid_masks_shaped_inputs_and_nonfinite_scores():
    x = torch.ones(2, 2)
    mask = x.bool()
    with pytest.raises(ValueError):
        terminal_returns(torch.ones(2), ~mask)
    with pytest.raises(ValueError):
        reinforce_loss(x, x, x[:, :1], mask)
    with pytest.raises(ValueError):
        reinforce_loss(x * float("inf"), x, x, mask)
    with pytest.raises(ValueError):
        reinforce_loss(x, x, x, ~mask)


def test_shared_initial_draws_and_reproducible_updates():
    config = load_config(CONFIG, ["train.updates=8", "train.diagnostic_batches=20"])
    diagnostic, curves = run_bandit(config)
    assert diagnostic["exact_gradient"] == pytest.approx(.15)
    assert len({rows[0]["mean_return"] for rows in curves.values()}) == 1
    assert curves["ema"][0] == {**curves["none"][0], "baseline": "ema"}
    for name, rows in curves.items():
        config["algorithm"]["baseline"] = name
        config["train"]["diagnostic_batches"] = 30
        assert rows == run_bandit(config)[1][name]
        assert rows[-1]["p_right"] > .5
        assert rows[0]["p_right"] == pytest.approx(torch.sigmoid(torch.tensor(.5 * rows[0]["gradient"])).item())


def test_cli_writes_replayable_curves(tmp_path):
    result = subprocess.run(
        [sys.executable, "-B", "-m", "efficient_r1.cli", "train", "--config", str(CONFIG),
         "--set", "train.updates=3", "--set", "train.diagnostic_batches=10", "--seeds", "42", "123"],
        env=dict(os.environ, PYTHONPATH=str(PROJECT / "src"), CUDA_VISIBLE_DEVICES=""),
        cwd=tmp_path, text=True, capture_output=True, timeout=90,
    )
    assert result.returncode == 0, result.stderr
    seeds = []
    for directory in (tmp_path / "artifacts/runs").iterdir():
        summary = json.loads((directory / "summary.json").read_text())
        seeds.append(summary["seed"])
        with (directory / "bandit.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 9
        assert {row["baseline"]: float(row["p_right"]) for row in rows if row["update"] == "3"} == summary["final_p_right"]
    assert sorted(seeds) == [42, 123]
