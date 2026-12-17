import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from efficient_r1.algorithms.ppo import ppo_loss
from efficient_r1.algorithms.reinforce import reinforce_loss
from efficient_r1.trainers.bandit import action_log_probs
from efficient_r1.trainers.toy import run_toy
from efficient_r1.utils.config import load_config


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/toy.yaml"


@pytest.mark.parametrize("ratio,adv,objective,gradient,active", [
    (1.3, 1., 1.2, 0., 1.),
    (1.3, -1., -1.3, 1.3, 0.),
    (.7, 1., .7, -.7, 0.),
    (.7, -1., -.8, 0., 1.),
    (1., 1., 1., -1., 0.),
    (1., -1., -1., 1., 0.),
    (1.3, 0., 0., 0., 0.),
])
def test_surrogate_and_loss_gradient_wrt_logp(ratio, adv, objective, gradient, active):
    old = torch.tensor([[math.log(.5)]], dtype=torch.float64, requires_grad=True)
    new = torch.tensor([[math.log(.5 * ratio)]], dtype=torch.float64, requires_grad=True)
    weight = torch.full_like(old, adv, requires_grad=True)
    ref = old.detach().clone().requires_grad_()
    zero = torch.zeros_like(old)
    loss = ppo_loss(new, old, weight, zero, zero, torch.ones_like(old, dtype=torch.bool), ref_logp=ref)
    assert loss.policy_sum.item() == pytest.approx(-objective)
    assert loss.diagnostics["clip_fraction"] == active
    assert loss.diagnostics["outside_fraction"] == float(ratio != 1)
    assert loss.diagnostics["kl_ref_k3"] == pytest.approx(1 / ratio - 1 + math.log(ratio))
    loss.mean().backward()
    assert new.grad.item() == pytest.approx(gradient)
    assert old.grad is None and weight.grad is None and ref.grad is None


def test_masked_token_mean_and_critic_gradient():
    mask = torch.tensor([[True, True, False], [False, True, False]])
    new = torch.full(mask.shape, -.5).masked_fill(~mask, torch.nan).requires_grad_()
    old = new.detach().clone().requires_grad_()
    adv = torch.tensor([[1., 2., 90.], [90., -3., 90.]])
    values = torch.zeros_like(new, requires_grad=True)
    targets = adv.clone().requires_grad_()
    result = ppo_loss(new, old, adv, values, targets, mask)
    assert result.count == 3
    assert result.policy_sum.item() == 0
    assert result.value_sum.item() == 7
    assert result.mean().item() == pytest.approx(3.5 / 3)
    result.mean().backward()
    expected = torch.tensor([[-1., -2., 0.], [0., 3., 0.]]) / 3
    torch.testing.assert_close(new.grad, expected)
    torch.testing.assert_close(values.grad, expected * .5)
    assert old.grad is None and targets.grad is None


def test_first_actor_gradient_matches_reinforce_with_identical_advantages():
    theta = torch.tensor(0., dtype=torch.float64, requires_grad=True)
    new = action_log_probs(theta, torch.tensor([[1], [0]]))
    adv = torch.tensor([[1.], [-1.]], dtype=torch.float64)
    zero, mask = torch.zeros_like(adv), torch.ones_like(adv, dtype=torch.bool)
    ppo = ppo_loss(new, new.detach(), adv, zero, zero, mask)
    reinforce = reinforce_loss(new, adv, zero, mask)
    g_ppo, = torch.autograd.grad(ppo.mean(), theta, retain_graph=True)
    g_reinforce, = torch.autograd.grad(reinforce, theta)
    assert g_ppo.item() == g_reinforce.item() == -.5


def test_clipped_loss_gradcheck_away_from_boundaries():
    old = torch.full((2, 2), -1., dtype=torch.float64)
    new = (old + torch.tensor([[1.3, .7], [1.1, .9]], dtype=old.dtype).log()).requires_grad_()
    adv = torch.tensor([[1., -1.], [-1., 1.]], dtype=old.dtype)
    values = torch.zeros_like(old, requires_grad=True)
    mask = torch.ones_like(old, dtype=torch.bool)
    assert torch.autograd.gradcheck(
        lambda p, v: ppo_loss(p, old, adv, v, adv, mask).mean(), (new, values)
    )


def test_bfloat16_promoted_and_bad_inputs_detected():
    x = torch.ones(2, 2, dtype=torch.bfloat16)
    mask = x.bool()
    assert ppo_loss(-x, -x, x, x, x, mask).mean().dtype == torch.float32
    with pytest.raises(ValueError, match="mask"):
        ppo_loss(-x, -x, x, x, x, ~mask)
    with pytest.raises(ValueError, match="shape"):
        ppo_loss(-x, -x, x[:, :1], x, x, mask)
    with pytest.raises(ValueError, match="clip_eps"):
        ppo_loss(-x, -x, x, x, x, mask, clip_eps=-.2)
    with pytest.raises(FloatingPointError):
        ppo_loss(-x, -x, x, x, x * torch.nan, mask)
    with pytest.raises(FloatingPointError):
        ppo_loss(-x, -1000 * x, x, x, x, mask)


def test_frozen_round_snapshots_and_fresh_policy_each_round():
    config = load_config(CONFIG, ["train.rounds=5", "data.left_win=0", "data.right_win=1"])
    curves, steps = run_toy(config)
    assert (curves, steps) == run_toy(config)
    assert curves["reinforce"][0]["mean_return"] == curves["ppo"][0]["mean_return"]
    assert any(s["clip_fraction"] > 0 for s in steps)
    for i, row in enumerate(curves["ppo"]):
        epoch = steps[i * 4:(i + 1) * 4]
        assert epoch[0]["ratio_min"] == epoch[0]["ratio_max"] == 1.
        assert epoch[0]["kl_old_new"] == 0.
        if i == 0:
            assert epoch[0]["kl_ref_k3"] == 0.
        else:
            assert epoch[0]["kl_ref_k3"] > 0.
            assert epoch[0]["p_old"] == curves["ppo"][i - 1]["p_right"]
        for s in epoch:
            assert s["p_old"] == row["p_before"]
            assert s["value_old"] == row["value_before"]
            assert s["value_new"] == pytest.approx(
                row["mean_return"] + (.75 ** (s["epoch"] - 1)) * (s["value_old"] - row["mean_return"])
            )
        assert epoch[1]["ratio_max"] > 1.
    assert curves["ppo"][-1]["p_right"] > .5


def test_reverse_arms_and_disable_reuse():
    config = load_config(CONFIG, ["train.rounds=6", "train.policy_epochs=1",
                                 "data.left_win=1", "data.right_win=0"])
    curves, steps = run_toy(config)
    assert all(s["clip_fraction"] == 0 for s in steps)
    assert all(rows[-1]["p_right"] < .5 for rows in curves.values())


def test_cli_default_seed_list_and_outputs(tmp_path):
    result = subprocess.run(
        [sys.executable, "-B", "-m", "efficient_r1.cli", "train", "--config", str(CONFIG),
         "--set", "train.rounds=2"],
        env=dict(os.environ, PYTHONPATH=str(ROOT / "src"), CUDA_VISIBLE_DEVICES=""),
        cwd=tmp_path, text=True, capture_output=True, timeout=90,
    )
    assert result.returncode == 0, result.stderr
    seeds = []
    for path in (tmp_path / "artifacts/runs").iterdir():
        summary = json.loads((path / "summary.json").read_text())
        seeds.append(summary["seed"])
        assert summary["pulls_per_method"] == 64
        assert summary["updates"] == {"reinforce": 2, "ppo": 8}
        with (path / "toy.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
            assert len(rows) == 4
            assert {r["method"]: float(r["p_right"]) for r in rows} == summary["final_p_right"]
        with (path / "ppo_steps.csv").open(newline="") as stream:
            assert len(list(csv.DictReader(stream))) == 8
    assert sorted(seeds) == [42, 123, 2026]
