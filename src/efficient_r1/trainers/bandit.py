"""CPU comparison of independent REINFORCE runs and a fixed-policy variance diagnostic."""

import math

import torch
from torch.nn import functional as F

from ..algorithms.reinforce import leave_one_out, reinforce_loss, terminal_returns
from ..envs.bandit import TwoArmBandit


BASELINES = ("none", "ema", "loo")


class RewardEMA:
    """Use only previous batches to construct the current baseline."""

    def __init__(self, decay: float):
        if not 0 <= decay < 1:
            raise ValueError("ema_decay must be in [0, 1)")
        self.decay = decay
        self.value = 0.0

    def observe(self, rewards: torch.Tensor) -> torch.Tensor:
        previous = torch.full_like(rewards, self.value)
        self.value = self.decay * self.value + (1 - self.decay) * rewards.detach().mean().item()
        return previous


def _baseline(method: str, rewards: torch.Tensor, ema: RewardEMA) -> torch.Tensor:
    if method == "none":
        return torch.zeros_like(rewards)
    if method == "ema":
        return ema.observe(rewards)
    if method == "loo":
        return leave_one_out(rewards)
    raise ValueError(f"Unknown baseline: {method}")


def action_log_probs(theta: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Stable log pi(a) for a scalar right-arm logit."""
    return torch.where(actions == 1, -F.softplus(-theta), -F.softplus(theta))


def _diagnose(env, config, shape, methods):
    # Hold the policy fixed. All estimators see exactly the same actions and rewards.
    train = config["train"]
    algo = config["algorithm"]
    p = torch.tensor(algo["initial_logit"], dtype=torch.float64).sigmoid().item()
    generator = torch.Generator().manual_seed(train["seed"] ^ 0x9E3779B9)
    actions, rewards = env.sample(p, (train["diagnostic_batches"], *shape), generator)
    score = actions.double() - p
    results = {}
    for method in methods:
        ema = RewardEMA(algo["ema_decay"])
        if method == "ema":
            baseline = torch.stack([ema.observe(batch) for batch in rewards])
        else:
            baseline = _baseline(method, rewards, ema)
        estimates = (score * (rewards - baseline)).mean(dim=(1, 2))
        results[method] = {"gradient_mean": estimates.mean().item(),
                           "gradient_variance": estimates.var(correction=1).item()}
    return {"p_right": p, "exact_gradient": env.exact_gradient(p), "estimates": results}


def _train(env, config, shape, method):
    train = config["train"]
    algo = config["algorithm"]
    # Each baseline gets a fresh stream with the same seed. The policies can diverge.
    generator = torch.Generator().manual_seed(train["seed"])
    theta = torch.tensor(algo["initial_logit"], dtype=torch.float64, requires_grad=True)
    ema = RewardEMA(algo["ema_decay"])
    mask = torch.ones((math.prod(shape), 1), dtype=torch.bool)
    rows = []
    for step in range(1, train["updates"] + 1):
        p = theta.detach().sigmoid().item()
        actions, rewards = env.sample(p, shape, generator)
        baseline = _baseline(method, rewards, ema).reshape(-1, 1)
        returns = terminal_returns(rewards.flatten(), mask)
        log_probs = action_log_probs(theta, actions).reshape(-1, 1)
        loss = reinforce_loss(log_probs, returns, baseline, mask)
        loss.backward()
        gradient = -theta.grad.item()
        with torch.no_grad():
            theta.add_(theta.grad, alpha=-train["lr"])
            theta.grad = None
        if not torch.isfinite(theta):
            raise FloatingPointError(f"Non-finite logit for {method} at update {step}")
        new_p = theta.detach().sigmoid().item()
        rows.append({
            "baseline": method, "update": step, "p_before": p, "p_right": new_p,
            "mean_return": rewards.mean().item(), "expected_return": env.expected_return(new_p),
            "advantage_variance": (returns - baseline).var(correction=0).item(),
            "gradient": gradient, "exact_gradient": env.exact_gradient(p),
        })
    return rows


def run_bandit(config: dict) -> tuple[dict, dict[str, list[dict]]]:
    """Return the fixed-policy diagnostic and separate learning curves."""
    data, sampler = config["data"], config["sampler"]
    algo, train = config["algorithm"], config["train"]
    if (data["task"], algo["name"], sampler["name"]) != ("bandit", "reinforce", "bernoulli"):
        raise ValueError("Expected bandit, reinforce and bernoulli in the experiment config")
    env = TwoArmBandit(data["left_win"], data["right_win"])
    shape = (sampler["groups"], sampler["group_size"])
    for count in (*shape, train["updates"], train["diagnostic_batches"]):
        if type(count) is not int or count <= 0:
            raise ValueError("Batch dimensions, updates and diagnostic_batches must be positive integers")
    if train["diagnostic_batches"] < 2:
        raise ValueError("Need at least two diagnostic batches to estimate variance")
    for value in (algo["initial_logit"], algo["ema_decay"], train["lr"]):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Expected finite numeric logit, EMA decay and learning rate")
    if train["lr"] <= 0:
        raise ValueError("Learning rate must be positive")
    methods = BASELINES if algo["baseline"] == "compare" else (algo["baseline"],)
    diagnostic = _diagnose(env, config, shape, methods)
    curves = {method: _train(env, config, shape, method) for method in methods}
    return diagnostic, curves
