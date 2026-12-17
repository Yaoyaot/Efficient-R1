"""E0: compare REINFORCE with a historical baseline and PPO at equal pull counts."""

import math

import torch

from ..algorithms.gae import compute_gae
from ..algorithms.ppo import ppo_loss
from ..algorithms.reinforce import reinforce_loss
from ..envs.bandit import TwoArmBandit
from .bandit import RewardEMA, action_log_probs


def _step(parameters: tuple[torch.Tensor, ...], lr: float) -> float:
    norm = math.hypot(*(p.grad.item() for p in parameters))
    if not math.isfinite(norm):
        raise FloatingPointError("Non-finite toy gradient")
    with torch.no_grad():
        for p in parameters:
            p.add_(p.grad, alpha=-lr)
            p.grad = None
            if not torch.isfinite(p):
                raise FloatingPointError("Non-finite toy parameter")
    return norm


def _train(env: TwoArmBandit, config: dict, method: str) -> tuple[list[dict], list[dict]]:
    algo, train = config["algorithm"], config["train"]
    rng = torch.Generator().manual_seed(train["seed"])
    theta = torch.tensor(algo["initial_logit"], dtype=torch.float64, requires_grad=True)
    ref_theta = theta.detach().clone()
    critic = torch.tensor(algo["initial_value"], dtype=torch.float64, requires_grad=True)
    ema = RewardEMA(algo["ema_decay"])
    shape = (config["sampler"]["batch_size"], 1)
    mask = torch.ones(shape, dtype=torch.bool)
    rounds, steps = [], []
    for index in range(1, train["rounds"] + 1):
        p = theta.detach().sigmoid().item()
        actions, rewards = env.sample(p, shape, rng)
        if method == "reinforce":
            baseline = ema.observe(rewards)
            estimate = baseline[0, 0].item()
            logp = action_log_probs(theta, actions)
            loss = reinforce_loss(logp, rewards, baseline, mask)
            loss.backward()
            _step((theta,), train["lr"])
            epochs = 1
        else:
            estimate = critic.item()
            baseline = torch.full_like(rewards, estimate)
            old = action_log_probs(theta.detach(), actions)
            ref = action_log_probs(ref_theta, actions)
            # Every pull terminates. Snapshot targets once before any SGD step.
            adv, targets = compute_gae(rewards, baseline, mask, mask, algo["gamma"],
                                       algo["gae_lambda"], normalize=algo["normalize"])
            epochs = train["policy_epochs"]
            for epoch in range(1, epochs + 1):
                new = action_log_probs(theta, actions)
                values = critic.expand_as(targets)
                loss = ppo_loss(new, old, adv, values, targets, mask,
                                clip_eps=algo["clip_eps"], ref_logp=ref)
                loss.mean(algo["value_coef"]).backward()
                with torch.no_grad():
                    variance = targets.var(correction=0)
                    explained = None if variance == 0 else (
                        1 - (targets - values).var(correction=0) / variance
                    ).item()
                steps.append({
                    "round": index, "epoch": epoch, "p_old": p,
                    "p_new": theta.detach().sigmoid().item(), "value_old": estimate,
                    "value_new": critic.item(), "policy_loss": loss.policy_sum.item() / loss.count,
                    "value_loss": loss.value_sum.item() / loss.count,
                    "explained_variance": explained, **loss.diagnostics,
                })
                steps[-1]["grad_norm"] = _step((theta, critic), train["lr"])
        new_p = theta.detach().sigmoid().item()
        rounds.append({
            "method": method, "round": index, "pulls": index * shape[0],
            "updates": index * epochs, "p_before": p, "p_right": new_p,
            "mean_return": rewards.mean().item(), "expected_return": env.expected_return(new_p),
            "advantage_variance": (rewards - baseline).var(correction=0).item(),
            "value_before": estimate, "value_error": abs(estimate - env.expected_return(p)),
        })
    return rounds, steps


def run_toy(config: dict) -> tuple[dict[str, list[dict]], list[dict]]:
    """Return separate on-policy learning curves and per-epoch PPO diagnostics."""
    data, sampler = config["data"], config["sampler"]
    algo, train = config["algorithm"], config["train"]
    if (data["task"], algo["name"], sampler["name"]) != ("toy", "ppo_vs_reinforce", "bernoulli"):
        raise ValueError("Expected toy, ppo_vs_reinforce and bernoulli")
    for n in (train["rounds"], train["policy_epochs"], sampler["batch_size"]):
        if type(n) is not int or n < 1:
            raise ValueError("rounds, policy_epochs and batch_size must be positive integers")
    for value in (train["lr"], algo["initial_logit"], algo["initial_value"], algo["value_coef"]):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Expected finite learning rate, initial parameters and value coefficient")
    if train["lr"] <= 0 or algo["value_coef"] < 0 or type(algo["normalize"]) is not bool:
        raise ValueError("Check lr, value_coef and normalize")
    env = TwoArmBandit(data["left_win"], data["right_win"])
    reinforce, _ = _train(env, config, "reinforce")
    ppo, steps = _train(env, config, "ppo")
    return {"reinforce": reinforce, "ppo": ppo}, steps
