"""Tabular prediction on a fixed policy. Values and traces live on CPU in float64."""

import numpy as np

from ..envs.random_walk import Episode, RIGHT, bellman_values, sample_episode


METHODS = ("mc", "td0", "td_lambda")


def discounted_returns(rewards: np.ndarray, gamma: float) -> np.ndarray:
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must be in [0, 1]")
    returns = np.empty(len(rewards), dtype=np.float64)
    future = 0.0
    for t in reversed(range(len(rewards))):
        future = rewards[t] + gamma * future
        returns[t] = future
    return returns


def _check_table(values: np.ndarray, alpha: float, gamma: float) -> None:
    if values.shape != (RIGHT + 1,) or values.dtype != np.float64:
        raise ValueError("Expected a float64 value table of shape [7]")
    if not np.isfinite(values).all() or values[0] != 0 or values[-1] != 0:
        raise ValueError("Values must be finite with zero terminal values")
    if not 0 < alpha <= 1 or not 0 <= gamma <= 1:
        raise ValueError("Expected 0 < alpha <= 1 and 0 <= gamma <= 1")


def update_mc(values: np.ndarray, episode: Episode, *, alpha: float, gamma: float) -> None:
    """Every-visit MC. Apply the completed returns in chronological visit order."""
    _check_table(values, alpha, gamma)
    returns = discounted_returns(episode.rewards, gamma)
    for state, target in zip(episode.states[:-1], returns):
        values[state] += alpha * (target - values[state])


def update_td(values: np.ndarray, episode: Episode, *, alpha: float, gamma: float,
              trace_decay: float = 0.0) -> None:
    """Online TD(lambda) with accumulating traces. Lambda zero is TD(0)."""
    _check_table(values, alpha, gamma)
    if not 0 <= trace_decay <= 1:
        raise ValueError("trace_decay must be in [0, 1]")
    trace = np.zeros_like(values)
    for t, reward in enumerate(episode.rewards):
        state = episode.states[t]
        next_state = episode.states[t + 1]
        delta = reward + gamma * values[next_state] - values[state]
        trace *= gamma * trace_decay
        trace[state] += 1.0
        values += alpha * delta * trace


def run_prediction(config: dict) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return truth [5] and one [episodes + 1, 5] history per selected method."""
    if config["data"]["task"] != "random_walk" or config["sampler"]["name"] != "uniform":
        raise ValueError("Prediction expects random_walk and the uniform policy")
    algorithm = config["algorithm"]
    name = algorithm["name"]
    if name not in (*METHODS, "compare"):
        raise ValueError(f"Unknown prediction method: {name}")
    methods = METHODS if name == "compare" else (name,)
    episodes = config["train"]["episodes"]
    if type(episodes) is not int or episodes <= 0:
        raise ValueError("train.episodes must be a positive integer")
    for key in ("gamma", "alpha", "initial_value", "trace_decay"):
        if type(algorithm[key]) not in (int, float) or not np.isfinite(algorithm[key]):
            raise ValueError(f"algorithm.{key} must be a finite number")
    gamma, alpha = algorithm["gamma"], algorithm["alpha"]
    truth = bellman_values(gamma)
    rng = np.random.default_rng(config["train"]["seed"])
    tables = {method: np.zeros(RIGHT + 1) for method in methods}
    histories = {method: np.empty((episodes + 1, len(truth))) for method in methods}
    for method, table in tables.items():
        table[1:-1] = algorithm["initial_value"]
        histories[method][0] = table[1:-1]

    for index in range(1, episodes + 1):
        episode = sample_episode(rng)
        for method, table in tables.items():
            if method == "mc":
                update_mc(table, episode, alpha=alpha, gamma=gamma)
            else:
                decay = algorithm["trace_decay"] if method == "td_lambda" else 0.0
                update_td(table, episode, alpha=alpha, gamma=gamma, trace_decay=decay)
            if not np.isfinite(table).all():
                raise FloatingPointError(f"{method} has non-finite values after episode {index}")
            histories[method][index] = table[1:-1]
    return truth, histories


def value_rmse(history: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Give all five nonterminal states equal weight at each episode."""
    if history.ndim != 2 or history.shape[1] != 5 or truth.shape != (5,):
        raise ValueError("Expected history [episodes + 1, 5] and truth [5]")
    return np.sqrt(np.mean((history - truth) ** 2, axis=1))
