"""Five nonterminal states with a fair left/right policy and reward on right exit."""

from collections.abc import Sequence

import numpy as np


LEFT, START, RIGHT = 0, 3, 6
LABELS = ("A", "B", "C", "D", "E")


class Episode:
    """A complete nearest-neighbour path, including exactly one final terminal."""

    def __init__(self, states: Sequence[int]):
        path = np.asarray(states)
        if path.ndim != 1 or path.size < 2 or not np.issubdtype(path.dtype, np.integer):
            raise ValueError("Expected a one-dimensional integer path with at least one transition")
        if np.any(path[:-1] <= LEFT) or np.any(path[:-1] >= RIGHT) or path[-1] not in (LEFT, RIGHT):
            raise ValueError("Only the last state must be terminal (0 or 6)")
        self.states = path.astype(np.int64)
        if not np.all(np.abs(np.diff(self.states)) == 1):
            raise ValueError("Each step must go one state left or right")
        # R[t] is earned on entering S[t+1]. Both terminal values remain zero.
        self.rewards = (self.states[1:] == RIGHT).astype(np.float64)


def sample_episode(rng: np.random.Generator) -> Episode:
    states = [START]
    while states[-1] not in (LEFT, RIGHT):
        action = -1 if rng.random() < 0.5 else 1
        states.append(states[-1] + action)
    return Episode(states)


def bellman_values(gamma: float = 1.0) -> np.ndarray:
    """Solve (I - gamma P)V = r on A..E only, excluding terminal states."""
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must be in [0, 1]")
    n = len(LABELS)
    neighbours = np.diag(np.full(n - 1, 0.5), k=1)
    transition = neighbours + neighbours.T
    reward = np.zeros(n)
    reward[-1] = 0.5  # From E only the right action earns one.
    return np.linalg.solve(np.eye(n) - gamma * transition, reward)
