"""Two arms, one decision per episode. Action 1 denotes the right arm."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TwoArmBandit:
    left_win: float
    right_win: float

    def __post_init__(self) -> None:
        for probability in (self.left_win, self.right_win):
            if type(probability) not in (float, int) or not 0 <= probability <= 1:
                raise ValueError("Arm probabilities must be in [0, 1]")

    def expected_return(self, p_right: float) -> float:
        return self.left_win + (self.right_win - self.left_win) * p_right

    def exact_gradient(self, p_right: float) -> float:
        """Derivative of expected return with respect to the right-arm logit."""
        return (self.right_win - self.left_win) * p_right * (1 - p_right)

    @torch.no_grad()
    def sample(self, p_right: float, shape: tuple[int, ...],
               generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= p_right <= 1:
            raise ValueError("p_right must be in [0, 1]")
        draws = torch.rand((*shape, 2), generator=generator, device="cpu", dtype=torch.float64)
        actions = (draws[..., 0] < p_right).long()
        win_prob = self.left_win + (self.right_win - self.left_win) * actions.double()
        rewards = (draws[..., 1] < win_prob).double()
        return actions, rewards
