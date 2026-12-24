from typing import Any

import numpy as np
import torch

from AbstractAgent import ImageEnvironment
from EnsembleDQN import EnsembleAgent


class MSEEnsembleAgent(EnsembleAgent):
    """Use disagreement between Q-value heads as an exploration bonus."""

    name = "Ensemble UCB"

    def __init__(
        self, env: ImageEnvironment, seed: int, *, c: float = 1.0, **kwargs: Any
    ) -> None:
        if not np.isfinite(c) or c < 0:
            raise ValueError("c must be finite and non-negative")
        super().__init__(env, seed, **kwargs)
        self.c = c

    @torch.inference_mode()
    def select_action(self, encoded_state: torch.Tensor, episode: int) -> int:
        q = self.network(encoded_state[None])[0]
        spread, mean = torch.std_mean(q, dim=0, correction=0)
        scores = (mean + self.c * spread).cpu().numpy()
        best = np.flatnonzero(np.isclose(scores, scores.max()))
        return int(self.random_state.choice(best))
