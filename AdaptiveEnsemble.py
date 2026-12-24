import numpy as np
import torch

from EnsembleDQN import MeasuredEnsembleAgent


class AdaptiveEnsembleAgent(MeasuredEnsembleAgent):
    """Choose random moves according to disagreement relative to the action gap."""

    name = "Adaptive ensemble"

    @staticmethod
    def exploration_probability(spread: np.ndarray, mean: np.ndarray) -> float:
        sigma = float(spread.max())
        ordered = np.sort(mean)
        gap = float(ordered[-1]) - float(ordered[-2])
        return sigma / (sigma + gap) if sigma + gap else 1.0

    @torch.inference_mode()
    def select_action(self, encoded_state: torch.Tensor, episode: int) -> int:
        q = self.network(encoded_state[None])[0]
        spread, mean = torch.std_mean(q, dim=0, correction=0)
        values = mean.cpu().numpy()
        probability = self.exploration_probability(spread.cpu().numpy(), values)
        self.metric_sum[episode] += probability
        self.move_count[episode] += 1
        if self.random_state.random_sample() < probability:
            return int(self.random_state.randint(self.n_actions))
        return int(values.argmax())
