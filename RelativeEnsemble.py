import numpy as np

from AdaptiveEnsemble import AdaptiveEnsembleAgent


class RelativeEnsembleAgent(AdaptiveEnsembleAgent):
    """Compare disagreement with the size of each action's mean Q-value."""

    name = "Relative disagreement"

    @staticmethod
    def exploration_probability(spread: np.ndarray, mean: np.ndarray) -> float:
        scale = np.abs(mean) + spread
        # Unanimous zero estimates contribute no disagreement. If all estimates
        # are zero, choose uniformly rather than always taking the first action.
        if not scale.any():
            return 1.0
        ratios = np.divide(spread, scale, out=np.zeros_like(scale, dtype=float), where=scale > 0)
        return float(ratios.max())
