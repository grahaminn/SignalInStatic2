import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike


def plot_results(
    max_episodes: int,
    model_name: str,
    env_name: str,
    rewards: ArrayLike,
    best_reward: float,
    n_boot: int = 1000,
    seed: int = 0,
) -> None:
    """Plots smoothed discounted reward as a fraction of the best achievable reward,
    so results on different lakes and slip levels share one scale (1.0 = optimal).
    best_reward is the optimal value of the start state from value iteration.

    The line is the mean across runs; the band is a 95% percentile bootstrap confidence
    interval of that mean (n_boot resamples of the runs, the same statistic as seaborn's
    errorbar="ci"), computed for every episode at once with numpy. The fixed seed makes
    the band identical each time the cell is re-run."""
    fractions = np.asarray(rewards) / best_reward                 # [runs, episodes]
    n_runs, n_points = fractions.shape
    episodes = np.arange(max_episodes - n_points, max_episodes)   # smoothing window drops the first episodes

    resample = np.random.default_rng(seed).integers(0, n_runs, size=(n_boot, n_runs))
    boot_means = fractions[resample].mean(axis=1)                 # [n_boot, episodes]
    low, high = np.percentile(boot_means, [2.5, 97.5], axis=0)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(episodes, fractions.mean(axis=0))
    ax.fill_between(episodes, low, high, alpha=0.2, linewidth=0)
    ax.axhline(1.0, color='grey', linestyle='--', linewidth=1)
    ax.set_ylim(bottom=-0.05)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Fraction of optimal reward')
    ax.set_title("Discounted reward / optimal ({:.3f}) {} {}".format(best_reward, model_name, env_name))

    plt.show()
