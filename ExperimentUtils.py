import gymnasium as gym
import numpy as np
from numpy.typing import ArrayLike

from FrozenLakeImageWrapper import FrozenLakeImageWrapper


def max_state_action_pairs(env: gym.Env | FrozenLakeImageWrapper) -> int:
    """Count distinct (square, chosen action) pairs possible across FrozenLake episodes.

    Include attempts to move into walls or holes. Only follow positive-probability
    transitions that leave another decision before the episode ends. Reading the
    transition table leaves the current episode and random generator untouched.
    """
    lake = env.env if isinstance(env, FrozenLakeImageWrapper) else env
    model = lake.unwrapped
    limit = lake.spec.max_episode_steps if lake.spec is not None else None
    frontier = set(np.flatnonzero(model.initial_state_distrib > 0))
    visited = set()
    steps = 0
    while frontier and (limit is None or steps < limit):
        visited.update(frontier)
        frontier = {
            next_state
            for state in frontier
            for outcomes in model.P[state].values()
            for probability, next_state, _, terminated in outcomes
            if probability > 0 and not terminated and next_state not in visited
        }
        steps += 1

    return sum(len(model.P[state]) for state in visited)


def plot_results(
    max_episodes: int,
    model_name: str,
    env_name: str,
    rewards: ArrayLike,
    best_reward: float,
    n_boot: int = 1000,
    seed: int = 0,
    decay_episodes: int | None = None,
) -> None:
    """Plots smoothed discounted reward as a fraction of the best achievable reward,
    so results on different lakes and slip levels share one scale (1.0 = optimal).
    best_reward is the optimal value of the start state from value iteration.

    The line is the mean across runs; for multiple runs the band is a 95% percentile bootstrap confidence
    interval of that mean (n_boot resamples of the runs, the same statistic as seaborn's
    errorbar="ci"), computed for every episode at once with numpy. The fixed seed makes
    the band identical each time the cell is re-run."""
    fractions = np.asarray(rewards) / best_reward                 # [runs, episodes]
    n_runs, n_points = fractions.shape
    episodes = np.arange(max_episodes - n_points + 1, max_episodes + 1)   # smoothing window drops the first episodes

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(episodes, fractions.mean(axis=0))
    if n_runs > 1:
        resample = np.random.default_rng(seed).integers(0, n_runs, size=(n_boot, n_runs))
        # Count how often each run appears to avoid copying full curves 1,000 times.
        counts = np.array([np.bincount(row, minlength=n_runs) for row in resample])
        boot_means = (counts / n_runs) @ fractions
        low, high = np.percentile(boot_means, [2.5, 97.5], axis=0)
        ax.fill_between(episodes, low, high, alpha=0.2, linewidth=0)
    ax.axhline(1.0, color='grey', linestyle='--', linewidth=1)
    if decay_episodes is not None and decay_episodes < max_episodes:
        ax.axvline(decay_episodes, color="darkorange", linestyle=":", label="ε reaches zero")
        ax.legend(loc="lower right")
    ax.set_ylim(bottom=-0.05)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Fraction of optimal reward')
    ax.set_title("Discounted reward / optimal ({:.3f}) {} {}".format(best_reward, model_name, env_name))

    plt.show()


def max_episode_paths(env: gym.Env | FrozenLakeImageWrapper) -> int:
    """Count possible complete FrozenLake histories (s0, a0, s1, ..., sT).

    Count positive-probability outcomes once per requested action and next square.
    Holes, the goal and the episode time limit all end a path.
    """
    lake = env.env if isinstance(env, FrozenLakeImageWrapper) else env
    limit = lake.spec.max_episode_steps if lake.spec is not None else None
    if limit is None:
        raise ValueError("Counting paths with revisits requires an episode limit.")

    model = lake.unwrapped
    # A wall may produce the same next square through several slip outcomes.
    edges = {
        s: {(action, int(ns), bool(done))
            for action, outcomes in actions.items()
            for p, ns, _, done in outcomes if p > 0}
        for s, actions in model.P.items()
    }
    # With no steps left, the only continuation is to stop at the time limit.
    counts = {s: 1 for s in edges}
    for _ in range(limit):
        counts = {
            s: sum(1 if done else counts[ns] for _, ns, done in choices)
            for s, choices in edges.items()
        }
    return sum(counts[s] for s in np.flatnonzero(model.initial_state_distrib > 0))


class PathTrackingLake(FrozenLakeImageWrapper):
    """Count distinct complete paths within one training run, including warm-up."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self._path: list[int] = []
        self._seen: set[tuple[int, ...]] = set()
        self.path_counts: list[int] = []

    def reset(self) -> tuple[int, np.ndarray]:
        state, image = super().reset()
        self._path = [int(state)]
        return state, image

    def step(self, action: int) -> tuple[int, np.ndarray, float, bool, bool, dict[str, object]]:
        transition = super().step(action)
        state, _, _, terminated, truncated, _ = transition
        self._path.extend((int(action), int(state)))
        if terminated or truncated:
            self._seen.add(tuple(self._path))
            self.path_counts.append(len(self._seen))
        return transition
