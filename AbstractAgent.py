from abc import ABC, abstractmethod
from typing import Callable, Protocol

import numpy as np
import torch

from ExperimentUtils import max_state_action_pairs
from FrozenLakeImageWrapper import FrozenLakeImageWrapper
from ReplayBuffer import ReplayBuffer, State


class ImageEnvironment(Protocol):
    """Environment that supplies an image alongside each state index."""

    n_states: int
    n_actions: int
    state_shape: tuple[int, int, int]
    h: int
    w: int

    def encode_state(self, state: int) -> State: ...

    def reset(self) -> tuple[int, State]: ...

    def step(self, action: int) -> tuple[int, State, float, bool, bool, dict[str, object]]: ...


class StateActionCoverage:
    """Cumulative coverage of requested actions across the lifetime of one agent."""

    def __init__(self, env: ImageEnvironment, learning_starts: int) -> None:
        # In a real environment we rarely know how many state-action pairs are
        # reachable. We can still count visited pairs, but cannot give a percentage.
        self._maximum_pairs = (
            max_state_action_pairs(env) if isinstance(env, FrozenLakeImageWrapper) else None
        )
        self._visited_pairs: set[tuple[int, int]] = set()
        self.coverage_by_episode: list[float | None] = []
        self.warmup_coverage: float | None = (
            self.state_action_coverage() if learning_starts == 0 else None
        )
        self.learning_starts = learning_starts
        self.total_steps = 0

    def visited_state_action_pairs(self) -> frozenset[tuple[int, int]]:
        """Return a snapshot of distinct (starting square, requested action) pairs."""
        return frozenset(self._visited_pairs)

    def state_action_count(self) -> int:
        return len(self._visited_pairs)

    def state_action_coverage(self) -> float | None:
        """Return a percentage from 0 to 100, or None if the maximum is unknown."""
        if not self._maximum_pairs:
            return None
        return 100.0 * self.state_action_count() / self._maximum_pairs

    def _record_step(self, state: int, action: int, done: bool) -> None:
        # Count real interactions only, including warm-up and moves blocked by walls.
        self._visited_pairs.add((int(state), int(action)))
        self.total_steps += 1
        if self.total_steps == self.learning_starts:
            self.warmup_coverage = self.state_action_coverage()
        if done:
            self.coverage_by_episode.append(self.state_action_coverage())


class AbstractAgent(StateActionCoverage, ABC):
    """Base class for every deep Q-learning method in this project.

    All agents are used the same way:

        agent = SomeAgent(env, seed=..., **hyperparameters)
        rewards = agent.learn(max_episodes)   # tensor of discounted reward per episode

    The training loop (replay buffer, optional random warm-up, target-network updates,
    reward bookkeeping) lives here and is shared. A new method only has to provide:

        build_network()                       -> the online / target network (an nn.Module
                                                 with a train_step(transitions, gamma, target)
                                                 method)
        select_action(encoded_state, episode) -> the action to take in that state

    and may override begin_training(max_episodes) to set up per-run schedules.
    """

    def __init__(
        self,
        env: ImageEnvironment,
        seed: int,
        gamma: float,
        learning_rate: float,
        batch_size: int,
        target_update_frequency: int,
        buffer_size: int,
        kernel_size: int,
        conv_out_channels: int,
        fc_out_features: int,
        learning_starts: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.env = env
        self.seed = seed
        self.gamma = gamma
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.target_update_frequency = target_update_frequency
        self.kernel_size = kernel_size
        self.conv_out_channels = conv_out_channels
        self.fc_out_features = fc_out_features
        # learning_starts: number of initial agent steps that take uniformly random actions,
        # with no training until then (Nikolov et al., 2019, use 50,000 on Atari). Without it,
        # actions the agent never tries keep their random initial values, and an agent can get stuck
        # repeating one move (e.g. walking into a wall) for the whole run.
        super().__init__(env, learning_starts)
        self.n_actions = env.n_actions

        self.random_state = np.random.RandomState(seed)
        images = np.asarray(
            [env.encode_state(i) for i in range(env.n_states)], dtype=np.float32
        )
        self.state_images = torch.as_tensor(images, device=self.device)
        self.replay_buffer = ReplayBuffer(buffer_size, seed=seed)
        self.warmup_rng = np.random.RandomState(73_291 + seed)  # separate RNG: other sampling is unchanged

        self.network = self.build_network().to(self.device)
        self.target_network = self.build_network().to(self.device)
        self.target_network.requires_grad_(False)

    @abstractmethod
    def build_network(self) -> torch.nn.Module:
        """Return a new network. Called twice: once for the online and once for the target network."""

    @abstractmethod
    def select_action(self, encoded_state: torch.Tensor, episode: int) -> int:
        """Return the action to take in encoded_state during the given episode (after any warm-up)."""

    def begin_training(self, max_episodes: int) -> None:
        """Hook called at the start of learn(), e.g. to build an exploration schedule."""

    def learn(
        self, max_episodes: int, *, after_episode: Callable[[int], None] | None = None
    ) -> torch.Tensor:
        self.begin_training(max_episodes)
        env = self.env
        sums_of_rewards = []

        for i in range(max_episodes):
            state, _ = env.reset()
            sum_of_discounted_rewards = 0.0
            terminated = False
            truncated = False
            t = 0

            while not (terminated or truncated):
                if self.total_steps < self.learning_starts:
                    action = self.warmup_rng.randint(self.n_actions)
                else:
                    action = self.select_action(self.state_images[state], i)

                next_state, _, reward, terminated, truncated, _ = env.step(action)

                sum_of_discounted_rewards += self.gamma ** t * reward
                self.replay_buffer.append((state, action, reward, next_state, terminated, truncated))
                self._record_step(state, action, terminated or truncated)
                state = next_state
                t += 1

                if len(self.replay_buffer) >= self.batch_size and self.total_steps >= self.learning_starts:
                    states, actions, rewards, next_states, ends, timeouts = self.replay_buffer.draw(
                        self.batch_size
                    )
                    states = torch.from_numpy(states).to(self.device)
                    next_states = torch.from_numpy(next_states).to(self.device)
                    transitions = (
                        self.state_images.index_select(0, states), actions, rewards,
                        self.state_images.index_select(0, next_states), ends, timeouts,
                    )
                    self.network.train_step(transitions, self.gamma, self.target_network)

            sums_of_rewards.append(sum_of_discounted_rewards)

            if (i % self.target_update_frequency) == 0:
                self.target_network.load_state_dict(self.network.state_dict())

            if after_episode is not None:
                after_episode(i + 1)

        return torch.tensor(sums_of_rewards)
