"""PPO with an auxiliary self-imitation loss for successful FrozenLake episodes."""

from collections import deque

import numpy as np
import torch

from AbstractAgent import ImageEnvironment
from PPO import PPOAgent


class PPOReplayAgent(PPOAgent):
    name = "PPO + replay"

    def __init__(self, env: ImageEnvironment, seed: int, *, gamma: float = 0.9,
                 learning_starts: int = 10_000, capacity: int = 10_000,
                 replay_updates: int = 4, device: str | torch.device = "cpu") -> None:
        if capacity < 1 or replay_updates < 0:
            raise ValueError("Require positive capacity and non-negative replay_updates")
        super().__init__(env, seed, gamma=gamma, learning_starts=learning_starts, device=device)
        self.replay_updates = replay_updates
        self.replay_rng = np.random.default_rng(seed + 1)
        self.memory: deque[tuple[int, int, float]] = deque(maxlen=capacity)
        self.episode: list[tuple[int, int, float]] = []

    def after_rollout(self, states: list[int], actions: list[int],
                      rewards: list[float], ends: list[bool]) -> None:
        # A crossing can span several rollouts. Wait for the actual outcome.
        for state, action, reward, done in zip(states, actions, rewards, ends, strict=True):
            self.episode.append((state, action, reward))
            if done:
                if reward > 0:
                    discounted = 0.0
                    transitions = []
                    for s, a, r in reversed(self.episode):
                        discounted = r + self.gamma * discounted
                        transitions.append((s, a, discounted))
                    self.memory.extend(reversed(transitions))
                self.episode.clear()

        if not self.memory or not self.replay_updates:
            return
        for _ in range(self.replay_updates):
            indices = self.replay_rng.integers(len(self.memory), size=self.batch_size)
            s_batch, a_batch, returns = zip(*(self.memory[int(i)] for i in indices))
            logits, values = self.network(self.images[list(s_batch)])
            taken = torch.tensor(a_batch, device=self.device)
            logp = logits.log_softmax(dim=1).gather(1, taken[:, None]).squeeze(1)
            # Only imitate outcomes above the critic's current estimate.
            gap = (torch.tensor(returns, dtype=values.dtype, device=self.device) - values).relu()
            if not gap.any():
                continue
            loss = -(logp * gap.detach()).mean() + 0.5 * gap.square().mean()
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
            self.optimizer.step()
