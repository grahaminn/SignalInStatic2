"""Shared DQN network and base classes for ensemble exploration strategies."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from AbstractAgent import AbstractAgent, ImageEnvironment
from ReplayBuffer import TransitionBatch


class MSEEnsembleNetwork(nn.Module):
    """A shared convolution with independently initialised DQN heads."""

    def __init__(
        self, env: ImageEnvironment, learning_rate: float, kernel_size: int,
        conv_out_channels: int, fc_out_features: int, seed: int, n_heads: int,
        device: torch.device,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.n_heads = n_heads
        n_actions = env.n_actions
        self.conv_layer = nn.Conv2d(in_channels=env.state_shape[0], out_channels=conv_out_channels,
                                    kernel_size=kernel_size, stride=1)

        h = env.h - kernel_size + 1
        w = env.w - kernel_size + 1

        # All heads are evaluated in one batched matmul per layer instead of a Python
        # loop over separate nn.Linear modules. The weights are initialised by building
        # the per-head nn.Linear layers in the same order as before and stacking them,
        # so a given seed gives exactly the same starting network.
        fc_in = h * w * conv_out_channels
        heads = [(nn.Linear(fc_in, fc_out_features), nn.Linear(fc_out_features, n_actions))
                 for _ in range(n_heads)]
        self.head_w1 = nn.Parameter(torch.stack([l1.weight.T for l1, _ in heads]).detach().contiguous())  # [H, F, fc]
        self.head_b1 = nn.Parameter(torch.stack([l1.bias for l1, _ in heads]).detach().unsqueeze(1))     # [H, 1, fc]
        self.head_w2 = nn.Parameter(torch.stack([l2.weight.T for _, l2 in heads]).detach().contiguous())  # [H, fc, A]
        self.head_b2 = nn.Parameter(torch.stack([l2.bias for _, l2 in heads]).detach().unsqueeze(1))     # [H, 1, A]

        self.to(device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate, foreach=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv_layer(x)).flatten(1)
        x = x.unsqueeze(0).expand(self.n_heads, -1, -1)                        # [H, B, F]
        x = torch.relu(torch.baddbmm(self.head_b1, x, self.head_w1))            # [H, B, fc]
        return torch.baddbmm(self.head_b2, x, self.head_w2).transpose(0, 1)     # [B, H, A]

    def train_step(
        self, transitions: TransitionBatch, gamma: float, tdqn: nn.Module
    ) -> None:
        states, actions, rewards, next_states, terminated, truncated = transitions
        indices = torch.from_numpy(actions).to(states.device)[:, None, None]
        indices = indices.expand(-1, self.n_heads, 1)
        predictions = self(states).gather(2, indices).squeeze(2)
        with torch.no_grad():
            # Each head learns from its own matching target head, using the largest target Q-value.
            future = tdqn(next_states).amax(dim=2)
            mask = torch.from_numpy((1 - terminated) * (1 - truncated)).to(states.device)
            targets = torch.from_numpy(rewards).to(states.device)[:, None] + gamma * mask[:, None] * future
        loss = F.mse_loss(predictions, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


class EnsembleAgent(AbstractAgent):
    """Build matching online and target networks for ensemble strategies."""

    network: MSEEnsembleNetwork

    def __init__(
        self,
        env: ImageEnvironment,
        seed: int,
        *,
        gamma: float,
        learning_rate: float,
        batch_size: int,
        target_update_frequency: int,
        buffer_size: int,
        kernel_size: int,
        conv_out_channels: int,
        fc_out_features: int,
        n_heads: int = 10,
        learning_starts: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        if n_heads < 2:
            raise ValueError("An ensemble needs at least two heads")
        self.n_heads = n_heads
        super().__init__(
            env, seed, gamma, learning_rate, batch_size, target_update_frequency,
            buffer_size, kernel_size, conv_out_channels, fc_out_features,
            learning_starts=learning_starts, device=device,
        )

    def build_network(self) -> MSEEnsembleNetwork:
        return MSEEnsembleNetwork(
            self.env, self.learning_rate, self.kernel_size, self.conv_out_channels,
            self.fc_out_features, self.seed, self.n_heads, self.device,
        )


class MeasuredEnsembleAgent(EnsembleAgent):
    """Track one diagnostic per move and evaluate the final mean policy."""

    metric_label = "Probability of choosing at random"

    def begin_training(self, max_episodes: int) -> None:
        if self.learning_starts:
            raise ValueError("Exploration starts at the first move.")
        self.metric_sum = np.zeros(max_episodes)
        self.move_count = np.zeros(max_episodes, dtype=np.int64)

    @torch.inference_mode()
    def greedy_episode(self) -> tuple[float, int]:
        """Evaluate once without training. Break exact ties by lowest action index."""
        training = self.network.training
        self.network.eval()
        try:
            state, _ = self.env.reset()
            total = 0.0
            steps = 0
            while True:
                q = self.network(self.state_images[state][None])[0]
                action = int(q.mean(dim=0).argmax().item())
                state, _, reward, terminated, truncated, _ = self.env.step(action)
                total += self.gamma ** steps * reward
                steps += 1
                if terminated or truncated:
                    return total, steps
        finally:
            self.network.train(training)


class VotingAgent(MeasuredEnsembleAgent):
    """Measure disagreement between the heads on each visited state."""

    metric_label = "Normalised voting entropy"

    def begin_training(self, max_episodes: int) -> None:
        super().begin_training(max_episodes)
        # Precompute each possible vote count's contribution to entropy.
        self.entropy_terms = np.zeros(self.n_heads + 1)
        if self.n_actions > 1:
            p = np.arange(1, self.n_heads + 1) / self.n_heads
            self.entropy_terms[1:] = -p * np.log(p) / np.log(self.n_actions)

    def record_votes(self, q: torch.Tensor, episode: int) -> np.ndarray:
        votes = q[0].argmax(dim=1).cpu().numpy()
        counts = np.bincount(votes, minlength=self.n_actions)
        self.metric_sum[episode] += self.entropy_terms[counts].sum()
        self.move_count[episode] += 1
        return votes
