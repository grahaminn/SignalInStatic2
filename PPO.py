"""Clipped PPO for the image observations used by the FrozenLake DQN."""

import numpy as np
import torch
from torch import Tensor, nn

from AbstractAgent import ImageEnvironment, StateActionCoverage


class ActorCritic(nn.Module):
    """Share the DQN's convolution and hidden layer design between two heads."""

    def __init__(self, env: ImageEnvironment) -> None:
        super().__init__()
        self.conv_layer = nn.Conv2d(env.state_shape[0], 4, kernel_size=3)
        self.fc_layer = nn.Linear(4 * (env.h - 2) * (env.w - 2), 8)
        self.actor = nn.Linear(8, env.n_actions)
        self.critic = nn.Linear(8, 1)
        # A uniform initial policy makes the random warm-up an on-policy rollout.
        for head in (self.actor, self.critic):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        features = self.conv_layer(images).relu().flatten(1)
        hidden = self.fc_layer(features).relu()
        return self.actor(hidden), self.critic(hidden).squeeze(-1)


def advantages(rewards: list[float], ends: list[bool], values: list[float],
               bootstrap: float, gamma: float, gae_lambda: float) -> list[float]:
    """Generalised advantage estimates. Never carry credit across a reset."""
    result = [0.0] * len(rewards)
    trace = 0.0
    for i in reversed(range(len(rewards))):
        discount = 0.0 if ends[i] else gamma
        delta = rewards[i] + discount * bootstrap - values[i]
        trace = delta + discount * gae_lambda * trace
        result[i] = trace
        bootstrap = values[i]
    return result


class PPOAgent(StateActionCoverage):
    """Collect each rollout with a fixed policy, then optimise the clipped objective."""

    name = "PPO"

    def __init__(self, env: ImageEnvironment, seed: int, *, gamma: float = 0.9,
                 learning_rate: float = 0.001, learning_starts: int = 10_000,
                 rollout_steps: int = 512, batch_size: int = 128, epochs: int = 6,
                 gae_lambda: float = 0.95, clip: float = 0.2, entropy_coef: float = 0.001,
                 device: str | torch.device = "cpu") -> None:
        if min(rollout_steps, batch_size, epochs) < 1 or learning_starts < 0:
            raise ValueError("Invalid rollout, batch, epoch or warm-up length")
        self.env = env
        self.gamma = gamma
        super().__init__(env, learning_starts)
        self.rollout_steps = rollout_steps
        self.batch_size = batch_size
        self.epochs = epochs
        self.gae_lambda = gae_lambda
        self.clip = clip
        self.entropy_coef = entropy_coef
        self.device = torch.device(device)
        torch.manual_seed(seed)
        self.network = ActorCritic(env).to(self.device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=learning_rate)
        self.warmup_rng = np.random.RandomState(73_291 + seed)
        self.rng = np.random.default_rng(seed)
        images = np.stack([env.encode_state(i) for i in range(env.n_states)])
        self.images = torch.as_tensor(images, dtype=torch.float32, device=self.device)

    def _update(self, states: list[int], actions: list[int], old_logp: Tensor,
                adv: Tensor, targets: Tensor) -> None:
        images = self.images[states]
        taken = torch.tensor(actions, device=self.device)
        if len(states) > 1:
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        for _ in range(self.epochs):
            for idx in torch.randperm(len(states), device=self.device).split(self.batch_size):
                logits, values = self.network(images[idx])
                logp = logits.log_softmax(dim=1)
                selected = logp.gather(1, taken[idx, None]).squeeze(1)
                ratio = (selected - old_logp[idx]).exp()
                clipped = ratio.clamp(1 - self.clip, 1 + self.clip)
                policy_loss = -torch.minimum(ratio * adv[idx], clipped * adv[idx]).mean()
                value_loss = (values - targets[idx]).square().mean()
                entropy = -(logp.exp() * logp).sum(dim=1).mean()
                loss = policy_loss + 0.5 * value_loss - self.entropy_coef * entropy
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
                self.optimizer.step()

    def after_rollout(self, states: list[int], actions: list[int],
                      rewards: list[float], ends: list[bool]) -> None:
        """Optional auxiliary learning step after the on-policy update."""

    def learn(self, max_episodes: int) -> Tensor:
        """Return discounted training returns, including random warm-up episodes."""
        returns: list[float] = []
        state, _ = self.env.reset()
        score, discount = 0.0, 1.0
        while len(returns) < max_episodes:
            # Network weights stay fixed until the update, so evaluate each square once.
            with torch.no_grad():
                logits, values = self.network(self.images)
                logp = logits.log_softmax(dim=1)
                cdf = logp.exp().cpu().numpy().cumsum(axis=1)
                estimates = values.cpu().tolist()
            states: list[int] = []
            actions: list[int] = []
            rewards: list[float] = []
            ends: list[bool] = []
            warm = self.total_steps < self.learning_starts
            length = self.learning_starts - self.total_steps if warm else self.rollout_steps
            for _ in range(length):
                if warm:
                    action = int(self.warmup_rng.randint(self.env.n_actions))
                else:
                    action = int(np.searchsorted(cdf[state, :-1], self.rng.random(), side="right"))
                states.append(state)
                actions.append(action)
                state, _, reward, terminated, truncated, _ = self.env.step(action)
                # Match the DQN's treatment of the episode time limit.
                done = terminated or truncated
                rewards.append(reward)
                ends.append(done)
                self._record_step(states[-1], action, done)
                score += discount * reward
                discount *= self.gamma
                if done:
                    returns.append(score)
                    if len(returns) == max_episodes:
                        break
                    score, discount = 0.0, 1.0
                    state, _ = self.env.reset()
            if self.total_steps < self.learning_starts:
                continue
            trace = advantages(rewards, ends, [estimates[s] for s in states],
                               estimates[state], self.gamma, self.gae_lambda)
            adv = torch.tensor(trace, dtype=torch.float32, device=self.device)
            self._update(states, actions, logp[states, actions], adv, adv + values[states])
            self.after_rollout(states, actions, rewards, ends)
        return torch.tensor(returns)
