import numpy as np
import torch

from AbstractAgent import AbstractAgent, ImageEnvironment
from ReplayBuffer import State, TransitionBatch


class DeepQNetwork(torch.nn.Module):
    def __init__(
        self,
        env: ImageEnvironment,
        learning_rate: float,
        kernel_size: int,
        conv_out_channels: int,
        fc_out_features: int,
        seed: int,
        device: str | torch.device = "cpu",
    ) -> None:
        torch.nn.Module.__init__(self)
        torch.manual_seed(seed)
        self.random_state = np.random.RandomState(seed)
        self.n_actions = env.n_actions

        self.conv_layer = torch.nn.Conv2d(in_channels=env.state_shape[0], out_channels=conv_out_channels,
                                          kernel_size=kernel_size, stride=1)

        # Get the height and width
        h = env.h
        w = env.w

        h = h - kernel_size + 1
        w = w - kernel_size + 1

        self.fc_layer = torch.nn.Linear(in_features=h * w * conv_out_channels, out_features=fc_out_features)
        self.output_layer = torch.nn.Linear(in_features=fc_out_features, out_features=self.n_actions)

        self.to(device)  # Move parameters before Adam takes references to them.
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate, foreach=True)

    def forward(self, x: State | torch.Tensor) -> torch.Tensor:
        x = torch.as_tensor(x, dtype=torch.float32, device=self.conv_layer.weight.device)
        x = torch.relu(self.conv_layer(x)).flatten(1)
        x = torch.relu(self.fc_layer(x))
        return self.output_layer(x)

    def train_step(
        self, transitions: TransitionBatch, gamma: float, tdqn: torch.nn.Module
    ) -> None:
        # State batches already reside on the network device.
        states, actions, rewards, next_states, terminateds, truncateds = transitions

        device = self.conv_layer.weight.device
        actions = torch.from_numpy(actions).to(device)
        rewards = torch.from_numpy(rewards).to(device)
        not_done = torch.from_numpy((1 - terminateds) * (1 - truncateds)).to(device)

        q = self(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q = tdqn(next_states).max(dim=1)[0] * not_done

        target = rewards + gamma * next_q
        loss = torch.nn.functional.mse_loss(q, target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def eval_greedy(self, agent_net: State) -> int:
        best = np.flatnonzero(np.isclose(agent_net, agent_net.max()))
        return int(self.random_state.choice(best))


class DQNAgent(AbstractAgent):
    """DQN with epsilon-greedy exploration; epsilon decays linearly from `epsilon` to 0
    after warm-up over decay_episodes (all remaining episodes by default)."""

    name = 'DQN'

    def __init__(
        self,
        env: ImageEnvironment,
        seed: int,
        epsilon: float,
        *,
        decay_episodes: int | None = None,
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
        if decay_episodes is not None and decay_episodes < 2:
            raise ValueError("decay_episodes must be at least 2")
        self.decay_episodes = decay_episodes
        self.epsilon = epsilon
        super().__init__(
            env, seed, gamma, learning_rate, batch_size, target_update_frequency,
            buffer_size, kernel_size, conv_out_channels, fc_out_features, learning_starts,
            device=device,
        )

    def build_network(self) -> DeepQNetwork:
        return DeepQNetwork(self.env, self.learning_rate, self.kernel_size, self.conv_out_channels,
                            self.fc_out_features, seed=self.seed, device=self.device)

    def begin_training(self, max_episodes: int) -> None:
        # The number of episodes occupied by the step-based warm-up varies by seed.
        self.epsilons = np.ones(max_episodes)
        self.decay_start: int | None = None

    def select_action(self, encoded_state: State | torch.Tensor, episode: int) -> int:
        # AbstractAgent first calls this method after the random warm-up.
        if self.decay_start is None:
            self.decay_start = episode
            remaining = len(self.epsilons) - episode
            decay = self.decay_episodes or remaining
            self.epsilons[episode:] = 0.0
            self.epsilons[episode:episode + decay] = np.linspace(self.epsilon, 0, decay)[:remaining]

        if self.random_state.rand() < self.epsilons[episode]:
            return int(self.random_state.choice(self.n_actions))
        with torch.inference_mode():
            q = self.network(encoded_state[None])[0].cpu().numpy()
        return self.network.eval_greedy(q)
