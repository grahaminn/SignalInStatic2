from typing import cast

import gymnasium as gym
import numpy as np
from gymnasium.envs.toy_text.frozen_lake import FrozenLakeEnv
from numpy.typing import NDArray


class FrozenLakeImageWrapper:
    def __init__(self, env: gym.Env) -> None:
        self.env = env
        lake = cast(FrozenLakeEnv, env.unwrapped).desc.astype(str)
        self.h, self.w = lake.shape
        self.n_states = int(cast(gym.spaces.Discrete, env.observation_space).n)
        self.n_actions = int(cast(gym.spaces.Discrete, env.action_space).n)
        self.state_shape = (4, self.h, self.w)
        self.images = np.zeros((self.n_states, *self.state_shape), dtype=np.float32)
        self.images[:, 1:] = np.stack([lake == tile for tile in "SHG"])
        for state, image in enumerate(self.images):
            image[0].flat[state] = 1

    def encode_state(self, state: int) -> NDArray[np.float32]:
        return self.images[state]

    def reset(self) -> tuple[int, NDArray[np.float32]]:
        state, _ = self.env.reset()
        return state, self.encode_state(state)

    def step(self, action: int) -> tuple[int, NDArray[np.float32], float, bool, bool, dict[str, object]]:
        state, reward, terminated, truncated, info = self.env.step(action)
        return state, self.encode_state(state), float(reward), terminated, truncated, info
