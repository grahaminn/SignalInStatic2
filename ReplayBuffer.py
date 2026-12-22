import numpy as np
import torch
from numpy.typing import NDArray

State = NDArray[np.float32] | NDArray[np.float64]
Transition = tuple[int, int, float, int, bool, bool]
FloatArray = NDArray[np.float32]
IndexArray = NDArray[np.int64]
ReplayBatch = tuple[IndexArray, IndexArray, FloatArray, IndexArray, FloatArray, FloatArray]
TransitionBatch = tuple[
    torch.Tensor, IndexArray, FloatArray, torch.Tensor, FloatArray, FloatArray
]


class ReplayBuffer:
    """Circular replay buffer stored in preallocated numpy arrays.

    draw() returns a tuple of batched arrays (state indices, actions, rewards,
    next-state indices, terminateds, truncateds), ready for torch.from_numpy.
    Index i counts from the oldest stored transition; batches are drawn with
    replacement using a generator private to this buffer.
    """

    def __init__(self, buffer_size: int, seed: int) -> None:
        self.buffer_size = buffer_size
        self.rng = np.random.default_rng(seed)
        self.size = 0   # number of transitions stored
        self.pos = 0    # next slot to write; once full, also the oldest transition
        self.states = np.empty(buffer_size, dtype=np.int64)
        self.next_states = np.empty(buffer_size, dtype=np.int64)
        self.actions = np.empty(buffer_size, dtype=np.int64)
        self.rewards = np.empty(buffer_size, dtype=np.float32)
        self.terminateds = np.empty(buffer_size, dtype=np.float32)
        self.truncateds = np.empty(buffer_size, dtype=np.float32)

    def __len__(self) -> int:
        return self.size

    def append(self, transition: Transition) -> None:
        state, action, reward, next_state, terminated, truncated = transition
        i = self.pos
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.terminateds[i] = terminated
        self.truncateds[i] = truncated
        self.pos = (self.pos + 1) % self.buffer_size
        self.size = min(self.size + 1, self.buffer_size)

    def draw(self, batch_size: int) -> ReplayBatch:
        if not self.size:
            raise ValueError("Cannot sample an empty replay buffer")
        # Ensure the batch size does not exceed the buffer size
        batch_size = min(batch_size, self.size)
        # Random sample (with replacement), indexed oldest-first
        indices = self.rng.integers(self.size, size=batch_size)
        if self.size == self.buffer_size:
            indices = (indices + self.pos) % self.buffer_size
        return (self.states[indices], self.actions[indices], self.rewards[indices],
                self.next_states[indices], self.terminateds[indices], self.truncateds[indices])
