"""Replay memories for value-based off-policy RL.

Three composable pieces:

* ``UniformReplayBuffer`` - circular buffer of transitions.
* ``PrioritizedReplayBuffer`` - proportional prioritization with a sum-tree,
  importance-sampling weights and beta annealing (Schaul et al., 2016).
* ``NStepReplay`` - wrapper that emits n-step returns and flushes partial
  transitions at episode boundaries.

All samplers return a dictionary of CPU/device tensors:
``indices, weights, obs, actions, rewards, next_obs, dones``.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
import torch


class SumTree:
    """Binary sum-tree mapping priorities to replay indices in O(log N)."""

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.tree = np.zeros(2 * self.capacity, dtype=np.float64)
        self.data = np.zeros(self.capacity, dtype=np.float64)
        self._max_priority = 1.0

    def total(self) -> float:
        return float(self.tree[1])

    @property
    def max_priority(self) -> float:
        return float(self._max_priority)

    def update(self, index: int, priority: float) -> None:
        index = int(index)
        priority = float(priority)
        if not (0 <= index < self.capacity):
            raise IndexError(f"SumTree index {index} out of range [0, {self.capacity})")
        priority = max(0.0, priority)
        self.data[index] = priority
        self._max_priority = max(self._max_priority, priority)
        tree_index = index + self.capacity
        self.tree[tree_index] = priority
        tree_index //= 2
        while tree_index >= 1:
            self.tree[tree_index] = self.tree[2 * tree_index] + self.tree[2 * tree_index + 1]
            tree_index //= 2

    def priority(self, index: int) -> float:
        return float(self.data[int(index)])

    def find(self, prefix: float) -> tuple[int, float]:
        """Find the leaf whose cumulative interval contains ``prefix``."""
        if self.total() <= 0.0:
            raise ValueError("Cannot sample from a SumTree with zero total priority")
        prefix = float(np.clip(prefix, 1e-12, self.total() - 1e-12))
        index = 1
        while index < self.capacity:
            left = 2 * index
            if prefix <= self.tree[left]:
                index = left
            else:
                prefix -= self.tree[left]
                index = left + 1
        data_index = index - self.capacity
        return data_index, float(self.tree[index])


class UniformReplayBuffer:
    """Fixed-capacity circular replay buffer backed by NumPy arrays."""

    max_priority = 1.0

    def __init__(self, obs_dim: int, capacity: int = 100_000, seed: int = 0):
        self.obs_dim = int(obs_dim)
        self.capacity = int(capacity)
        self.observations = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros((self.capacity, 1), dtype=np.float32)
        self.next_observations = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.dones = np.zeros((self.capacity, 1), dtype=np.float32)
        self._ptr = 0
        self._size = 0
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self._size

    @property
    def size(self) -> int:
        return self._size

    def add(self, obs, action, reward, next_obs, done) -> None:
        index = self._ptr
        self.observations[index] = np.asarray(obs, dtype=np.float32)
        self.actions[index] = int(action)
        self.rewards[index, 0] = float(reward)
        self.next_observations[index] = np.asarray(next_obs, dtype=np.float32)
        self.dones[index, 0] = float(bool(done))
        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)
        self._on_add(index)

    def _on_add(self, index: int) -> None:
        pass

    def sample(
        self,
        batch_size: int,
        device: str | torch.device = "cpu",
        beta: float | None = None,
        **_: Any,
    ) -> dict[str, torch.Tensor]:
        if self._size < batch_size:
            raise ValueError("Not enough transitions in the replay buffer")
        indices = self._rng.integers(0, self._size, size=int(batch_size))
        return self._pack(indices, torch.ones(int(batch_size), dtype=torch.float32), device)

    def _pack(self, indices: np.ndarray, weights: torch.Tensor, device) -> dict[str, torch.Tensor]:
        indices = np.asarray(indices, dtype=np.int64)
        return {
            "indices": torch.as_tensor(indices, dtype=torch.long, device=device),
            "weights": weights.to(device=device, dtype=torch.float32),
            "obs": torch.as_tensor(self.observations[indices], dtype=torch.float32, device=device),
            "actions": torch.as_tensor(self.actions[indices], dtype=torch.long, device=device),
            "rewards": torch.as_tensor(self.rewards[indices], dtype=torch.float32, device=device),
            "next_obs": torch.as_tensor(self.next_observations[indices], dtype=torch.float32, device=device),
            "dones": torch.as_tensor(self.dones[indices], dtype=torch.float32, device=device),
        }

    def update_priorities(self, indices, priorities) -> None:
        # Uniform sampling has no priorities to update.
        return None


class PrioritizedReplayBuffer(UniformReplayBuffer):
    """Proportional prioritized experience replay (Schaul et al., 2016)."""

    def __init__(
        self,
        obs_dim: int,
        capacity: int = 100_000,
        seed: int = 0,
        *,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_frames: int = 100_000,
        epsilon: float = 1e-6,
    ):
        super().__init__(obs_dim, capacity=capacity, seed=seed)
        self.alpha = float(alpha)
        self.beta_start = float(beta_start)
        self.beta_frames = int(beta_frames)
        self.epsilon = float(epsilon)
        self.tree = SumTree(capacity)
        self._max_raw_priority = 1.0

    @property
    def max_priority(self) -> float:
        return float(self._max_raw_priority)

    def _scaled(self, priority: float) -> float:
        return float((max(0.0, float(priority)) + self.epsilon) ** self.alpha)

    def _on_add(self, index: int) -> None:
        self.tree.update(index, self._scaled(self._max_raw_priority))

    def update_priorities(self, indices, priorities) -> None:
        indices_np = np.asarray(indices, dtype=np.int64).reshape(-1)
        priorities_np = np.abs(np.asarray(priorities, dtype=np.float64)).reshape(-1)
        if len(indices_np) != len(priorities_np):
            raise ValueError("indices and priorities must have the same length")
        if len(priorities_np):
            self._max_raw_priority = max(self._max_raw_priority, float(priorities_np.max()))
        for index, priority in zip(indices_np, priorities_np):
            self.tree.update(int(index), self._scaled(float(priority)))

    def beta_for_progress(self, progress: float) -> float:
        return float(min(1.0, self.beta_start + (1.0 - self.beta_start) * max(0.0, progress)))

    def sample(
        self,
        batch_size: int,
        device: str | torch.device = "cpu",
        beta: float | None = None,
        **_: Any,
    ) -> dict[str, torch.Tensor]:
        if self._size < batch_size:
            raise ValueError("Not enough transitions in the replay buffer")
        batch_size = int(batch_size)
        beta = self.beta_start if beta is None else float(beta)
        total = self.tree.total()
        if total <= 0.0:
            raise ValueError("Prioritized buffer has zero total priority")
        segment = total / batch_size
        indices = np.empty(batch_size, dtype=np.int64)
        probabilities = np.empty(batch_size, dtype=np.float64)
        for i in range(batch_size):
            mass = self._rng.uniform(segment * i, segment * (i + 1))
            index, priority = self.tree.find(mass)
            indices[i] = index
            probabilities[i] = max(priority / total, 1e-12)
        weights = (self._size * probabilities) ** (-beta)
        weights = weights / weights.max()
        return self._pack(indices, torch.as_tensor(weights, dtype=torch.float32), device)


class NStepReplay:
    """Wrap a replay buffer and emit n-step discounted transitions.

    ``add`` expects the regular transition plus ``episode_end``.  Whenever an
    episode ends, remaining partial windows are flushed so every transition is
    eventually stored; the ``done`` flag follows the last transition in the
    window (so truncation with ``done=False`` still bootstraps correctly).
    """

    def __init__(self, inner: UniformReplayBuffer, n_step: int = 3, gamma: float = 0.99):
        if int(n_step) < 1:
            raise ValueError("n_step must be >= 1")
        self.inner = inner
        self.n_step = int(n_step)
        self.gamma = float(gamma)
        self.discount = self.gamma**self.n_step
        self._queues: dict[int, deque] = {}

    def __len__(self) -> int:
        return len(self.inner)

    @property
    def capacity(self) -> int:
        return self.inner.capacity

    @property
    def max_priority(self) -> float:
        return self.inner.max_priority

    def add(
        self,
        obs,
        action,
        reward,
        next_obs,
        done,
        *,
        episode_end: bool = False,
        env_id: int = 0,
    ) -> None:
        queue = self._queues.setdefault(int(env_id), deque())
        queue.append(
            (
                np.asarray(obs, dtype=np.float32).copy(),
                int(action),
                float(reward),
                np.asarray(next_obs, dtype=np.float32).copy(),
                float(bool(done)),
            )
        )
        if len(queue) >= self.n_step:
            self._emit(queue)
        if episode_end:
            while queue:
                self._emit(queue)

    def _emit(self, queue: deque) -> None:
        items = list(queue)
        discounted_return = 0.0
        factor = 1.0
        for item in items:
            discounted_return += factor * item[2]
            factor *= self.gamma
        first = items[0]
        last = items[-1]
        self.inner.add(
            first[0],
            first[1],
            discounted_return,
            last[3],
            bool(last[4]),
        )
        queue.popleft()

    def sample(self, batch_size: int, device="cpu", beta: float | None = None, **kwargs):
        return self.inner.sample(batch_size, device=device, beta=beta, **kwargs)

    def update_priorities(self, indices, priorities) -> None:
        self.inner.update_priorities(indices, priorities)

    def beta_for_progress(self, progress: float) -> float:
        if hasattr(self.inner, "beta_for_progress"):
            return self.inner.beta_for_progress(progress)
        return 1.0
