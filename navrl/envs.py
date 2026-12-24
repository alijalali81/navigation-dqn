"""Pure-NumPy navigation environments for value-based deep RL.

``BananaNavEnv`` is a lightweight, CPU-friendly analogue of the Unity
ML-Agents Banana Collector task used in the original Udacity Project 1:

* continuous state with the same **37-dimensional** layout,
* four discrete actions (forward, backward, turn left, turn right),
* dense reward ``+1`` for a yellow target and ``-1`` for a blue distractor,
* episode target: average return >= 13 over 100 consecutive episodes.

The original 37-D Unity observation is: 2 velocity components plus 7 ray
sensors with 5 values each.  We keep that exact shape and a transparent,
documented sensor contract instead of pretending to reproduce Unity's
physics bit-for-bit.  The environment is intentionally small and learnable so
that the full DQN family can be benchmarked on a laptop CPU.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

RAY_ANGLES_DEG = (-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0)


class BananaNavEnv:
    """Continuous-state 2-D navigation with yellow/blue collectibles.

    Actions
    -------
    ``0`` move forward, ``1`` move backward, ``2`` turn left, ``3`` turn right.

    Observation (37 dims)
    ---------------------
    ``[vx, vy]`` (normalised displacement per step) followed by 7 rays
    ``[-90, -60, -30, 0, 30, 60, 90]`` degrees relative to heading.  Each ray
    contributes 5 values: yellow closeness, blue closeness, yellow side,
    blue side, and wall closeness.  Closeness is a smooth beam response
    ``cos(angle)^4 * max(0, 1 - distance / range)``; side multiplies closeness
    by ``sin(angle)``; wall closeness is ``max(0, 1 - wall_dist / range)``.

    Dynamics
    --------
    The agent has position, heading and a fixed move/turn step.  Yellow and
    blue bananas respawn after collection; the episode truncates after
    ``max_episode_steps`` steps (default 200).  There is no artificial time
    penalty: score is exactly ``#yellow - #blue`` collected, matching the
    original task's reward contract.  The default 8x8 world with 12 yellow
    and 4 blue bananas gives a dense enough reward signal for laptop-scale
    value-based RL while still separating random (~3), greedy (~36) and
    learned policies.
    """

    observation_dim = 37
    action_dim = 4
    max_episode_steps = 200
    banana_range = 6.0
    collect_radius = 1.0

    def __init__(
        self,
        seed: int | None = None,
        *,
        world_size: float = 8.0,
        n_yellow: int = 12,
        n_blue: int = 4,
        step_size: float = 0.45,
        turn_rate: float = 0.35,
        max_episode_steps: int | None = None,
        collect_radius: float | None = None,
    ):
        self.world_size = float(world_size)
        self.half_size = self.world_size / 2.0
        self.n_yellow = int(n_yellow)
        self.n_blue = int(n_blue)
        self.step_size = float(step_size)
        self.turn_rate = float(turn_rate)
        self.max_episode_steps = int(max_episode_steps) if max_episode_steps is not None else BananaNavEnv.max_episode_steps
        if collect_radius is not None:
            self.collect_radius = float(collect_radius)
        self.ray_angles = np.deg2rad(np.asarray(RAY_ANGLES_DEG, dtype=np.float64))
        self._rng = np.random.default_rng(seed)

        self.pos = np.zeros(2, dtype=np.float64)
        self.theta = 0.0
        self.velocity = np.zeros(2, dtype=np.float64)
        self.yellow = np.zeros((self.n_yellow, 2), dtype=np.float64)
        self.blue = np.zeros((self.n_blue, 2), dtype=np.float64)
        self.steps = 0
        self.yellow_collected = 0
        self.blue_collected = 0
        self.reset(seed=seed)

    # ------------------------------------------------------------------ reset
    def _sample_fruit(self, min_agent_distance: float = 0.0) -> np.ndarray:
        limit = self.half_size - 0.6
        existing = np.vstack([self.yellow, self.blue]) if (self.yellow.size or self.blue.size) else np.empty((0, 2))
        for _ in range(100):
            point = self._rng.uniform(-limit, limit, size=2)
            if min_agent_distance > 0.0 and np.linalg.norm(point - self.pos) < min_agent_distance:
                continue
            if existing.shape[0] and np.min(np.linalg.norm(existing - point, axis=1)) < 0.45:
                continue
            return point
        return self._rng.uniform(-limit, limit, size=2)

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.pos = self._rng.uniform(-1.0, 1.0, size=2).astype(np.float64)
        self.theta = float(self._rng.uniform(-math.pi, math.pi))
        self.velocity = np.zeros(2, dtype=np.float64)
        self.yellow = np.empty((0, 2), dtype=np.float64)
        self.blue = np.empty((0, 2), dtype=np.float64)
        self.yellow = np.array([self._sample_fruit(min_agent_distance=1.5) for _ in range(self.n_yellow)])
        self.blue = np.array([self._sample_fruit(min_agent_distance=1.5) for _ in range(self.n_blue)])
        self.steps = 0
        self.yellow_collected = 0
        self.blue_collected = 0
        return self._observation()

    # ------------------------------------------------------------- observation
    def _wall_distance(self, direction: np.ndarray) -> float:
        distances = []
        for axis in (0, 1):
            component = float(direction[axis])
            if component > 1e-9:
                distances.append((self.half_size - self.pos[axis]) / component)
            elif component < -1e-9:
                distances.append((-self.half_size - self.pos[axis]) / component)
        return float(min(distances)) if distances else self.world_size

    def _ray_features(self, world_angle: float, direction: np.ndarray) -> np.ndarray:
        wall_close = max(0.0, 1.0 - self._wall_distance(direction) / self.banana_range)
        result = []
        for fruits in (self.yellow, self.blue):
            best_close = 0.0
            best_side = 0.0
            if len(fruits):
                for fruit in fruits:
                    delta = fruit - self.pos
                    dist = float(np.linalg.norm(delta))
                    if dist < 1e-8 or dist > self.banana_range:
                        continue
                    angle = math.atan2(delta[1], delta[0]) - world_angle
                    angle = (angle + math.pi) % (2.0 * math.pi) - math.pi
                    cos_weight = max(0.0, math.cos(angle))
                    if cos_weight <= 0.0:
                        continue
                    closeness = (cos_weight**4) * (1.0 - dist / self.banana_range)
                    if closeness > best_close:
                        best_close = closeness
                        best_side = closeness * math.sin(angle)
            result.extend([best_close, best_side])
        # result is [y_close, y_side, b_close, b_side]
        return np.array([result[0], result[2], result[1], result[3], wall_close], dtype=np.float32)

    def _observation(self) -> np.ndarray:
        features = [self.velocity.astype(np.float32)]
        for ray_angle in self.ray_angles:
            world_angle = self.theta + float(ray_angle)
            direction = np.array([math.cos(world_angle), math.sin(world_angle)], dtype=np.float64)
            features.append(self._ray_features(world_angle, direction))
        obs = np.concatenate(features).astype(np.float32)
        assert obs.shape == (self.observation_dim,)
        return obs

    # ------------------------------------------------------------------- step
    def step(self, action: int):
        action = int(action)
        if action not in (0, 1, 2, 3):
            raise ValueError(f"Action must be in {{0, 1, 2, 3}}, got {action}")
        previous_pos = self.pos.copy()
        direction = np.array([math.cos(self.theta), math.sin(self.theta)], dtype=np.float64)

        if action == 0:
            self.pos = self.pos + direction * self.step_size
        elif action == 1:
            self.pos = self.pos - direction * self.step_size
        elif action == 2:
            self.theta = _wrap_angle(self.theta + self.turn_rate)
        else:
            self.theta = _wrap_angle(self.theta - self.turn_rate)

        boundary = self.half_size - 0.25
        self.pos = np.clip(self.pos, -boundary, boundary)
        self.velocity = (self.pos - previous_pos) / self.step_size

        reward = 0.0
        for is_yellow, fruits in ((True, self.yellow), (False, self.blue)):
            distances = np.linalg.norm(fruits - self.pos, axis=1) if len(fruits) else np.empty(0)
            collected = np.flatnonzero(distances <= self.collect_radius)
            for index in collected:
                if is_yellow:
                    reward += 1.0
                    self.yellow_collected += 1
                else:
                    reward -= 1.0
                    self.blue_collected += 1
                fruits[index] = self._sample_fruit(min_agent_distance=2.0)

        self.steps += 1
        truncated = self.steps >= self.max_episode_steps
        info = {
            "yellow": int(self.yellow_collected),
            "blue": int(self.blue_collected),
            "score": int(self.yellow_collected - self.blue_collected),
            "steps": int(self.steps),
        }
        return self._observation(), float(reward), False, bool(truncated), info


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def make_env(name: str = "banana_nav", seed: int | None = None, **kwargs) -> BananaNavEnv:
    """Create a navigation environment by short name."""
    key = name.lower().replace("-", "_")
    if key in ("banana_nav", "banana", "banananav", "navigation"):
        return BananaNavEnv(seed=seed, **kwargs)
    raise ValueError(f"Unknown environment {name!r}. Choose 'banana_nav'.")


# --------------------------------------------------------------------------
# Reference baselines (used by the benchmark script and tests)
# --------------------------------------------------------------------------
def random_policy_action(env: BananaNavEnv, rng: np.random.Generator) -> int:
    return int(rng.integers(env.action_dim))


def greedy_yellow_policy(env: BananaNavEnv, *, avoid_blue: bool = False) -> int:
    """Simple hand-coded policy: steer toward the nearest yellow banana.

    If ``avoid_blue`` is true, a blue banana that is much closer than the
    target is also steered away from.  This is a context baseline, not a
    learning algorithm.
    """
    if len(env.yellow) == 0:
        return 0
    yellow_deltas = env.yellow - env.pos
    yellow_distances = np.linalg.norm(yellow_deltas, axis=1)
    target_index = int(np.argmin(yellow_distances))
    target_delta = yellow_deltas[target_index]
    target_distance = float(yellow_distances[target_index])

    direction = target_delta
    if avoid_blue and len(env.blue):
        blue_deltas = env.blue - env.pos
        blue_distances = np.linalg.norm(blue_deltas, axis=1)
        closest_blue = int(np.argmin(blue_distances))
        if blue_distances[closest_blue] < min(target_distance, 1.4):
            # Step directly away from the threat.
            away = env.pos - env.blue[closest_blue]
            norm = float(np.linalg.norm(away))
            direction = away / norm if norm > 1e-8 else direction

    desired_angle = math.atan2(direction[1], direction[0])
    diff = _wrap_angle(desired_angle - env.theta)
    if abs(diff) > 0.2:
        return 2 if diff > 0 else 3
    return 0


def run_policy_episodes(
    policy: str = "random",
    *,
    episodes: int = 20,
    seed: int = 0,
    env_kwargs: dict | None = None,
) -> dict:
    """Evaluate a reference policy and return score statistics."""
    env = make_env("banana_nav", seed=seed, **(env_kwargs or {}))
    returns = []
    yellows = []
    blues = []
    for episode in range(episodes):
        obs = env.reset(seed=seed + episode)
        rng = np.random.default_rng(seed + 10_000 + episode)
        total = 0.0
        info = {}
        while True:
            if policy == "random":
                action = random_policy_action(env, rng)
            elif policy == "greedy_yellow":
                action = greedy_yellow_policy(env, avoid_blue=False)
            elif policy == "greedy_avoid_blue":
                action = greedy_yellow_policy(env, avoid_blue=True)
            elif policy == "zero":
                action = 0
            else:
                raise ValueError(f"Unknown policy: {policy}")
            obs, reward, terminated, truncated, info = env.step(action)
            total += float(reward)
            if terminated or truncated:
                break
        returns.append(float(total))
        yellows.append(float(info.get("yellow", 0)))
        blues.append(float(info.get("blue", 0)))

    array = np.asarray(returns, dtype=np.float64)
    return {
        "return_mean": float(array.mean()),
        "return_std": float(array.std()),
        "return_min": float(array.min()),
        "return_max": float(array.max()),
        "success_rate": float(np.mean(array >= 13.0)),
        "yellow_mean": float(np.mean(yellows)),
        "blue_mean": float(np.mean(blues)),
        "episodes": int(episodes),
    }
