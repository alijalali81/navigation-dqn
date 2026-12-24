import unittest

import numpy as np
import torch

from navrl.buffers import (
    NStepReplay,
    PrioritizedReplayBuffer,
    SumTree,
    UniformReplayBuffer,
)


def fill_uniform(buffer: UniformReplayBuffer, count: int) -> None:
    for i in range(count):
        obs = np.full(buffer.obs_dim, i, dtype=np.float32)
        next_obs = np.full(buffer.obs_dim, i + 1, dtype=np.float32)
        buffer.add(obs, i % 4, float(i), next_obs, done=(i % 7 == 0))


class TestSumTree(unittest.TestCase):
    def test_update_and_total(self):
        tree = SumTree(4)
        tree.update(0, 1.0)
        tree.update(2, 3.0)
        self.assertAlmostEqual(tree.total(), 4.0)
        self.assertEqual(tree.max_priority, 3.0)
        self.assertEqual(tree.priority(2), 3.0)

    def test_negative_priority_is_clamped(self):
        tree = SumTree(4)
        tree.update(1, -5.0)
        self.assertEqual(tree.priority(1), 0.0)
        self.assertEqual(tree.total(), 0.0)

    def test_find_maps_prefix_to_leaf(self):
        tree = SumTree(4)
        for index, priority in enumerate([1.0, 2.0, 3.0, 4.0]):
            tree.update(index, priority)
        self.assertEqual(tree.find(0.5)[0], 0)
        self.assertEqual(tree.find(1.5)[0], 1)
        self.assertEqual(tree.find(3.5)[0], 2)
        self.assertEqual(tree.find(9.5)[0], 3)
        index, leaf_priority = tree.find(2.5)
        self.assertEqual(index, 1)
        self.assertEqual(leaf_priority, 2.0)

    def test_find_rejects_empty_tree(self):
        tree = SumTree(4)
        with self.assertRaises(ValueError):
            tree.find(0.1)

    def test_update_rejects_out_of_range(self):
        tree = SumTree(4)
        with self.assertRaises(IndexError):
            tree.update(4, 1.0)
        with self.assertRaises(IndexError):
            tree.update(-1, 1.0)


class TestUniformReplayBuffer(unittest.TestCase):
    def test_add_wrap_and_shapes(self):
        buffer = UniformReplayBuffer(obs_dim=3, capacity=5, seed=0)
        self.assertEqual(len(buffer), 0)
        self.assertEqual(buffer.max_priority, 1.0)
        with self.assertRaises(ValueError):
            buffer.sample(1)
        for i in range(7):
            obs = np.full(3, i, dtype=np.float32)
            buffer.add(obs, i % 4, float(i), obs + 0.5, done=(i == 6))
        self.assertEqual(len(buffer), 5)
        self.assertEqual(buffer.size, 5)
        self.assertEqual(buffer.capacity, 5)
        # Ring buffer overwrote entries 0 and 1; physical order is 5, 6, 2, 3, 4.
        np.testing.assert_allclose(buffer.observations[:, 0], [5, 6, 2, 3, 4])
        batch = buffer.sample(4, device="cpu")
        self.assertEqual(tuple(batch["obs"].shape), (4, 3))
        self.assertEqual(tuple(batch["actions"].shape), (4,))
        self.assertEqual(tuple(batch["rewards"].shape), (4, 1))
        self.assertEqual(tuple(batch["next_obs"].shape), (4, 3))
        self.assertEqual(tuple(batch["dones"].shape), (4, 1))
        self.assertEqual(tuple(batch["weights"].shape), (4,))
        self.assertEqual(batch["obs"].dtype, torch.float32)
        self.assertEqual(batch["actions"].dtype, torch.long)
        self.assertTrue(torch.all(batch["weights"] == 1.0))
        self.assertTrue(torch.all(batch["obs"][:, 0] >= 2.0))

    def test_sampling_is_seeded_and_update_priorities_is_noop(self):
        buffer = UniformReplayBuffer(obs_dim=1, capacity=20, seed=42)
        fill_uniform(buffer, 20)
        sample_a = buffer.sample(5)
        buffer._rng = np.random.default_rng(42)
        sample_b = buffer.sample(5)
        torch.testing.assert_close(sample_a["obs"], sample_b["obs"])
        buffer.update_priorities(sample_a["indices"], np.ones(5))
        self.assertEqual(len(buffer), 20)

    def test_done_flag_stored(self):
        buffer = UniformReplayBuffer(obs_dim=1, capacity=3, seed=0)
        buffer.add([0.0], 0, 0.0, [1.0], True)
        self.assertEqual(float(buffer.dones[0, 0]), 1.0)


class TestPrioritizedReplayBuffer(unittest.TestCase):
    def test_sample_shapes_and_normalized_weights(self):
        buffer = PrioritizedReplayBuffer(obs_dim=2, capacity=16, seed=0)
        fill_uniform(buffer, 10)
        batch = buffer.sample(5, beta=0.5)
        self.assertEqual(tuple(batch["obs"].shape), (5, 2))
        self.assertEqual(tuple(batch["weights"].shape), (5,))
        self.assertAlmostEqual(float(batch["weights"].max()), 1.0, places=6)
        self.assertTrue(torch.all(batch["weights"] > 0.0))
        # Only filled slots should ever be sampled.
        self.assertTrue(torch.all(batch["obs"][:, 0] < 10.0))

    def test_high_priority_transition_dominates_sampling(self):
        buffer = PrioritizedReplayBuffer(obs_dim=1, capacity=16, seed=0, alpha=1.0, epsilon=1e-6)
        for i in range(16):
            buffer.add(np.array([i], dtype=np.float32), i, float(i), np.array([i], dtype=np.float32), False)
        buffer.update_priorities(np.array([2]), np.array([1_000_000.0]))
        batch = buffer.sample(16, beta=0.4)
        sampled = batch["obs"][:, 0].to(torch.int64).tolist()
        self.assertGreaterEqual(sampled.count(2), 14)
        self.assertGreaterEqual(buffer.max_priority, 1_000_000.0)

    def test_update_priorities_length_mismatch_raises(self):
        buffer = PrioritizedReplayBuffer(obs_dim=1, capacity=8, seed=0)
        fill_uniform(buffer, 4)
        with self.assertRaises(ValueError):
            buffer.update_priorities([0, 1], [1.0])

    def test_update_priorities_uses_absolute_value(self):
        buffer = PrioritizedReplayBuffer(obs_dim=1, capacity=4, seed=0)
        fill_uniform(buffer, 2)
        buffer.update_priorities([0], [-3.0])
        self.assertEqual(buffer.tree.priority(0) > 0.0, True)
        self.assertGreaterEqual(buffer.max_priority, 3.0)

    def test_beta_annealing_and_clamping(self):
        buffer = PrioritizedReplayBuffer(obs_dim=1, capacity=8, seed=0, beta_start=0.4)
        self.assertAlmostEqual(buffer.beta_for_progress(0.0), 0.4)
        self.assertAlmostEqual(buffer.beta_for_progress(0.5), 0.7)
        self.assertAlmostEqual(buffer.beta_for_progress(1.0), 1.0)
        self.assertAlmostEqual(buffer.beta_for_progress(2.0), 1.0)
        self.assertAlmostEqual(buffer.beta_for_progress(-1.0), 0.4)

    def test_too_few_transitions_raises(self):
        buffer = PrioritizedReplayBuffer(obs_dim=1, capacity=8, seed=0)
        fill_uniform(buffer, 1)
        with self.assertRaises(ValueError):
            buffer.sample(2)

    def test_alpha_shapes_priorities(self):
        low = PrioritizedReplayBuffer(obs_dim=1, capacity=4, seed=0, alpha=0.0, epsilon=1e-9)
        high = PrioritizedReplayBuffer(obs_dim=1, capacity=4, seed=0, alpha=1.0, epsilon=1e-9)
        for buffer in (low, high):
            for i in range(4):
                buffer.add(np.array([i], dtype=np.float32), i, 0.0, np.array([i], dtype=np.float32), False)
        low.update_priorities([0], [5.0])
        high.update_priorities([0], [5.0])
        # alpha=0 ignores priority differences; alpha=1 strongly upweights index 0.
        self.assertAlmostEqual(low.tree.priority(0), 1.0)
        self.assertGreater(high.tree.priority(0), high.tree.priority(1))


class TestNStepReplay(unittest.TestCase):
    def test_n_step_return_and_bootstrapping(self):
        inner = UniformReplayBuffer(obs_dim=1, capacity=16, seed=0)
        replay = NStepReplay(inner, n_step=3, gamma=0.5)
        self.assertEqual(len(replay), 0)
        obs = [np.array([float(i)], dtype=np.float32) for i in range(6)]
        for i in range(3):
            replay.add(obs[i], i, float(i + 1), obs[i + 1], False)
        self.assertEqual(len(inner), 1)
        self.assertEqual(len(replay), 1)
        self.assertEqual(inner.actions[0], 0)
        self.assertAlmostEqual(float(inner.rewards[0, 0]), 1.0 + 0.5 * 2.0 + 0.25 * 3.0, places=6)
        np.testing.assert_allclose(inner.next_observations[0], obs[3])
        self.assertEqual(float(inner.dones[0, 0]), 0.0)

        # Flushing at episode end emits the partial windows.
        replay.add(obs[3], 3, 4.0, obs[4], False, episode_end=False)
        replay.add(obs[4], 0, 5.0, obs[5], True, episode_end=True)
        self.assertEqual(len(inner), 5)
        # Remaining stored returns are for starting indices 2, 3, 4.
        stored = inner.rewards[:5, 0]
        self.assertAlmostEqual(float(stored[1]), 2.0 + 0.5 * 3.0 + 0.25 * 4.0, places=6)
        self.assertAlmostEqual(float(stored[2]), 3.0 + 0.5 * 4.0 + 0.25 * 5.0, places=6)
        self.assertAlmostEqual(float(stored[3]), 4.0 + 0.5 * 5.0, places=6)
        self.assertAlmostEqual(float(stored[4]), 5.0, places=6)
        self.assertEqual(int(inner.dones[4, 0]), 1)
        self.assertEqual(int(inner.dones[3, 0]), 1)
        # The unflushed window [2, 3, 4] also ends at the terminal transition.
        self.assertEqual(int(inner.dones[2, 0]), 1)
        self.assertEqual(int(inner.dones[0, 0]), 0)

    def test_n_step_flush_sets_terminal_done(self):
        inner = UniformReplayBuffer(obs_dim=1, capacity=16, seed=0)
        replay = NStepReplay(inner, n_step=3, gamma=0.9)
        for i in range(2):
            replay.add([float(i)], 0, 1.0, [float(i + 1)], i == 1, episode_end=(i == 1))
        self.assertEqual(len(inner), 2)
        self.assertEqual(int(inner.dones[0, 0]), 1)
        self.assertEqual(int(inner.dones[1, 0]), 1)

    def test_n_step_capacity_and_priority_delegation(self):
        inner = PrioritizedReplayBuffer(obs_dim=1, capacity=8, seed=0)
        replay = NStepReplay(inner, n_step=2, gamma=0.9)
        self.assertEqual(replay.capacity, 8)
        for i in range(2):
            replay.add([float(i)], 0, 1.0, [float(i + 1)], False, episode_end=(i == 1))
        self.assertEqual(len(replay), 2)
        batch = replay.sample(1, beta=0.6)
        self.assertIn("weights", batch)
        replay.update_priorities(batch["indices"], [2.0])
        self.assertGreaterEqual(replay.inner.max_priority, 2.0)
        self.assertAlmostEqual(replay.beta_for_progress(0.5), inner.beta_for_progress(0.5))

    def test_beta_and_max_priority_defaults(self):
        inner = UniformReplayBuffer(obs_dim=1, capacity=4, seed=0)
        replay = NStepReplay(inner, n_step=2, gamma=0.9)
        self.assertEqual(replay.beta_for_progress(0.5), 1.0)
        self.assertEqual(replay.max_priority, 1.0)

    def test_invalid_n_step(self):
        inner = UniformReplayBuffer(obs_dim=1, capacity=4, seed=0)
        with self.assertRaises(ValueError):
            NStepReplay(inner, n_step=0)

    def test_episode_boundaries_are_independent_per_env(self):
        inner = UniformReplayBuffer(obs_dim=1, capacity=16, seed=0)
        replay = NStepReplay(inner, n_step=2, gamma=0.5)
        replay.add([0.0], 0, 1.0, [1.0], False, env_id=0)
        replay.add([0.0], 1, 10.0, [1.0], False, env_id=1)
        self.assertEqual(len(inner), 0)
        replay.add([1.0], 0, 2.0, [2.0], False, env_id=0)
        self.assertEqual(len(inner), 1)
        self.assertAlmostEqual(float(inner.rewards[0, 0]), 1.0 + 0.5 * 2.0)


if __name__ == "__main__":
    unittest.main()
