import math
import unittest

import numpy as np

from navrl import (
    ALGORITHMS,
    BananaNavEnv,
    DQNAgent,
    DQNConfig,
    NStepReplay,
    PrioritizedReplayBuffer,
    SumTree,
    UniformReplayBuffer,
    greedy_yellow_policy,
    make_agent,
    make_env,
    random_policy_action,
    run_policy_episodes,
)


class TestPackageExports(unittest.TestCase):
    def test_public_exports(self):
        self.assertEqual(len(ALGORITHMS), 7)
        self.assertIn("rainbow", ALGORITHMS)
        self.assertTrue(issubclass(DQNAgent, object))
        self.assertEqual(DQNConfig().gamma, 0.99)


class TestBananaNavEnv(unittest.TestCase):
    def test_reset_is_seeded_and_observation_contract(self):
        env_a = BananaNavEnv(seed=7)
        env_b = BananaNavEnv(seed=7)
        obs_a = env_a.reset(seed=11)
        obs_b = env_b.reset(seed=11)
        np.testing.assert_allclose(obs_a, obs_b)
        np.testing.assert_allclose(env_a.yellow, env_b.yellow)
        self.assertEqual(obs_a.shape, (37,))
        self.assertEqual(obs_a.dtype, np.float32)
        self.assertTrue(np.isfinite(obs_a).all())
        self.assertEqual(env_a.observation_dim, 37)
        self.assertEqual(env_a.action_dim, 4)

    def test_different_seeds_change_reset(self):
        env = BananaNavEnv(seed=0)
        obs_a = env.reset(seed=1)
        obs_b = env.reset(seed=2)
        self.assertFalse(np.allclose(obs_a, obs_b))

    def test_step_contract_and_truncation(self):
        env = BananaNavEnv(seed=0)
        env.reset(seed=0)
        for step in range(env.max_episode_steps):
            obs, reward, terminated, truncated, info = env.step(0)
            self.assertEqual(obs.shape, (37,))
            self.assertTrue(np.isfinite(obs).all())
            self.assertIsInstance(reward, float)
            self.assertFalse(terminated)
            self.assertEqual(truncated, step == env.max_episode_steps - 1)
            for key in ("yellow", "blue", "score", "steps"):
                self.assertIn(key, info)
            self.assertEqual(info["score"], info["yellow"] - info["blue"])
            self.assertEqual(info["steps"], step + 1)

    def test_action_validation(self):
        env = BananaNavEnv(seed=0)
        with self.assertRaises(ValueError):
            env.step(4)
        with self.assertRaises(ValueError):
            env.step(-1)

    def test_forward_backward_turn_dynamics(self):
        env = BananaNavEnv(seed=0)
        obs, *_ = env.step(1)
        self.assertTrue(np.isfinite(obs).all())
        env.reset(seed=0)
        env.pos = np.zeros(2)
        env.theta = 0.0
        env.yellow = np.empty((0, 2))
        env.blue = np.empty((0, 2))
        env._rng = np.random.default_rng(0)
        env.step(0)
        np.testing.assert_allclose(env.pos, [env.step_size, 0.0], atol=1e-8)
        np.testing.assert_allclose(env.velocity, [1.0, 0.0], atol=1e-8)

        env.pos = np.zeros(2)
        env.theta = 0.0
        env.yellow = np.array([[5.0, 5.0]])
        env.blue = np.array([[-5.0, 5.0]])
        env.step(1)
        np.testing.assert_allclose(env.pos, [-env.step_size, 0.0], atol=1e-8)

        env.pos = np.zeros(2)
        env.theta = 0.0
        env.yellow = np.array([[5.0, 5.0]])
        env.blue = np.array([[-5.0, 5.0]])
        env.step(2)
        self.assertAlmostEqual(env.theta, env.turn_rate)
        env.step(3)
        self.assertAlmostEqual(env.theta, 0.0, places=7)

    def test_velocity_is_reported_in_observation(self):
        env = BananaNavEnv(seed=0)
        env.reset(seed=0)
        obs, *_ = env.step(0)
        np.testing.assert_allclose(obs[:2], env.velocity.astype(np.float32), atol=1e-6)

    def test_world_boundary_clipping(self):
        env = BananaNavEnv(seed=0, n_yellow=1, n_blue=1)
        env.reset(seed=0)
        env.yellow = np.array([[-100.0, -100.0]])
        env.blue = np.array([[-100.0, 100.0]])
        for _ in range(30):
            env.step(0)
        limit = env.half_size - 0.25
        self.assertLessEqual(abs(env.pos[0]), limit + 1e-8)
        self.assertLessEqual(abs(env.pos[1]), limit + 1e-8)

    def test_yellow_collection_gives_positive_reward_and_respawns(self):
        env = BananaNavEnv(seed=0, n_yellow=3, n_blue=3)
        env.reset(seed=0)
        env.pos = np.zeros(2)
        env.theta = 0.0
        env.yellow[0] = np.array([0.2, 0.0])
        env.blue = np.array([[5.0, 5.0], [5.0, -5.0], [-5.0, 5.0]])
        old_yellow = env.yellow.copy()
        _, reward, terminated, truncated, info = env.step(0)
        self.assertAlmostEqual(reward, 1.0)
        self.assertEqual(info["yellow"], 1)
        self.assertEqual(info["blue"], 0)
        self.assertEqual(info["score"], 1)
        self.assertFalse(np.allclose(env.yellow[0], old_yellow[0]))
        self.assertGreaterEqual(np.linalg.norm(env.yellow[0] - env.pos), 1.5)

    def test_blue_collection_gives_negative_reward(self):
        env = BananaNavEnv(seed=0, n_yellow=3, n_blue=3)
        env.reset(seed=0)
        env.pos = np.zeros(2)
        env.theta = 0.0
        env.yellow = np.array([[5.0, 5.0], [5.0, -5.0], [-5.0, 5.0]])
        env.blue[0] = np.array([0.2, 0.0])
        _, reward, _, _, info = env.step(0)
        self.assertAlmostEqual(reward, -1.0)
        self.assertEqual(info["blue"], 1)
        self.assertEqual(info["score"], -1)

    def test_simultaneous_collection_nets_to_zero(self):
        env = BananaNavEnv(seed=0, n_yellow=2, n_blue=2)
        env.reset(seed=0)
        env.pos = np.zeros(2)
        env.theta = 0.0
        env.yellow[0] = np.array([0.2, 0.0])
        env.blue[0] = np.array([0.2, 0.0])
        _, reward, _, _, info = env.step(0)
        self.assertAlmostEqual(reward, 0.0)
        self.assertEqual(info["yellow"], 1)
        self.assertEqual(info["blue"], 1)
        self.assertEqual(info["score"], 0)

    def test_constructor_episode_length_does_not_mutate_class_default(self):
        short = BananaNavEnv(seed=0, max_episode_steps=5)
        normal = BananaNavEnv(seed=1)
        self.assertEqual(short.max_episode_steps, 5)
        self.assertEqual(normal.max_episode_steps, 200)
        self.assertEqual(BananaNavEnv.max_episode_steps, 200)

    def test_observation_sensor_semantics(self):
        env = BananaNavEnv(seed=0, n_yellow=1, n_blue=1, world_size=12.0)
        env.pos = np.array([1.0, 0.0])
        env.theta = 0.0
        env.velocity = np.zeros(2)
        env.yellow = np.array([[2.0, 0.0]])
        env.blue = np.array([[-4.0, 0.0]])
        obs = env._observation()
        # Rays are ordered -90, -60, -30, 0, 30, 60, 90 degrees.
        def ray(index):
            start = 2 + 5 * index
            return obs[start : start + 5]

        center = ray(3)
        left = ray(2)
        right = ray(4)
        self.assertEqual(len(center), 5)
        self.assertGreater(center[0], left[0])
        self.assertGreater(center[0], right[0])
        self.assertGreater(left[0], 0.0)
        self.assertGreater(right[0], 0.0)
        # Target lies to the right of the -30 degree ray => positive side.
        self.assertGreater(left[2], 0.0)
        # Blue banana is behind the agent => not visible in forward rays.
        self.assertEqual(center[1], 0.0)
        # Wall closeness rises near the boundary.
        self.assertGreater(center[4], 0.0)
        env2 = BananaNavEnv(seed=0, n_yellow=1, n_blue=1, world_size=12.0)
        env2.pos = np.zeros(2)
        env2.theta = 0.0
        env2.velocity = np.zeros(2)
        env2.yellow = np.array([[-2.0, 0.0]])
        env2.blue = np.array([[5.0, 5.0]])
        obs2 = env2._observation()
        self.assertEqual(obs2[2 + 5 * 3], 0.0)

    def test_wall_closeness_increases_near_wall(self):
        env = BananaNavEnv(seed=0, n_yellow=0, n_blue=0, world_size=10.0)
        env.pos = np.zeros(2)
        env.theta = 0.0
        env.velocity = np.zeros(2)
        center_obs = env._observation()
        env.pos = np.array([env.half_size - 0.5, 0.0])
        wall_obs = env._observation()
        center_wall = 2 + 5 * 3 + 4
        self.assertGreater(wall_obs[center_wall], center_obs[center_wall])
        self.assertAlmostEqual(center_obs[center_wall], 1.0 - 5.0 / 6.0, places=5)

    def test_make_env_names_and_rejection(self):
        for name in ("banana_nav", "banana", "Banana-Nav", "navigation"):
            self.assertIsInstance(make_env(name, seed=0), BananaNavEnv)
        with self.assertRaises(ValueError):
            make_env("unknown-env")


class TestReferencePolicies(unittest.TestCase):
    def test_random_policy_action_range_and_seed(self):
        env = BananaNavEnv(seed=0)
        rng_a = np.random.default_rng(3)
        rng_b = np.random.default_rng(3)
        actions_a = [random_policy_action(env, rng_a) for _ in range(20)]
        actions_b = [random_policy_action(env, rng_b) for _ in range(20)]
        self.assertEqual(actions_a, actions_b)
        self.assertTrue(all(0 <= a < 4 for a in actions_a))

    def test_greedy_yellow_policy_steers_and_moves(self):
        env = BananaNavEnv(seed=0, n_yellow=1, n_blue=1)
        env.reset(seed=0)
        env.pos = np.zeros(2)
        env.theta = 0.0
        env.yellow = np.array([[3.0, 0.0]])
        env.blue = np.array([[-3.0, -3.0]])
        self.assertEqual(greedy_yellow_policy(env), 0)
        env.yellow = np.array([[0.0, 3.0]])
        self.assertEqual(greedy_yellow_policy(env), 2)  # target to the left
        env.yellow = np.array([[0.0, -3.0]])
        self.assertEqual(greedy_yellow_policy(env), 3)  # target to the right

    def test_greedy_avoid_blue_reacts_to_close_blue(self):
        env = BananaNavEnv(seed=0, n_yellow=1, n_blue=1)
        env.reset(seed=0)
        env.pos = np.zeros(2)
        env.theta = 0.0
        env.yellow = np.array([[4.0, 0.0]])
        env.blue = np.array([[0.5, 0.0]])
        self.assertEqual(greedy_yellow_policy(env, avoid_blue=False), 0)
        # Away from blue is -x; from heading +x the agent must turn around.
        self.assertNotEqual(greedy_yellow_policy(env, avoid_blue=True), 0)

    def test_greedy_with_no_yellow_moves(self):
        env = BananaNavEnv(seed=0, n_yellow=0, n_blue=0)
        self.assertEqual(greedy_yellow_policy(env), 0)

    def test_run_policy_episodes_contract(self):
        for policy in ("random", "greedy_yellow", "greedy_avoid_blue", "zero"):
            result = run_policy_episodes(policy, episodes=3, seed=5)
            self.assertEqual(result["episodes"], 3)
            for key in (
                "return_mean",
                "return_std",
                "return_min",
                "return_max",
                "success_rate",
                "yellow_mean",
                "blue_mean",
            ):
                self.assertIn(key, result)
                self.assertTrue(np.isfinite(result[key]))
            self.assertGreaterEqual(result["success_rate"], 0.0)
            self.assertLessEqual(result["success_rate"], 1.0)

    def test_run_policy_episodes_is_seeded(self):
        a = run_policy_episodes("random", episodes=4, seed=7)
        b = run_policy_episodes("random", episodes=4, seed=7)
        self.assertEqual(a, b)

    def test_greedy_beats_random(self):
        greedy = run_policy_episodes("greedy_yellow", episodes=5, seed=0)
        random = run_policy_episodes("random", episodes=5, seed=0)
        self.assertGreater(greedy["return_mean"], random["return_mean"])

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            run_policy_episodes("softmax", episodes=1, seed=0)


if __name__ == "__main__":
    unittest.main()
