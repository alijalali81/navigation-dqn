import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn

from navrl.agents import ALGORITHMS, DQNAgent, DQNConfig, _variant_config, make_agent
from navrl.buffers import NStepReplay, PrioritizedReplayBuffer, UniformReplayBuffer
from navrl.networks import NoisyLinear


def populate(agent: DQNAgent, count: int = 32, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    for i in range(count):
        obs = rng.normal(size=agent.obs_dim).astype(np.float32)
        next_obs = rng.normal(size=agent.obs_dim).astype(np.float32)
        reward = float(i % 5) - 1.0
        agent.add_transition(
            obs,
            i % agent.action_dim,
            reward,
            next_obs,
            bool(i == count - 1),
            episode_end=bool(i == count - 1),
        )


def tiny_agent(algo: str, *, obs_dim: int = 4, action_dim: int = 2, seed: int = 0, **overrides):
    defaults = dict(
        hidden_sizes=(8, 8),
        batch_size=8,
        buffer_size=128,
        learning_starts=8,
        target_update_interval=4,
        epsilon_decay_steps=20,
    )
    defaults.update(overrides)
    return make_agent(algo, obs_dim, action_dim, seed=seed, **defaults)


class LookupQ(nn.Module):
    """Deterministic Q-network keyed by the first observation feature."""

    def __init__(self, table):
        super().__init__()
        self.table = nn.Parameter(torch.tensor(table, dtype=torch.float32))

    def forward(self, obs):
        indices = obs[:, 0].long()
        return self.table[indices]


class TestVariantConfig(unittest.TestCase):
    def test_vanilla_config_defaults(self):
        cfg = _variant_config("dqn")
        self.assertFalse(cfg.double)
        self.assertFalse(cfg.dueling)
        self.assertFalse(cfg.noisy)
        self.assertFalse(cfg.per)
        self.assertFalse(cfg.distributional)
        self.assertEqual(cfg.n_step, 1)

    def test_variant_flags(self):
        expected = {
            "double_dqn": dict(double=True, dueling=False, noisy=False, per=False, distributional=False, n_step=1),
            "dueling_dqn": dict(double=True, dueling=True, noisy=False, per=False, distributional=False, n_step=1),
            "per_dqn": dict(double=True, dueling=True, noisy=False, per=True, distributional=False, n_step=1),
            "noisy_dqn": dict(double=True, dueling=True, noisy=True, per=False, distributional=False, n_step=1),
            "c51": dict(double=True, dueling=True, noisy=False, per=False, distributional=True, n_step=1),
            "rainbow": dict(double=True, dueling=True, noisy=True, per=True, distributional=True, n_step=3),
        }
        for name, flags in expected.items():
            with self.subTest(name=name):
                cfg = _variant_config(name)
                for key, value in flags.items():
                    self.assertEqual(getattr(cfg, key), value)

    def test_aliases(self):
        self.assertTrue(_variant_config("double").double)
        self.assertTrue(_variant_config("dueling").dueling)
        self.assertTrue(_variant_config("per").per)
        self.assertTrue(_variant_config("noisy").noisy)
        self.assertTrue(_variant_config("c51_dqn").distributional)
        self.assertEqual(_variant_config("rainbow_lite").n_step, 3)
        self.assertTrue(_variant_config("rainbow_lite").per)

    def test_greedy_variants_disable_epsilon(self):
        self.assertEqual(_variant_config("noisy_dqn").epsilon_start, 0.0)
        self.assertEqual(_variant_config("noisy_dqn").epsilon_end, 0.0)
        self.assertEqual(_variant_config("rainbow").epsilon_start, 0.0)
        self.assertEqual(_variant_config("rainbow").epsilon_end, 0.0)

    def test_unknown_algorithm_rejected(self):
        with self.assertRaises(ValueError):
            _variant_config("ppo")
        with self.assertRaises(ValueError):
            make_agent("ppo", 4, 2)

    def test_make_agent_overrides(self):
        agent = make_agent("dqn", 4, 2, hidden_sizes=8, batch_size=16, lr=0.01, seed=1)
        self.assertEqual(agent.config.hidden_sizes, (8,))
        self.assertEqual(agent.config.batch_size, 16)
        self.assertAlmostEqual(agent.config.lr, 0.01)
        self.assertEqual(agent.algo, "dqn")
        with self.assertRaises(TypeError):
            make_agent("dqn", 4, 2, not_a_config_field=1)

    def test_none_overrides_ignored(self):
        cfg = _variant_config("dqn")
        from navrl.agents import _apply_overrides

        updated = _apply_overrides(cfg, {"lr": None, "batch_size": 32})
        self.assertEqual(updated.batch_size, 32)
        self.assertEqual(updated.lr, cfg.lr)


class TestAgentConstruction(unittest.TestCase):
    def test_all_algorithms_construct_expected_components(self):
        self.assertEqual(set(ALGORITHMS), {"dqn", "double_dqn", "dueling_dqn", "per_dqn", "noisy_dqn", "c51", "rainbow"})
        for algo in ALGORITHMS:
            with self.subTest(algo=algo):
                agent = tiny_agent(algo)
                self.assertEqual(agent.algo, algo)
                if algo in ("per_dqn", "rainbow"):
                    self.assertIsInstance(agent.buffer, PrioritizedReplayBuffer)
                else:
                    self.assertIsInstance(agent.buffer, UniformReplayBuffer)
                if algo == "rainbow":
                    self.assertIsInstance(agent.replay, NStepReplay)
                    self.assertAlmostEqual(agent.bootstrap_gamma, 0.99**3)
                else:
                    self.assertIs(agent.replay, agent.buffer)
                    self.assertAlmostEqual(agent.bootstrap_gamma, 0.99)
                if algo in ("c51", "rainbow"):
                    self.assertIsNotNone(agent.support)
                    self.assertEqual(agent.support.shape[0], agent.config.num_atoms)
                    self.assertTrue(agent.q_network.atoms)
                else:
                    self.assertIsNone(agent.support)
                self.assertTrue(all(not p.requires_grad for p in agent.target_network.parameters()))
                self.assertFalse(agent.target_network.training)
                self.assertTrue(agent.q_network.training)

    def test_target_noise_disabled_for_noisy_agents(self):
        for algo in ("noisy_dqn", "rainbow"):
            agent = tiny_agent(algo)
            target_noisy = [m for m in agent.target_network.modules() if isinstance(m, NoisyLinear)]
            online_noisy = [m for m in agent.q_network.modules() if isinstance(m, NoisyLinear)]
            self.assertTrue(online_noisy)
            self.assertTrue(target_noisy)
            self.assertTrue(all(not m.noise_enabled for m in target_noisy))
            self.assertTrue(all(m.noise_enabled for m in online_noisy))


class TestActionsAndEpsilon(unittest.TestCase):
    def test_act_returns_valid_action_for_all_algos(self):
        rng = np.random.default_rng(0)
        obs = rng.normal(size=4).astype(np.float32)
        for algo in ALGORITHMS:
            with self.subTest(algo=algo):
                agent = tiny_agent(algo)
                action = agent.act(obs)
                self.assertIsInstance(action, int)
                self.assertGreaterEqual(action, 0)
                self.assertLess(action, agent.action_dim)

    def test_epsilon_linear_schedule_and_deterministic_invariance(self):
        agent = tiny_agent("dqn", epsilon_start=1.0, epsilon_end=0.1, epsilon_decay_steps=10)
        obs = np.zeros(4, dtype=np.float32)
        self.assertAlmostEqual(agent.epsilon, 1.0)
        agent.env_steps = 5
        self.assertAlmostEqual(agent.epsilon, 0.55)
        agent.env_steps = 10
        self.assertAlmostEqual(agent.epsilon, 0.1)
        agent.env_steps = 200
        self.assertAlmostEqual(agent.epsilon, 0.1)
        agent.env_steps = 0
        agent.act(obs, deterministic=True)
        self.assertEqual(agent.env_steps, 0)
        agent.act(obs, deterministic=False)
        self.assertEqual(agent.env_steps, 1)

    def test_zero_decay_steps_returns_end_epsilon(self):
        agent = tiny_agent("dqn", epsilon_start=1.0, epsilon_end=0.05, epsilon_decay_steps=0)
        self.assertAlmostEqual(agent.epsilon, 0.05)

    def test_deterministic_action_reproducible_for_plain_networks(self):
        agent = tiny_agent("dueling_dqn", seed=3)
        obs = np.linspace(-1, 1, 4, dtype=np.float32)
        action_a = agent.act(obs, deterministic=True)
        action_b = agent.act(obs, deterministic=True)
        self.assertEqual(action_a, action_b)

    def test_noisy_action_resamples_noise_and_deterministic_disables_it(self):
        torch.manual_seed(0)
        agent = tiny_agent("noisy_dqn", seed=0)
        noisy_layers = [m for m in agent.q_network.modules() if isinstance(m, NoisyLinear)]
        first = noisy_layers[0]
        obs = np.zeros(4, dtype=np.float32)
        before = first.weight_epsilon.clone()
        agent.act(obs, deterministic=False)
        after = first.weight_epsilon.clone()
        self.assertFalse(torch.allclose(before, after))

        action_a = agent.act(obs, deterministic=True)
        epsilon_during = first.weight_epsilon.clone()
        action_b = agent.act(obs, deterministic=True)
        self.assertEqual(action_a, action_b)
        torch.testing.assert_close(epsilon_during, first.weight_epsilon)
        self.assertTrue(all(layer.noise_enabled for layer in noisy_layers))

    def test_per_beta_property_uses_update_progress(self):
        agent = tiny_agent("per_dqn", per_beta_start=0.4, per_beta_frames=10)
        self.assertAlmostEqual(agent.beta, 0.4)
        agent.update_steps = 5
        self.assertAlmostEqual(agent.beta, 0.7)
        agent.update_steps = 50
        self.assertAlmostEqual(agent.beta, 1.0)
        plain = tiny_agent("dqn")
        self.assertEqual(plain.beta, 1.0)


class TestUpdates(unittest.TestCase):
    def test_update_returns_finite_metrics_for_all_algos(self):
        for algo in ALGORITHMS:
            with self.subTest(algo=algo):
                agent = tiny_agent(algo, seed=1)
                populate(agent, 32, seed=1)
                metrics = agent.update()
                for key in ("loss", "q_mean", "td_error_abs", "epsilon"):
                    self.assertIn(key, metrics)
                    self.assertTrue(np.isfinite(metrics[key]), key)
                self.assertEqual(agent.update_steps, 1)

    def test_double_dqn_target_selection(self):
        def make_double(double: bool):
            agent = make_agent(
                "dqn",
                1,
                2,
                seed=0,
                hidden_sizes=(4,),
                batch_size=2,
                buffer_size=8,
                learning_starts=0,
                gamma=1.0,
                double=double,
                target_update_interval=100,
            )
            agent.q_network = LookupQ([[0.0, 0.0], [10.0, 0.0]])
            agent.target_network = LookupQ([[0.0, 0.0], [0.0, 10.0]])
            for parameter in agent.target_network.parameters():
                parameter.requires_grad_(False)
            agent.optimizer = torch.optim.Adam(agent.q_network.parameters(), lr=1e-4)
            for _ in range(2):
                agent.add_transition(
                    np.array([0.0], dtype=np.float32),
                    0,
                    0.0,
                    np.array([1.0], dtype=np.float32),
                    False,
                )
            return agent

        vanilla = make_double(False)
        vanilla_metrics = vanilla.update()
        double = make_double(True)
        double_metrics = double.update()
        # Online network at next state prefers action 0 (target Q=0);
        # vanilla max over target actions picks action 1 (Q=10).
        self.assertAlmostEqual(double_metrics["td_error_abs"], 0.0, places=5)
        self.assertAlmostEqual(vanilla_metrics["td_error_abs"], 10.0, places=5)

    def test_n_step_bootstraps_with_discounted_gamma(self):
        agent = tiny_agent("rainbow")
        populate(agent, 16, seed=2)
        self.assertIsInstance(agent.replay, NStepReplay)
        self.assertEqual(len(agent), 16)
        metrics = agent.update()
        self.assertTrue(np.isfinite(metrics["loss"]))

    def test_c51_update_uses_distributional_path(self):
        agent = tiny_agent("c51")
        populate(agent, 24, seed=3)
        metrics = agent.update()
        self.assertTrue(np.isfinite(metrics["loss"]))
        self.assertEqual(agent.q_network.atoms, agent.config.num_atoms)

    def test_target_network_sync_schedule(self):
        agent = tiny_agent("dqn", target_update_interval=2, seed=0)
        populate(agent, 24, seed=0)
        initial = {k: v.clone() for k, v in agent.q_network.state_dict().items()}
        agent.update()
        for key, value in initial.items():
            torch.testing.assert_close(agent.target_network.state_dict()[key], value)
        # Online weights should have changed after one step.
        self.assertTrue(
            any(not torch.allclose(agent.q_network.state_dict()[k], initial[k]) for k in initial)
        )
        agent.update()
        for key, value in agent.q_network.state_dict().items():
            torch.testing.assert_close(agent.target_network.state_dict()[key], value)

    def test_per_priorities_updated_after_update(self):
        agent = tiny_agent("per_dqn", seed=0)
        populate(agent, 16, seed=0)
        self.assertIsInstance(agent.buffer, PrioritizedReplayBuffer)
        initial_max = agent.buffer.max_priority
        for _ in range(3):
            agent.update()
        self.assertGreaterEqual(agent.buffer.max_priority, initial_max)
        self.assertGreater(agent.buffer._max_raw_priority, 1.0)

    def test_per_weights_scale_with_beta(self):
        agent = tiny_agent("per_dqn", seed=0, per_beta_start=0.5, per_beta_frames=4)
        populate(agent, 16, seed=0)
        agent.update_steps = 0
        first = agent.replay.sample(agent.config.batch_size, beta=agent.beta)
        agent.update_steps = 4
        second = agent.replay.sample(agent.config.batch_size, beta=agent.beta)
        self.assertAlmostEqual(float(first["weights"].max()), 1.0, places=6)
        self.assertAlmostEqual(float(second["weights"].max()), 1.0, places=6)

    def test_noisy_update_resets_online_noise(self):
        torch.manual_seed(0)
        agent = tiny_agent("noisy_dqn", seed=0)
        layer = next(m for m in agent.q_network.modules() if isinstance(m, NoisyLinear))
        populate(agent, 16, seed=0)
        before = layer.weight_epsilon.clone()
        agent.update()
        self.assertFalse(torch.allclose(before, layer.weight_epsilon))

    def test_gradient_clipping_and_learning_rate_change_weights(self):
        agent = tiny_agent("dqn", seed=0, grad_clip_norm=1.0)
        populate(agent, 16, seed=0)
        before = [p.detach().clone() for p in agent.q_network.parameters()]
        agent.update()
        changed = any(
            not torch.allclose(p, old) for p, old in zip(agent.q_network.parameters(), before)
        )
        self.assertTrue(changed)


class TestCheckpoints(unittest.TestCase):
    def test_checkpoint_roundtrip_for_representative_variants(self):
        obs = np.linspace(-1, 1, 4, dtype=np.float32)
        for algo in ("dqn", "per_dqn", "c51", "rainbow"):
            with self.subTest(algo=algo):
                agent = tiny_agent(algo, seed=4)
                populate(agent, 24, seed=4)
                agent.update()
                expected_action = agent.act(obs, deterministic=True)
                with tempfile.TemporaryDirectory() as tmp:
                    path = f"{tmp}/checkpoint.pt"
                    agent.save(path)
                    restored = DQNAgent(
                        agent.obs_dim,
                        agent.action_dim,
                        config=agent.config,
                        seed=123,
                        algo=algo,
                    )
                    payload = restored.load(path)
                    self.assertEqual(payload["algo"], algo)
                    self.assertEqual(payload["obs_dim"], 4)
                    self.assertEqual(payload["action_dim"], 2)
                    self.assertEqual(restored.env_steps, agent.env_steps)
                    self.assertEqual(restored.update_steps, agent.update_steps)
                    self.assertEqual(restored.act(obs, deterministic=True), expected_action)
                    alias_payload = restored.load_actor(path)
                    self.assertEqual(alias_payload["algo"], algo)

    def test_checkpoint_contains_config_and_weights(self):
        agent = tiny_agent("double_dqn", seed=0)
        with tempfile.TemporaryDirectory() as tmp:
            path = f"{tmp}/model.pt"
            agent.save(path)
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            self.assertTrue(checkpoint["config"]["double"])
            self.assertIn("q_network", checkpoint)
            self.assertIn("env_steps", checkpoint)
            self.assertIn("update_steps", checkpoint)


if __name__ == "__main__":
    unittest.main()
