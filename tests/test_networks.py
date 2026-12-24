import unittest

import torch

from navrl.networks import (
    NoisyLinear,
    QNetwork,
    categorical_q_values,
    distributional_support,
    gather_action_probs,
    project_distribution,
)


class TestNoisyLinear(unittest.TestCase):
    def test_shapes_and_noise_changes_output(self):
        torch.manual_seed(0)
        layer = NoisyLinear(4, 3)
        x = torch.randn(2, 4)
        out_a = layer(x)
        layer.reset_noise()
        out_b = layer(x)
        self.assertEqual(out_a.shape, (2, 3))
        self.assertFalse(torch.allclose(out_a, out_b))

    def test_disabling_noise_is_deterministic(self):
        torch.manual_seed(0)
        layer = NoisyLinear(4, 3)
        layer.set_noise_enabled(False)
        x = torch.randn(2, 4)
        layer.reset_noise()
        out_a = layer(x)
        layer.reset_noise()
        out_b = layer(x)
        torch.testing.assert_close(out_a, out_b)
        expected = torch.nn.functional.linear(x, layer.weight_mu, layer.bias_mu)
        torch.testing.assert_close(out_a, expected)

    def test_extra_repr(self):
        layer = NoisyLinear(4, 3)
        text = layer.extra_repr()
        self.assertIn("in_features=4", text)
        self.assertIn("out_features=3", text)
        self.assertIn("noisy=True", text)


class TestQNetwork(unittest.TestCase):
    def test_vanilla_output_shape(self):
        net = QNetwork(obs_dim=5, action_dim=4, hidden_sizes=(16, 8))
        out = net(torch.randn(3, 5))
        self.assertEqual(tuple(out.shape), (3, 4))
        self.assertTrue(torch.isfinite(out).all())

    def test_dueling_output_shape_and_relation(self):
        net = QNetwork(obs_dim=5, action_dim=4, hidden_sizes=(16,), dueling=True)
        x = torch.randn(3, 5)
        out = net(x)
        self.assertEqual(tuple(out.shape), (3, 4))
        features = net.trunk(x)
        value = net.value_stream(features)
        advantage = net.advantage_stream(features)
        expected = value + advantage - advantage.mean(dim=1, keepdim=True)
        torch.testing.assert_close(out, expected)

    def test_distributional_output_shape(self):
        net = QNetwork(obs_dim=5, action_dim=4, hidden_sizes=(16,), atoms=51)
        out = net(torch.randn(3, 5))
        self.assertEqual(tuple(out.shape), (3, 4, 51))

    def test_dueling_distributional_output_shape(self):
        net = QNetwork(obs_dim=5, action_dim=4, hidden_sizes=(16,), dueling=True, atoms=21)
        out = net(torch.randn(2, 5))
        self.assertEqual(tuple(out.shape), (2, 4, 21))

    def test_noisy_network_flags_and_reset(self):
        torch.manual_seed(0)
        net = QNetwork(obs_dim=5, action_dim=4, hidden_sizes=(16,), noisy=True)
        self.assertTrue(net.has_noisy_layers)
        x = torch.randn(2, 5)
        out_a = net(x)
        net.reset_noise()
        out_b = net(x)
        self.assertFalse(torch.allclose(out_a, out_b))
        net.set_noise_enabled(False)
        out_c = net(x)
        net.reset_noise()
        out_d = net(x)
        torch.testing.assert_close(out_c, out_d)

    def test_plain_network_has_no_noisy_layers(self):
        net = QNetwork(obs_dim=5, action_dim=4)
        self.assertFalse(net.has_noisy_layers)
        net.set_noise_enabled(False)
        net.reset_noise()

    def test_invalid_architecture_and_activation(self):
        with self.assertRaises(ValueError):
            QNetwork(obs_dim=5, action_dim=4, hidden_sizes=())
        with self.assertRaises(ValueError):
            QNetwork(obs_dim=5, action_dim=4, hidden_sizes=(8,), activation="swish")

    def test_supported_activations_and_dropout(self):
        x = torch.randn(4, 5)
        for activation in ("relu", "tanh", "elu"):
            net = QNetwork(obs_dim=5, action_dim=4, hidden_sizes=(8,), activation=activation)
            out = net(x)
            self.assertEqual(tuple(out.shape), (4, 4))
        net = QNetwork(obs_dim=5, action_dim=4, hidden_sizes=(8,), dropout=0.5)
        net.train()
        torch.manual_seed(0)
        a = net(x)
        torch.manual_seed(1)
        b = net(x)
        self.assertFalse(torch.allclose(a, b))
        net.eval()
        c = net(x)
        d = net(x)
        torch.testing.assert_close(c, d)


class TestC51Helpers(unittest.TestCase):
    def test_support_is_linspace(self):
        support = distributional_support(-10.0, 10.0, 5, "cpu")
        torch.testing.assert_close(support, torch.tensor([-10.0, -5.0, 0.0, 5.0, 10.0]))

    def test_categorical_q_values_expected_value(self):
        support = torch.tensor([0.0, 1.0, 2.0])
        logits = torch.tensor([[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]])
        q = categorical_q_values(logits, support)
        self.assertEqual(tuple(q.shape), (1, 2))
        self.assertAlmostEqual(float(q[0, 0]), 1.0, places=5)
        self.assertGreater(float(q[0, 1]), 0.0)
        self.assertLess(float(q[0, 1]), 0.01)

    def test_project_distribution_conserves_mass_and_done_handling(self):
        support = torch.tensor([0.0, 1.0, 2.0, 3.0])
        probs = torch.tensor([[0.25, 0.25, 0.25, 0.25]])
        rewards = torch.tensor([[1.0]])
        dones = torch.tensor([[0.0]])
        projected = project_distribution(probs, rewards, dones, discount=0.5, support=support)
        self.assertEqual(tuple(projected.shape), (1, 4))
        self.assertAlmostEqual(float(projected.sum()), 1.0, places=6)
        # done case: mass only at the reward (1.0 exactly on a support point)
        terminated = project_distribution(probs, rewards, torch.ones(1, 1), 0.5, support)
        self.assertAlmostEqual(float(terminated[0, 1]), 1.0, places=6)
        self.assertAlmostEqual(float(terminated.sum()), 1.0, places=6)

    def test_project_distribution_bilinear_split(self):
        support = torch.tensor([0.0, 1.0, 2.0, 3.0])
        probs = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        # reward=0.5, done=1 -> split 50/50 between support 0 and 1
        projected = project_distribution(probs, torch.tensor([[0.5]]), torch.ones(1, 1), 0.9, support)
        self.assertAlmostEqual(float(projected[0, 0]), 0.5, places=6)
        self.assertAlmostEqual(float(projected[0, 1]), 0.5, places=6)

    def test_project_distribution_clamps_outside_support(self):
        support = torch.tensor([0.0, 1.0])
        probs = torch.tensor([[0.0, 1.0]])
        low = project_distribution(probs, torch.tensor([[-50.0]]), torch.ones(1, 1), 0.5, support)
        high = project_distribution(probs, torch.tensor([[50.0]]), torch.ones(1, 1), 0.5, support)
        self.assertAlmostEqual(float(low[0, 0]), 1.0, places=6)
        self.assertAlmostEqual(float(high[0, 1]), 1.0, places=6)

    def test_gather_action_probs_shapes(self):
        values = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)
        actions = torch.tensor([0, 2])
        selected = gather_action_probs(values, actions)
        self.assertEqual(tuple(selected.shape), (2, 4))
        torch.testing.assert_close(selected[0], values[0, 0])
        torch.testing.assert_close(selected[1], values[1, 2])

        q_values = torch.arange(2 * 3, dtype=torch.float32).reshape(2, 3)
        selected_q = gather_action_probs(q_values, torch.tensor([1, 2]))
        self.assertEqual(tuple(selected_q.shape), (2,))
        torch.testing.assert_close(selected_q, torch.tensor([1.0, 5.0]))


if __name__ == "__main__":
    unittest.main()
