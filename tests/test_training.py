import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from navrl.agents import make_agent
from navrl.envs import make_env
from navrl.training import evaluate_agent, train_agent


def tiny_agent(algo: str = "dqn", seed: int = 0, **overrides):
    defaults = dict(
        hidden_sizes=(16, 16),
        batch_size=16,
        buffer_size=512,
        learning_starts=20,
        epsilon_decay_steps=50,
        target_update_interval=10,
    )
    defaults.update(overrides)
    return make_agent(algo, 37, 4, seed=seed, **defaults)


class TestEvaluate(unittest.TestCase):
    def test_evaluation_contract_and_reproducibility(self):
        agent = tiny_agent("dqn")
        result = evaluate_agent(agent, "banana_nav", episodes=2, seed=10)
        self.assertEqual(result["eval_episodes"], 2)
        for key in (
            "eval_return_mean",
            "eval_return_std",
            "eval_return_min",
            "eval_return_max",
            "eval_success_rate",
            "eval_yellow_mean",
            "eval_blue_mean",
        ):
            self.assertIn(key, result)
            self.assertTrue(np.isfinite(result[key]), key)
        self.assertGreaterEqual(result["eval_success_rate"], 0.0)
        self.assertLessEqual(result["eval_success_rate"], 1.0)
        self.assertLessEqual(result["eval_return_min"], result["eval_return_mean"])
        self.assertGreaterEqual(result["eval_return_max"], result["eval_return_mean"])
        result_again = evaluate_agent(agent, "banana_nav", episodes=2, seed=10)
        self.assertEqual(result, result_again)

    def test_evaluation_restores_training_mode(self):
        agent = tiny_agent("dqn")
        agent.q_network.train()
        evaluate_agent(agent, "banana_nav", episodes=1, seed=1)
        self.assertTrue(agent.q_network.training)
        agent.q_network.eval()
        evaluate_agent(agent, "banana_nav", episodes=1, seed=1)
        self.assertFalse(agent.q_network.training)

    def test_evaluation_for_noisy_agent_is_deterministic(self):
        agent = tiny_agent("noisy_dqn")
        obs = np.zeros(37, dtype=np.float32)
        action_a = agent.act(obs, deterministic=True)
        result_a = evaluate_agent(agent, "banana_nav", episodes=1, seed=4)
        result_b = evaluate_agent(agent, "banana_nav", episodes=1, seed=4)
        self.assertEqual(result_a, result_b)
        self.assertEqual(action_a, agent.act(obs, deterministic=True))

    def test_evaluation_does_not_advance_epsilon(self):
        agent = tiny_agent("dqn")
        agent.env_steps = 7
        evaluate_agent(agent, "banana_nav", episodes=1, seed=0)
        self.assertEqual(agent.env_steps, 7)

    def test_evaluation_env_kwargs(self):
        agent = tiny_agent("dqn")
        result = evaluate_agent(
            agent,
            "banana_nav",
            episodes=1,
            seed=3,
            env_kwargs={"max_episode_steps": 5},
        )
        self.assertTrue(np.isfinite(result["eval_return_mean"]))
        self.assertLessEqual(result["eval_yellow_mean"], 5.0)


class TestTrainAgent(unittest.TestCase):
    def test_training_loop_end_to_end_with_artifacts(self):
        agent = tiny_agent("dqn", seed=0)
        with tempfile.TemporaryDirectory() as tmp:
            result = train_agent(
                agent,
                "banana_nav",
                total_steps=96,
                seed=0,
                warmup_steps=32,
                log_every=24,
                eval_every=48,
                eval_episodes=1,
                env_kwargs={"max_episode_steps": 32},
                out_dir=tmp,
                verbose=False,
            )
            out = Path(tmp)
            self.assertTrue((out / "metrics.json").exists())
            self.assertTrue((out / "checkpoint.pt").exists())
            self.assertTrue((out / "best_policy.pt").exists())
            self.assertTrue((out / "learning_curve.png").exists())
            saved = json.loads((out / "metrics.json").read_text())
        self.assertEqual(result["total_steps"], 96)
        self.assertEqual(saved["total_steps"], 96)
        self.assertEqual(len(agent.buffer), 96)
        self.assertEqual(result["updates"], 96 - 32 + 1)
        self.assertEqual(result["updates"], saved["updates"])
        self.assertEqual(len(result["episode_returns"]), result["episodes"])
        self.assertTrue(any("loss_mean" in record for record in result["history"]))
        self.assertTrue(result["history"])
        self.assertEqual(result["eval_history"][0]["step"], 0)
        self.assertEqual(result["eval_history"][-1]["step"], 96)
        self.assertEqual(result["final_eval"], result["eval_history"][-1])
        self.assertIn("eval_return_mean", result["final_eval"])
        self.assertTrue(np.isfinite(result["final_eval"]["eval_return_mean"]))
        self.assertGreaterEqual(result["recent_return_mean"], -200.0)
        self.assertEqual(result["config"]["hidden_sizes"], (16, 16))
        self.assertEqual(saved["config"]["hidden_sizes"], [16, 16])

    def test_warmup_and_update_every_control_update_count(self):
        agent_a = tiny_agent("dqn", seed=0)
        result_a = train_agent(
            agent_a,
            total_steps=64,
            seed=0,
            warmup_steps=32,
            update_every=1,
            log_every=0,
            eval_every=0,
            verbose=False,
        )
        agent_b = tiny_agent("dqn", seed=0)
        result_b = train_agent(
            agent_b,
            total_steps=64,
            seed=0,
            warmup_steps=32,
            update_every=2,
            log_every=0,
            eval_every=0,
            verbose=False,
        )
        # Updates start at step >= warmup: 32..64 every step => 33; every second => 17.
        self.assertEqual(result_a["updates"], 33)
        self.assertEqual(result_b["updates"], 17)
        self.assertEqual(len(agent_a.buffer), 64)
        self.assertEqual(len(agent_b.buffer), 64)

    def test_warmup_never_below_batch_size(self):
        agent = tiny_agent("dqn", batch_size=32, seed=0)
        result = train_agent(
            agent,
            total_steps=48,
            seed=0,
            warmup_steps=4,
            log_every=0,
            eval_every=0,
            verbose=False,
        )
        # Updates start at step 32: steps 32..48 inclusive = 17 updates.
        self.assertEqual(result["updates"], 17)

    def test_episode_returns_collected_and_reset(self):
        agent = tiny_agent("dqn", seed=0)
        result = train_agent(
            agent,
            "banana_nav",
            total_steps=450,
            seed=1,
            warmup_steps=32,
            log_every=0,
            eval_every=0,
            env_kwargs={"max_episode_steps": 200},
            verbose=False,
        )
        self.assertGreaterEqual(result["episodes"], 2)
        self.assertEqual(len(result["episode_returns"]), result["episodes"])
        self.assertTrue(all(np.isfinite(r) for r in result["episode_returns"]))
        self.assertLessEqual(result["episode_returns"][0], 200.0)
        self.assertGreaterEqual(result["episode_returns"][0], -200.0)

    def test_rainbow_end_to_end_with_nstep_flush(self):
        agent = tiny_agent("rainbow", seed=2)
        result = train_agent(
            agent,
            "banana_nav",
            total_steps=220,
            seed=2,
            warmup_steps=32,
            log_every=0,
            eval_every=110,
            eval_episodes=1,
            env_kwargs={"max_episode_steps": 100},
            verbose=False,
        )
        self.assertEqual(result["total_steps"], 220)
        self.assertGreater(result["updates"], 0)
        self.assertGreaterEqual(result["episodes"], 2)
        self.assertTrue(np.isfinite(result["final_eval"]["eval_return_mean"]))
        from navrl.buffers import NStepReplay

        self.assertIsInstance(agent.replay, NStepReplay)
        # Two flushed 100-step episodes plus 18 emitted 3-step windows.
        self.assertEqual(len(agent.buffer), 218)

    def test_early_stopping_on_rolling_score(self):
        agent = tiny_agent("dqn", seed=0)
        result = train_agent(
            agent,
            "banana_nav",
            total_steps=500,
            seed=0,
            warmup_steps=32,
            log_every=0,
            eval_every=0,
            stop_score=-100.0,
            stop_window=1,
            env_kwargs={"max_episode_steps": 5},
            verbose=False,
        )
        self.assertEqual(result["total_steps"], 5)
        self.assertEqual(result["episodes"], 1)
        self.assertEqual(result["updates"], 0)

    def test_training_is_seeded(self):
        def run():
            agent = tiny_agent("dqn", seed=5)
            return train_agent(
                agent,
                total_steps=80,
                seed=5,
                warmup_steps=32,
                log_every=40,
                eval_every=40,
                eval_episodes=1,
                verbose=False,
            )

        result_a = run()
        result_b = run()
        self.assertEqual(result_a["episode_returns"], result_b["episode_returns"])
        self.assertEqual(result_a["final_eval"], result_b["final_eval"])
        self.assertEqual(result_a["updates"], result_b["updates"])

    def test_final_eval_appended_when_not_on_schedule(self):
        agent = tiny_agent("dqn", seed=0)
        result = train_agent(
            agent,
            total_steps=50,
            seed=0,
            warmup_steps=32,
            log_every=0,
            eval_every=20,
            eval_episodes=1,
            verbose=False,
        )
        steps = [record["step"] for record in result["eval_history"]]
        self.assertEqual(steps, [0, 20, 40, 50])
        self.assertEqual(result["final_eval"]["step"], 50)

    def test_invalid_arguments(self):
        agent = tiny_agent("dqn")
        with self.assertRaises(ValueError):
            train_agent(agent, total_steps=0)
        with self.assertRaises(ValueError):
            train_agent(agent, total_steps=10, update_every=0)

    def test_no_save_mode_writes_nothing(self):
        agent = tiny_agent("dqn")
        with tempfile.TemporaryDirectory() as tmp:
            result = train_agent(
                agent,
                total_steps=48,
                seed=0,
                warmup_steps=32,
                log_every=0,
                eval_every=0,
                out_dir=None,
                verbose=False,
            )
            self.assertEqual(list(Path(tmp).iterdir()), [])
        self.assertTrue(np.isfinite(result["final_eval"]["eval_return_mean"]))


if __name__ == "__main__":
    unittest.main()
