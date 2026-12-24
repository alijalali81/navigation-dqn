import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import benchmark
from scripts.plot_results import plot_benchmark_curves, plot_benchmark_summary


def tiny_run(algo: str, seed: int, final_mean: float, **extra) -> dict:
    final_eval = {
        "step": 100,
        "eval_return_mean": final_mean,
        "eval_return_std": 1.0,
        "eval_success_rate": extra.pop("success", 0.5),
        "eval_yellow_mean": extra.pop("yellow", 10.0),
        "eval_blue_mean": extra.pop("blue", 1.0),
        "eval_episodes": 2,
    }
    run = {
        "algo": algo,
        "env": "banana_nav",
        "seed": seed,
        "total_steps": 100,
        "updates": 90,
        "episodes": 4,
        "wall_time_s": extra.pop("wall_time_s", 12.0),
        "final_eval": final_eval,
        "eval_history": [
            {"step": 0, "eval_return_mean": 1.0},
            {"step": 50, "eval_return_mean": final_mean / 2.0},
            {"step": 100, "eval_return_mean": final_mean},
        ],
        "episode_returns": [1.0, 2.0, 3.0, 4.0],
        "history": [],
    }
    run.update(extra)
    return run


class TestBenchmarkHelpers(unittest.TestCase):
    def test_evaluate_baselines(self):
        result = benchmark.evaluate_baselines("banana_nav", episodes=2, seed=100)
        self.assertEqual(set(result), {"random", "greedy_yellow", "greedy_avoid_blue"})
        for policy in result.values():
            self.assertEqual(policy["episodes"], 2)
            for key in ("return_mean", "return_std", "success_rate", "yellow_mean", "blue_mean"):
                self.assertIn(key, policy)

    def test_summarize_groups_seeds(self):
        runs = [
            tiny_run("dqn", 0, 10.0, wall_time_s=8.0, yellow=9.0, blue=1.0, success=0.5),
            tiny_run("dqn", 1, 14.0, wall_time_s=10.0, yellow=11.0, blue=0.0, success=1.0),
            tiny_run("rainbow", 0, 20.0, wall_time_s=20.0, yellow=21.0, blue=1.0, success=1.0),
        ]
        summary = benchmark.summarize(runs)
        self.assertEqual(len(summary), 2)
        dqn = next(row for row in summary if row["algo"] == "dqn")
        self.assertEqual(dqn["n"], 2)
        self.assertEqual(dqn["seeds"], [0, 1])
        self.assertAlmostEqual(dqn["eval_mean"], 12.0)
        self.assertAlmostEqual(dqn["eval_std"], 2.0)
        self.assertAlmostEqual(dqn["eval_min"], 10.0)
        self.assertAlmostEqual(dqn["eval_max"], 14.0)
        self.assertAlmostEqual(dqn["success_rate_mean"], 0.75)
        self.assertAlmostEqual(dqn["yellow_mean"], 10.0)
        self.assertAlmostEqual(dqn["blue_mean"], 0.5)
        self.assertAlmostEqual(dqn["wall_time_mean_s"], 9.0)
        self.assertAlmostEqual(dqn["updates_mean"], 90.0)
        self.assertAlmostEqual(dqn["episodes_mean"], 4.0)
        rainbow = next(row for row in summary if row["algo"] == "rainbow")
        self.assertAlmostEqual(rainbow["eval_mean"], 20.0)
        self.assertAlmostEqual(rainbow["eval_std"], 0.0)

    def test_write_markdown(self):
        runs = [tiny_run("dqn", 0, 12.0), tiny_run("rainbow", 0, 21.0)]
        baselines = {"banana_nav": benchmark.evaluate_baselines("banana_nav", episodes=2, seed=100)}
        payload = {
            "config": {
                "algos": ["dqn", "rainbow"],
                "envs": ["banana_nav"],
                "seeds": [0],
                "steps": 100,
                "warmup_steps": 10,
                "eval_every": 50,
                "eval_episodes": 2,
                "hidden": 16,
                "batch_size": 8,
                "lr": 0.0005,
                "buffer_size": 100,
                "epsilon_decay_steps": 50,
                "update_every": 1,
            },
            "baselines": baselines,
            "summary": benchmark.summarize(runs),
            "runs": runs,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "RESULTS.md"
            benchmark.write_markdown(payload, path)
            text = path.read_text()
        self.assertIn("# Value-based navigation benchmark results", text)
        self.assertIn("| dqn | 12.00 ± 0.00 | 0.50 |", text)
        self.assertIn("| rainbow | 21.00 ± 0.00 |", text)
        self.assertIn("random", text)
        self.assertIn("greedy_yellow", text)
        self.assertIn("learning_curves.png", text)

    def test_parse_args_defaults(self):
        with mock.patch("sys.argv", ["benchmark.py"]):
            args = benchmark.parse_args()
        self.assertEqual(args.algos, list(benchmark.DEFAULT_ALGOS))
        self.assertEqual(len(args.algos), 7)
        self.assertEqual(args.envs, ["banana_nav"])
        self.assertEqual(args.seeds, [0, 1, 2])
        self.assertEqual(args.steps, 20_000)
        self.assertEqual(args.workers, 1)
        self.assertEqual(args.out_dir, Path("benchmarks"))

    def test_run_one_worker_contract(self):
        job = {
            "algo": "dqn",
            "env": "banana_nav",
            "seed": 0,
            "steps": 32,
            "warmup_steps": 8,
            "eval_every": 16,
            "eval_episodes": 1,
            "hidden": 8,
            "batch_size": 8,
            "lr": 0.001,
            "buffer_size": 128,
            "epsilon_decay_steps": 32,
            "update_every": 1,
        }
        result = benchmark._run_one(job)
        self.assertEqual(result["algo"], "dqn")
        self.assertEqual(result["seed"], 0)
        self.assertEqual(result["hidden"], 8)
        self.assertEqual(result["device"], "cpu")
        self.assertEqual(result["total_steps"], 32)
        self.assertGreater(result["updates"], 0)
        self.assertIn("eval_return_mean", result["final_eval"])
        self.assertEqual(result["eval_history"][0]["step"], 0)


class TestBenchmarkPlots(unittest.TestCase):
    def test_plot_curves_and_summary(self):
        runs = [
            tiny_run("dqn", 0, 10.0),
            tiny_run("dqn", 1, 14.0),
            tiny_run("rainbow", 0, 20.0),
            tiny_run("rainbow", 1, 24.0),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            curves = Path(tmp) / "curves.png"
            summary = Path(tmp) / "summary.png"
            plot_benchmark_curves(runs, curves)
            plot_benchmark_summary(runs, summary)
            self.assertTrue(curves.exists())
            self.assertTrue(summary.exists())
            self.assertGreater(curves.stat().st_size, 1000)
            self.assertGreater(summary.stat().st_size, 1000)


class TestBenchmarkMain(unittest.TestCase):
    def test_main_writes_outputs_and_uses_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = [
                "benchmark.py",
                "--algos",
                "dqn",
                "double_dqn",
                "--envs",
                "banana_nav",
                "--seeds",
                "0",
                "--steps",
                "24",
                "--warmup-steps",
                "8",
                "--eval-every",
                "12",
                "--eval-episodes",
                "1",
                "--hidden",
                "8",
                "--batch-size",
                "8",
                "--lr",
                "0.001",
                "--buffer-size",
                "64",
                "--epsilon-decay-steps",
                "24",
                "--update-every",
                "1",
                "--workers",
                "1",
                "--baseline-episodes",
                "1",
                "--out-dir",
                tmp,
            ]
            with mock.patch("sys.argv", argv):
                benchmark.main()
            out = Path(tmp)
            results_path = out / "results.json"
            self.assertTrue(results_path.exists())
            self.assertTrue((out / "RESULTS.md").exists())
            self.assertTrue((out / "learning_curves.png").exists())
            self.assertTrue((out / "eval_summary.png").exists())
            payload = json.loads(results_path.read_text())
            self.assertEqual(len(payload["runs"]), 2)
            self.assertEqual(len(payload["summary"]), 2)
            self.assertEqual(payload["config"]["steps"], 24)
            self.assertIn("random", payload["baselines"]["banana_nav"])
            raw = out / "raw" / "banana_nav" / "dqn" / "seed0.json"
            self.assertTrue(raw.exists())

            # Remove plots and rerun without --overwrite: raw runs are cached
            # and plots are regenerated without rerunning agents.
            mtime = raw.stat().st_mtime_ns
            (out / "learning_curves.png").unlink()
            with mock.patch("sys.argv", argv):
                benchmark.main()
            self.assertEqual(raw.stat().st_mtime_ns, mtime)
            self.assertTrue((out / "learning_curves.png").exists())


if __name__ == "__main__":
    unittest.main()
