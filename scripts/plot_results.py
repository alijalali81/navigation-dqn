#!/usr/bin/env python3
"""Plot benchmark learning curves and final evaluation summaries.

Usage
-----
    python scripts/plot_results.py --results benchmarks/results.json --out-dir benchmarks
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ALGO_ORDER = [
    "dqn",
    "double_dqn",
    "dueling_dqn",
    "per_dqn",
    "noisy_dqn",
    "c51",
    "rainbow",
]
COLORS = {
    "dqn": "#1f77b4",
    "double_dqn": "#ff7f0e",
    "dueling_dqn": "#2ca02c",
    "per_dqn": "#d62728",
    "noisy_dqn": "#9467bd",
    "c51": "#8c564b",
    "rainbow": "#17becf",
}
SOLVED_SCORE = 13.0


def _ordered_algos(algos) -> list[str]:
    algos = list(algos)
    known = [a for a in ALGO_ORDER if a in algos]
    return known + sorted(a for a in algos if a not in known)


def _aggregate_eval_curves(runs: list[dict]) -> dict[str, dict[str, np.ndarray]]:
    by_algo: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for run in runs:
        for record in run.get("eval_history", []):
            by_algo[run["algo"]][int(record["step"])].append(float(record["eval_return_mean"]))
    curves: dict[str, dict[str, np.ndarray]] = {}
    for algo, step_values in by_algo.items():
        steps = sorted(step_values)
        means = np.asarray([np.mean(step_values[s]) for s in steps], dtype=np.float64)
        stds = np.asarray([np.std(step_values[s]) for s in steps], dtype=np.float64)
        curves[algo] = {"steps": np.asarray(steps), "mean": means, "std": stds}
    return curves


def plot_benchmark_curves(runs: list[dict], path: str | Path) -> None:
    curves = _aggregate_eval_curves(runs)
    env_names = sorted({run["env"] for run in runs}) or ["env"]
    fig, axes = plt.subplots(
        1, max(1, len(env_names)), figsize=(9.5 * max(1, len(env_names)), 5.2), squeeze=False
    )
    for axis, env_name in zip(axes[0], env_names):
        for algo in _ordered_algos(curves):
            data = curves[algo]
            color = COLORS.get(algo, None)
            axis.plot(
                data["steps"],
                data["mean"],
                label=algo,
                color=color,
                linewidth=2.0,
                marker="o",
                markersize=3,
            )
            axis.fill_between(
                data["steps"],
                data["mean"] - data["std"],
                data["mean"] + data["std"],
                color=color,
                alpha=0.15,
                linewidth=0,
            )
        axis.axhline(
            SOLVED_SCORE,
            color="#555555",
            linestyle="--",
            linewidth=1.0,
            label=f"target {SOLVED_SCORE:g}",
        )
        axis.set_title(f"Deterministic evaluation on {env_name}")
        axis.set_xlabel("Environment steps")
        axis.set_ylabel("Episode return")
        axis.grid(alpha=0.25)
        axis.legend(loc="best", fontsize=8)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_benchmark_summary(runs: list[dict], path: str | Path) -> None:
    env_names = sorted({run["env"] for run in runs}) or ["env"]
    env_name = env_names[0]
    subset = [run for run in runs if run["env"] == env_name]
    algos = _ordered_algos({run["algo"] for run in subset})
    groups: dict[str, list[dict]] = defaultdict(list)
    for run in subset:
        groups[run["algo"]].append(run)

    entries = []
    for algo in algos:
        group = groups[algo]
        entries.append(
            {
                "algo": algo,
                "n": len(group),
                "mean": float(np.mean([r["final_eval"]["eval_return_mean"] for r in group])),
                "std": float(np.std([r["final_eval"]["eval_return_mean"] for r in group])),
                "success": float(
                    np.mean([r["final_eval"].get("eval_success_rate", 0.0) for r in group])
                ),
                "wall": float(np.mean([r.get("wall_time_s", 0.0) for r in group])),
            }
        )
    entries.sort(key=lambda e: e["mean"], reverse=True)
    labels = [e["algo"] for e in entries]
    colors = [COLORS.get(e["algo"], "#7f7f7f") for e in entries]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    axes[0].bar(
        labels,
        [e["mean"] for e in entries],
        yerr=[e["std"] for e in entries],
        color=colors,
        capsize=3,
    )
    axes[0].axhline(SOLVED_SCORE, color="#555555", linestyle="--", linewidth=1.0)
    axes[0].set_title("Final deterministic return")
    axes[0].set_ylabel("Episode return")

    axes[1].bar(labels, [e["success"] for e in entries], color=colors)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("Success rate (return >= 13)")

    axes[2].bar(labels, [e["wall"] for e in entries], color=colors)
    axes[2].set_title("CPU wall time per run (s)")

    for axis in axes:
        axis.tick_params(axis="x", rotation=35)
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle(f"Value-based RL benchmark on {env_name}", y=1.02)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Replot navigation benchmark results.")
    parser.add_argument("--results", type=Path, default=Path("benchmarks/results.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks"))
    args = parser.parse_args()
    payload = json.loads(args.results.read_text())
    plot_benchmark_curves(payload["runs"], args.out_dir / "learning_curves.png")
    plot_benchmark_summary(payload["runs"], args.out_dir / "eval_summary.png")
    print(f"wrote plots in {args.out_dir}")


if __name__ == "__main__":
    main()
