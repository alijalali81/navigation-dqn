"""Training and deterministic evaluation for value-based navigation agents."""

from __future__ import annotations

import dataclasses
import json
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from .envs import make_env

SOLVED_SCORE = 13.0


def evaluate_agent(
    agent,
    env_name: str = "banana_nav",
    *,
    episodes: int = 5,
    seed: int = 100_000,
    env_kwargs: dict | None = None,
) -> dict[str, float]:
    """Run deterministic held-out evaluation episodes.

    Each episode starts from a fixed seed derived from ``seed`` so evaluation
    is reproducible and independent of the exploration RNG used in training.
    """
    env = make_env(env_name, seed=seed, **(env_kwargs or {}))
    returns: list[float] = []
    yellows: list[float] = []
    blues: list[float] = []
    was_training = agent.q_network.training
    agent.q_network.eval()
    try:
        for episode in range(int(episodes)):
            obs = env.reset(seed=int(seed) + episode)
            total = 0.0
            info: dict[str, Any] = {}
            while True:
                action = agent.act(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total += float(reward)
                if terminated or truncated:
                    break
            returns.append(total)
            yellows.append(float(info.get("yellow", 0)))
            blues.append(float(info.get("blue", 0)))
    finally:
        agent.q_network.train(was_training)

    array = np.asarray(returns, dtype=np.float64)
    return {
        "eval_return_mean": float(array.mean()),
        "eval_return_std": float(array.std()),
        "eval_return_min": float(array.min()),
        "eval_return_max": float(array.max()),
        "eval_success_rate": float(np.mean(array >= SOLVED_SCORE)),
        "eval_yellow_mean": float(np.mean(yellows)),
        "eval_blue_mean": float(np.mean(blues)),
        "eval_episodes": int(episodes),
    }


def _plot_learning_curve(result: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    returns = np.asarray(result.get("episode_returns", []), dtype=np.float64)
    episodes = np.arange(1, len(returns) + 1)
    if len(returns):
        ax.plot(episodes, returns, color="#9ecae1", linewidth=1.0, label="episode return")
        if len(returns) >= 20:
            window = min(100, len(returns))
            kernel = np.ones(window) / window
            smooth = np.convolve(returns, kernel, mode="valid")
            ax.plot(
                episodes[window - 1 :],
                smooth,
                color="#1f77b4",
                linewidth=2.0,
                label=f"{window}-episode mean",
            )
    eval_history = result.get("eval_history", [])
    if eval_history:
        steps = [entry["step"] for entry in eval_history]
        means = [entry["eval_return_mean"] for entry in eval_history]
        ax.plot(
            np.asarray(steps) / max(1.0, len(returns) and result["total_steps"] / len(returns)),
            means,
            color="#d62728",
            marker="o",
            linewidth=1.8,
            label="deterministic eval",
        )
    ax.axhline(SOLVED_SCORE, color="#2ca02c", linestyle="--", linewidth=1.0, label="target 13")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Return")
    ax.set_title(f"{result.get('algo', 'agent')} on {result.get('env', 'env')}")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def train_agent(
    agent,
    env_name: str = "banana_nav",
    total_steps: int = 20_000,
    *,
    seed: int = 0,
    warmup_steps: int | None = None,
    update_every: int = 1,
    log_every: int = 1_000,
    eval_every: int = 2_000,
    eval_episodes: int = 5,
    eval_seed: int | None = None,
    env_kwargs: dict | None = None,
    out_dir: str | Path | None = None,
    verbose: bool = True,
    stop_score: float | None = None,
    stop_window: int = 100,
) -> dict[str, Any]:
    """Train an agent on a navigation environment.

    Transitions are collected one environment step at a time.  Gradient updates
    begin after ``max(warmup_steps, batch_size)`` transitions and run every
    ``update_every`` environment steps.  When the replay buffer uses n-step
    returns, ``episode_end`` is forwarded so partial windows are flushed at
    episode boundaries.
    """
    total_steps = int(total_steps)
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if update_every < 1:
        raise ValueError("update_every must be >= 1")

    env = make_env(env_name, seed=seed, **(env_kwargs or {}))
    batch_size = int(agent.config.batch_size)
    effective_warmup = int(warmup_steps) if warmup_steps is not None else int(agent.config.learning_starts)
    start_updates_at = max(effective_warmup, batch_size)
    if eval_seed is None:
        eval_seed = int(seed) + 100_000

    episode_returns: list[float] = []
    history: list[dict[str, Any]] = []
    eval_history: list[dict[str, Any]] = []
    recent_losses: list[float] = []
    recent_td: list[float] = []
    recent_returns: deque[float] = deque(maxlen=max(1, int(stop_window)))

    obs = env.reset(seed=int(seed))
    episode_index = 0
    episode_return = 0.0
    updates = 0
    steps_done = 0
    best_eval = -float("inf")
    best_eval_step = 0
    start_time = time.time()

    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    def run_eval(step: int) -> dict[str, Any]:
        evaluation = evaluate_agent(
            agent,
            env_name,
            episodes=int(eval_episodes),
            seed=int(eval_seed),
            env_kwargs=env_kwargs,
        )
        record = {"step": int(step), **evaluation}
        eval_history.append(record)
        return record

    if eval_every:
        initial = run_eval(0)
        best_eval = float(initial["eval_return_mean"])
        best_eval_step = 0
        if out_path is not None:
            agent.save(str(out_path / "best_policy.pt"))

    for step in range(1, total_steps + 1):
        action = agent.act(obs, deterministic=False)
        next_obs, reward, terminated, truncated, info = env.step(action)
        episode_return += float(reward)
        episode_end = bool(terminated or truncated)
        done = bool(terminated)
        agent.add_transition(
            obs,
            action,
            float(reward),
            next_obs,
            done,
            episode_end=episode_end,
            env_id=0,
        )
        obs = next_obs
        steps_done = step

        if step >= start_updates_at and step % int(update_every) == 0:
            metrics = agent.update()
            updates += 1
            recent_losses.append(float(metrics["loss"]))
            recent_td.append(float(metrics["td_error_abs"]))

        if eval_every and step % int(eval_every) == 0:
            record = run_eval(step)
            if record["eval_return_mean"] > best_eval:
                best_eval = float(record["eval_return_mean"])
                best_eval_step = step
                if out_path is not None:
                    agent.save(str(out_path / "best_policy.pt"))

        if episode_end:
            episode_returns.append(float(episode_return))
            recent_returns.append(float(episode_return))
            episode_index += 1
            episode_return = 0.0
            if (
                stop_score is not None
                and len(recent_returns) >= int(stop_window)
                and float(np.mean(recent_returns)) >= float(stop_score)
            ):
                if verbose:
                    print(f"[stop] average over last {len(recent_returns)} episodes >= {stop_score}", flush=True)
                break
            obs = env.reset()

        if log_every and step % int(log_every) == 0:
            record = {
                "step": int(step),
                "episode": int(episode_index),
                "recent_return_mean": float(np.mean(recent_returns)) if recent_returns else float("nan"),
                "epsilon": float(agent.epsilon),
                "updates": int(updates),
            }
            if recent_losses:
                record["loss_mean"] = float(np.mean(recent_losses))
                record["td_error_abs_mean"] = float(np.mean(recent_td))
                recent_losses.clear()
                recent_td.clear()
            history.append(record)
            if verbose:
                message = (
                    f"step={step:>6} episode={episode_index:>4} updates={updates:>6} "
                    f"eps={agent.epsilon:.3f}"
                )
                if "loss_mean" in record:
                    message += f" loss={record['loss_mean']:.3f}"
                if recent_returns:
                    message += f" recent100={record['recent_return_mean']:.2f}"
                print(message, flush=True)

    if eval_every and eval_history and eval_history[-1]["step"] == steps_done:
        final_eval = eval_history[-1]
    else:
        final_eval = run_eval(steps_done)
        if final_eval["eval_return_mean"] > best_eval:
            best_eval = float(final_eval["eval_return_mean"])
            best_eval_step = steps_done
            if out_path is not None:
                agent.save(str(out_path / "best_policy.pt"))

    wall_time = time.time() - start_time
    result: dict[str, Any] = {
        "algo": getattr(agent, "algo", "unknown"),
        "env": env_name,
        "seed": int(seed),
        "total_steps": int(steps_done),
        "updates": int(updates),
        "episodes": len(episode_returns),
        "wall_time_s": float(wall_time),
        "final_eval": final_eval,
        "best_eval": {
            "eval_return_mean": float(best_eval),
            "step": int(best_eval_step),
        },
        "eval_history": eval_history,
        "history": history,
        "episode_returns": episode_returns,
        "recent_return_mean": float(np.mean(recent_returns)) if recent_returns else float("nan"),
        "config": dataclasses.asdict(agent.config) if dataclasses.is_dataclass(agent.config) else dict(agent.config),
    }

    if out_path is not None:
        agent.save(str(out_path / "checkpoint.pt"))
        (out_path / "metrics.json").write_text(json.dumps(result, indent=2))
        if not any(out_path.glob("best_policy.pt")):
            agent.save(str(out_path / "best_policy.pt"))
        try:
            _plot_learning_curve(result, out_path / "learning_curve.png")
        except ImportError:
            pass

    return result
