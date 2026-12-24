#!/usr/bin/env python3
"""Train a value-based agent on the navigation environment.

Examples
--------
    python scripts/train.py --algo dqn --steps 20000
    python scripts/train.py --algo rainbow --steps 30000 --seed 1
    python scripts/train.py --algo dueling_dqn --steps 20000 --hidden-sizes 256 256
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from navrl.agents import ALGORITHMS, make_agent
from navrl.envs import make_env
from navrl.training import train_agent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a value-based DRL navigation agent.")
    parser.add_argument("--algo", default="dqn", choices=list(ALGORITHMS), help="Agent variant.")
    parser.add_argument("--env", default="banana_nav", choices=["banana_nav"], help="Environment name.")
    parser.add_argument("--steps", type=int, default=20_000, help="Total environment transitions.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--device", default="cpu", help="cpu, cuda, mps, or auto.")
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=None, help="Hidden layer widths.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None, help="Adam learning rate.")
    parser.add_argument("--gamma", type=float, default=None, help="Discount factor.")
    parser.add_argument("--buffer-size", type=int, default=None, help="Replay buffer capacity.")
    parser.add_argument("--learning-starts", type=int, default=None, help="Warmup transitions before updates.")
    parser.add_argument("--warmup-steps", type=int, default=None, help="Alias for the update warmup threshold.")
    parser.add_argument("--target-update-interval", type=int, default=None)
    parser.add_argument("--epsilon-start", type=float, default=None)
    parser.add_argument("--epsilon-end", type=float, default=None)
    parser.add_argument("--epsilon-decay-steps", type=int, default=None)
    parser.add_argument("--per-alpha", type=float, default=None)
    parser.add_argument("--per-beta-start", type=float, default=None)
    parser.add_argument("--n-step", type=int, default=None, help="n-step return length (>= 1).")
    parser.add_argument("--num-atoms", type=int, default=None, help="C51 support atoms.")
    parser.add_argument("--v-min", type=float, default=None, help="C51 support minimum.")
    parser.add_argument("--v-max", type=float, default=None, help="C51 support maximum.")
    parser.add_argument("--grad-clip-norm", type=float, default=None)
    parser.add_argument("--update-every", type=int, default=1, help="Environment steps per gradient update.")
    parser.add_argument("--log-every", type=int, default=1_000)
    parser.add_argument("--eval-every", type=int, default=2_000)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument(
        "--stop-score",
        type=float,
        default=None,
        help="Optional early stopping when the rolling mean reaches this score.",
    )
    parser.add_argument("--stop-window", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path("runs"), help="Output directory root.")
    parser.add_argument("--name", default=None, help="Run name (default: <algo>_<env>_seed<seed>).")
    parser.add_argument("--no-save", action="store_true", help="Do not write metrics/checkpoints.")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def resolve_device(name: str) -> str:
    if name != "auto":
        return name
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def build_agent(args: argparse.Namespace, obs_dim: int, action_dim: int):
    overrides: dict = {}
    if args.hidden_sizes is not None:
        overrides["hidden_sizes"] = tuple(args.hidden_sizes)
    for field in (
        "batch_size",
        "lr",
        "gamma",
        "buffer_size",
        "learning_starts",
        "target_update_interval",
        "epsilon_start",
        "epsilon_end",
        "epsilon_decay_steps",
        "per_alpha",
        "per_beta_start",
        "n_step",
        "num_atoms",
        "v_min",
        "v_max",
        "grad_clip_norm",
    ):
        value = getattr(args, field, None)
        if value is not None:
            overrides[field] = value
    return make_agent(
        args.algo,
        obs_dim,
        action_dim,
        device=resolve_device(args.device),
        seed=args.seed,
        **overrides,
    )


def main() -> None:
    args = parse_args()
    env = make_env(args.env, seed=args.seed)
    agent = build_agent(args, env.observation_dim, env.action_dim)
    warmup = args.warmup_steps if args.warmup_steps is not None else args.learning_starts
    if args.no_save:
        out_dir = None
    else:
        out_dir = args.out / (args.name or f"{args.algo}_{args.env}_seed{args.seed}")

    result = train_agent(
        agent,
        args.env,
        args.steps,
        seed=args.seed,
        warmup_steps=warmup,
        update_every=args.update_every,
        log_every=args.log_every,
        eval_every=args.eval_every,
        eval_episodes=args.eval_episodes,
        out_dir=out_dir,
        verbose=not args.quiet,
        stop_score=args.stop_score,
        stop_window=args.stop_window,
    )
    print(
        f"done: {result['total_steps']} steps, {result['updates']} updates, "
        f"final eval {result['final_eval']['eval_return_mean']:.2f}, "
        f"wall {result['wall_time_s']:.1f}s"
    )
    if out_dir is not None:
        print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
