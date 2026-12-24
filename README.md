# navigation-dqn

[![Tests](https://github.com/alijalali81/navigation-dqn/actions/workflows/tests.yml/badge.svg)](https://github.com/alijalali81/navigation-dqn/actions/workflows/tests.yml)

Modern value-based deep reinforcement learning in PyTorch: **DQN**, **Double
DQN**, **Dueling DQN**, **prioritized experience replay**, **NoisyNets**,
**C51** and a **Rainbow-lite** agent, with reproducible CPU benchmarks on a
continuous-state navigation task.

This repository began as a Udacity Deep Reinforcement Learning Nanodegree
Project 1 solution for the Unity ML-Agents **Banana Collector** task. The
original notebook, report, README and workspace files are preserved for
provenance. The project has been rebuilt as a standalone research/engineering
codebase so every algorithm runs and is tested without the old Unity binary.

> **Status.** The Python package, tests, training CLI, multi-seed benchmark and
> CI workflow are implemented and verified. The original Unity environment is
> not runnable locally because its Linux binary and Python 3.6-era
> `unityagents` dependency are unavailable; the benchmark therefore uses a
> pure-NumPy 2-D navigation analogue with the same 37-D observation / 4-action /
> +1-yellow / -1-blue contract. See [Limitations](#limitations).

## Contents

- [Why this project](#why-this-project)
- [Algorithms](#algorithms)
- [Repository layout](#repository-layout)
- [Quick start](#quick-start)
- [Benchmark protocol and results](#benchmark-protocol-and-results)
- [Environment](#environment)
- [Original Udacity Banana Collector project](#original-udacity-banana-collector-project)
- [Tests and CI](#tests-and-ci)
- [Research notes and future work](#research-notes-and-future-work)
- [Limitations](#limitations)
- [References](#references)

## Why this project

Value-based RL is usually taught with the Rainbow family on Atari or with a
single vanilla DQN on a small task. This repo makes the full progression
inspectable on one environment:

- One configurable `DQNAgent` where Double, Dueling, PER, NoisyNets, n-step and
  C51 are toggles, exposed as seven named variants.
- Pure-NumPy navigation environment so results are reproducible on a laptop CPU.
- Deterministic held-out evaluation, multi-seed JSON/Markdown/plot artifacts,
  and per-run checkpoints/metrics.
- Unit tests for environment dynamics and observations, sum-tree/PER, n-step
  replay, networks, every agent variant and target/schedule behavior, training,
  evaluation, benchmark helpers and CLI pipeline; GitHub Actions CI on Python
  3.12.

## Algorithms

| Name in CLI | Algorithm | Paper / idea | Implemented here |
|---|---|---|---|
| `dqn` | Deep Q-Network | Mnih et al., 2015 | MLP Q-network, replay buffer, target network, epsilon-greedy |
| `double_dqn` | Double DQN | van Hasselt et al., 2016 | Online network selects the next action; target network evaluates it |
| `dueling_dqn` | Dueling DQN | Wang et al., 2016 | `V(s) + A(s,a) - mean_a A(s,a)` head on top of Double |
| `per_dqn` | Prioritized DQN | Schaul et al., 2016 | Sum-tree proportional PER, importance-sampling weights, beta annealing |
| `noisy_dqn` | NoisyNet DQN | Fortunato et al., 2018 | Factorized Gaussian noisy linear layers, no epsilon-greedy; noise-free target |
| `c51` | C51 | Bellemare et al., 2017 | 51-atom categorical value distribution with Bellman projection |
| `rainbow` | Rainbow-lite | Hessel et al., 2018 | Double + Dueling + PER + NoisyNets + 3-step returns + C51 |

Implementation notes:

- **C51/Rainbow:** the support defaults to `[-10, 20]` with 51 atoms and is
  configurable. Loss is cross-entropy between the projected target distribution
  and the log-softmax of the selected action's logits.
- **PER:** new transitions are inserted at the current maximum priority so they
  are sampled at least once; priorities are refreshed from absolute TD errors
  after every update. Beta is annealed linearly over update steps.
- **n-step:** `NStepReplay` emits discounted windows with `gamma ** n_step`
  bootstrapping and flushes partial windows at episode boundaries. Truncations
  (time limits) are not treated as terminal for bootstrap targets.
- **NoisyNets:** noise is resampled every non-deterministic environment step,
  target layers always use mean weights, and deterministic evaluation
  temporarily disables noise.
- **Original notebook weights:** the legacy workspace files under
  `docs/archive/legacy_save/` are malformed browser saves, not loadable
  checkpoints, and are kept only for provenance.

## Repository layout

```text
.
├── navrl/
│   ├── __init__.py
│   ├── envs.py           # BananaNavEnv, observation/sensors, reference baselines
│   ├── buffers.py        # SumTree, uniform replay, PER, NStepReplay
│   ├── networks.py       # QNetwork, NoisyLinear, dueling/C51 helpers
│   ├── agents.py         # DQNAgent variants and make_agent factory
│   └── training.py       # training loop, deterministic evaluation, artifacts
├── scripts/
│   ├── train.py          # train one agent; save metrics/checkpoints/curve
│   ├── benchmark.py      # multi-seed benchmark -> JSON, Markdown, plots
│   ├── plot_results.py   # regenerate learning curves and summary plots
│   └── run_all.sh        # reproduce committed benchmark
├── tests/                # unittest suite (109 tests)
├── docs/
│   ├── research.md       # literature scan, design choices, references
│   ├── ORIGINAL_UDACITY_README.md  # archived original project instructions
│   └── archive/
│       ├── README.md     # provenance notes for legacy artifacts
│       └── legacy_save/  # original browser-saved files (HTML, not loadable)
├── benchmarks/           # committed results.json, RESULTS.md, raw metrics, plots
├── requirements.txt
├── requirements-dev.txt  # + matplotlib for plots
├── .github/workflows/tests.yml
├── LICENSE               # MIT
├── Navigation.ipynb      # archived original Udacity training notebook
├── Report.html           # archived original notebook report
└── README.md
```

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt   # omit matplotlib by using requirements.txt

# Train one agent
python scripts/train.py --algo dqn --steps 20000
python scripts/train.py --algo rainbow --steps 30000 --seed 1
python scripts/train.py --algo dueling_dqn --steps 20000 --hidden-sizes 128 128

# Optional early stop when the rolling 100-episode mean reaches the target
python scripts/train.py --algo rainbow --steps 100000 --stop-score 13
```

Training writes `runs/<algo>_banana_nav_seed<seed>/` with `metrics.json`,
`checkpoint.pt`, `best_policy.pt` and `learning_curve.png`.

Reproduce the committed benchmark:

```bash
bash scripts/run_all.sh
# or directly:
python3 scripts/benchmark.py \
  --envs banana_nav \
  --algos dqn double_dqn dueling_dqn per_dqn noisy_dqn c51 rainbow \
  --seeds 0 1 2 --steps 20000 --warmup-steps 500 --eval-every 2500 \
  --eval-episodes 5 --hidden 128 --batch-size 64 --lr 5e-4 \
  --buffer-size 50000 --epsilon-decay-steps 8000 --update-every 1 \
  --baseline-episodes 20 --workers 8 --out-dir benchmarks --overwrite
```

## Benchmark protocol and results

Committed benchmark: **7 algorithms × 3 seeds = 21 runs**, 20,000 environment
transitions per run, CPU-only PyTorch with one thread per worker, MLP hidden
widths `128 × 2`, batch size 64, Adam lr `5e-4`, gamma `0.99`, replay capacity
50,000, warmup 500 steps, epsilon decayed linearly over 8,000 steps (NoisyNets
and Rainbow use no epsilon-greedy), one gradient update per environment step
after warmup, hidden width 128. Deterministic evaluation uses 5 held-out
episodes every 2,500 steps plus an initial step-0 evaluation. Raw metrics are
in [`benchmarks/raw/`](benchmarks/raw/), machine-readable results in
[`benchmarks/results.json`](benchmarks/results.json), and the generated report
in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

### Final deterministic evaluation

Values are mean ± population std over 3 seeds (higher is better). Success is
the fraction of deterministic episodes reaching the original target score of
13. `yellow / blue` are mean items collected per episode.

| Algorithm | Final eval (mean ± std) | Success rate | Yellow / Blue per ep | Wall time (s) |
|---|---:|---:|---:|---:|
| `dqn` | 18.33 ± 4.30 | 0.47 | 20.1 / 1.8 | 52.7 |
| `double_dqn` | 18.47 ± 2.38 | 0.67 | 20.5 / 2.1 | 55.3 |
| `dueling_dqn` | 14.40 ± 2.47 | 0.53 | 15.1 / 0.7 | 66.7 |
| `per_dqn` | 10.00 ± 4.33 | 0.20 | 11.3 / 1.3 | 118.2 |
| `noisy_dqn` | 39.13 ± 9.16 | 0.80 | 42.9 / 3.7 | 107.3 |
| `c51` | 44.00 ± 4.87 | 0.93 | 49.9 / 5.9 | 79.3 |
| `rainbow` | **46.80 ± 0.65** | **1.00** | 52.8 / 6.0 | 87.8 |

Reference baselines over 20 episodes with no learning:

| Policy | Return (mean ± std) | Success rate | Yellow / Blue per ep |
|---|---:|---:|---:|
| random | 3.05 ± 1.28 | 0.00 | 4.2 / 1.1 |
| greedy_yellow | 36.40 ± 3.90 | 1.00 | 41.8 / 5.3 |
| greedy_avoid_blue | 15.00 ± 8.33 | 0.50 | 15.7 / 0.7 |

<p align="center">
  <img src="benchmarks/learning_curves.png" alt="Deterministic evaluation learning curves for all value-based variants on BananaNavEnv" width="100%">
</p>

<p align="center">
  <img src="benchmarks/eval_summary.png" alt="Final evaluation return, success rate and CPU training time summary" width="95%">
</p>

### Takeaways from this CPU-scale benchmark

- **Distributional value heads are the biggest win at this budget.** C51
  (`44.00 ± 4.87`, 93% success) and Rainbow (`46.80 ± 0.65`, 100% success)
  roughly double DQN (`18.33`) and Double DQN (`18.47`). Rainbow is also the
  most stable variant across seeds and slightly outperforms the privileged
  `greedy_yellow` reference (`36.40`).
- **NoisyNets are a strong second lever.** `noisy_dqn` reaches `39.13 ± 9.16`
  (80% success), far above epsilon-greedy DQN variants, at the cost of roughly
  twice the CPU wall time (`107s` vs `53s`) for extra noisy forward passes.
- **PER alone hurts here.** `per_dqn` is the weakest variant (`10.00 ± 4.33`,
  20% success) and the slowest (`118s`). With dense rewards and only 20k updates,
  proportional prioritization over-focuses on high-error transitions and the
  beta-corrected updates are noisier; this is a small-budget result, not a
  general verdict on PER at Atari scale.
- **Dueling and Double are within seed noise of DQN.** Double DQN is slightly
  higher (`18.47` vs `18.33`) with lower variance; dueling (`14.40`) does not
  help on this task layout. All learned variants beat random play (`3.05`), and
  the target score of 13 is reached by 6 of 7 variants on average.
- **Blue avoidance is secondary in this dense-reward layout.** Learned
  policies collect far more yellow bananas and also more blue bananas than
  `greedy_avoid_blue`, whose conservative avoidance sacrifices too much yellow
  collection. `greedy_yellow` is privileged (it reads banana positions
  directly), so it is context rather than a deployable baseline.
- **Success-rate granularity matters.** Success is computed over 5 deterministic
  episodes per seed (15 episodes per algorithm total), so rates move in steps
  of ~0.07; read them together with the mean return and standard deviation.

Wall times are CPU wall-clock measurements and depend on machine load; compare
them within this table with caution. Reproduce everything with
`bash scripts/run_all.sh` (pass `--overwrite` or delete `benchmarks/raw` to
ignore cached runs).

## Environment

`BananaNavEnv` in `navrl/envs.py` is a lightweight, CPU-friendly analogue of
the Unity Banana Collector task:

- **Observation (37-D):** 2 velocity components followed by 7 rays at
  `[-90, -60, -30, 0, 30, 60, 90]` degrees. Each ray reports
  `[yellow closeness, blue closeness, yellow side, blue side, wall closeness]`.
  Closeness is `cos(angle)^4 * max(0, 1 - distance / 6)`; side multiplies
  closeness by `sin(angle)`; wall closeness is
  `max(0, 1 - wall_distance / 6)`.
- **Actions (4):** `0` forward, `1` backward, `2` turn left, `3` turn right.
- **Reward:** `+1` for each yellow banana and `-1` for each blue banana
  collected; no time penalty, matching the original score contract.
- **Episode:** 200 steps by default; time-limit truncation is distinct from a
  terminal state.
- **Layout:** 8×8 arena, 12 yellow and 4 blue bananas, collection radius 1.0,
  move step 0.45, turn rate 0.35; collected bananas respawn at least 2.0 units
  from the agent.

This layout was chosen for laptop-scale learnability: the initial sparse
5-yellow/5-blue 12×12 design gave random ≈ 0 and learned DQN ≈ 1-3 after 20k
transitions because positive rewards were too rare for value propagation. See
[`docs/research.md`](docs/research.md) for the design and literature notes.

## Original Udacity Banana Collector project

The original task used the Unity ML-Agents Banana Collector environment:

- 37-D observation (agent velocity plus ray-based perception), 4 discrete
  actions (forward, backward, left, right), 200-step episodes by default.
- Reward `+1` per yellow banana and `-1` per blue banana; solved when the
  average score over 100 consecutive episodes is at least `+13`.
- The archived notebook (`Navigation.ipynb`) trained a three-hidden-layer
  `[64, 64, 32]` DQN with dropout, Xavier initialization, RMSprop and a replay
  buffer of 10,000 transitions for 2,000 episodes (about 600k environment
  steps). Its best 100-episode average in `Report.html` was **10.4**, below the
  target of 13.
- The original code was CUDA-only (`torch.cuda.FloatTensor`), stacked four
  copies of the 37-D vector observation into a 148-D input, output softmax
  probabilities from the Q head, copied targets every 50 episodes, and had a
  `runner_optimizer` typo in an unused method. These issues motivated the
  standalone rewrite.

Original artifacts are preserved:

- [`Navigation.ipynb`](Navigation.ipynb) — original training notebook.
- [`Report.html`](Report.html) — original notebook export with training logs.
- [`docs/ORIGINAL_UDACITY_README.md`](docs/ORIGINAL_UDACITY_README.md) —
  archived original README/project instructions.
- [`docs/archive/`](docs/archive/README.md) — provenance notes and the original
  `save/` files (malformed HTML browser saves, not loadable checkpoints).

The new `navrl` package is independent and does not require `unityagents`.

## Tests and CI

```bash
python3 -m unittest discover -s tests -v
```

The suite covers:

- environment seeding, 37-D observation contract, sensor semantics, discrete
  action dynamics, clipping, yellow/blue/simultaneous collection and
  respawning, truncation, reference policies and policy evaluation;
- sum-tree updates/find, uniform replay wrap-around, PER priorities, weights
  and beta annealing, n-step return computation, episode flushing and
  per-environment queues;
- Q-network shapes, dueling decomposition, NoisyLinear behavior, C51 support,
  categorical Q-values, Bellman projection mass conservation and gathering;
- every agent variant's configuration, component wiring, action/epsilon/noise
  behavior, Double target selection, target sync schedule, PER priority updates,
  gradient updates and checkpoint round-trips;
- deterministic evaluation, end-to-end training, warmup/update scheduling,
  n-step flushing, early stopping, artifact writing and reproducibility;
- benchmark baseline evaluation, aggregation, Markdown generation, CLI defaults,
  worker contract, plotting and full cached-run pipeline.

GitHub Actions installs CPU PyTorch and the dev requirements and runs the suite
on every push/PR.

## Research notes and future work

See [`docs/research.md`](docs/research.md) for the literature scan (DQN → Double
→ Dueling → PER → NoisyNets → C51 → Rainbow, plus QR-DQN/IQN/FQF, R2D2, Agent57,
Munchausen DQN, BBF/REM, offline CQL/IQL, DreamerV3 and TD-MPC2).

Natural next steps:

1. Add QR-DQN/IQN/FQF distributional heads and compare with fixed-support C51.
2. Add vectorized environments and parallel replay to scale to 1M+ transitions.
3. Add Gymnasium `CartPole-v1` / `LunarLander-v3` adapters for canonical
   discrete-control comparisons.
4. Add recurrent state / R2D2-style replay and test distributional + PER
   interactions at larger budgets.
5. Wire an optional Unity ML-Agents or Gymnasium wrapper for the original
   37-D/4-action Banana environment when a runnable build is available.

## Limitations

- Benchmarks here are **CPU-scale** (20k transitions, hidden width 128, 3 seeds)
  and demonstrate correctness, learnability and relative trends, not
  state-of-the-art Atari performance.
- `BananaNavEnv` is a simplified 2-D navigation analogue, not the original
  Unity Banana Collector observation/reward dynamics. Greedy reference policies
  use privileged simulator state and are upper-bound context only.
- Rainbow here is the classic six-component recipe with compact networks and
  short training; it is not tuned for maximum sample efficiency.
- Original Unity binary and `unityagents` dependencies cannot be installed in
  this environment; `Navigation.ipynb` is archival and not directly runnable
  as-is.

## References

- Mnih et al. (2015), *Human-level control through deep reinforcement
  learning*.
- van Hasselt et al. (2016), *Deep Reinforcement Learning with Double
  Q-Learning*.
- Wang et al. (2016), *Dueling Network Architectures for Deep Reinforcement
  Learning*.
- Schaul et al. (2016), *Prioritized Experience Replay*.
- Fortunato et al. (2018), *Noisy Networks for Exploration*.
- Bellemare et al. (2017), *A Distributional Perspective on Reinforcement
  Learning*.
- Hessel et al. (2018), *Rainbow: Combining Improvements in Deep Reinforcement
  Learning*.
- Dabney et al. (2018), *Distributional Reinforcement Learning with Quantile
  Regression* / *Implicit Quantile Networks*.
- Kapturowski et al. (2019), *Recurrent Experience Replay in Distributed
  Reinforcement Learning*.
- Badia et al. (2020), *Agent57: Outperforming the Atari Human Benchmark*.
- Hafner et al. (2023), *Mastering Diverse Domains through World Models*.
- Hansen et al. (2024), *TD-MPC2: Scalable, Robust World Models for Continuous
  Control*.
