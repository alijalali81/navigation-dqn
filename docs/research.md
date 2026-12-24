# Research notes: value-based deep RL for navigation

This document records the literature and design choices behind `navigation-dqn`.
The project started from the Udacity Deep Reinforcement Learning Nanodegree
Project 1 (Unity ML-Agents Banana Collector) and was rebuilt as a standalone,
CPU-friendly value-based RL codebase.

## 1. From DQN to Rainbow

| Step | Paper | Core idea | Where it lives here |
|---|---|---|---|
| DQN | Mnih et al., 2015 | Replay buffer + periodic target network stabilize bootstrapped Q-learning | `UniformReplayBuffer`, `DQNAgent`, target sync every `target_update_interval` |
| Double DQN | van Hasselt et al., 2016 | Decouple action selection (online net) from evaluation (target net) to reduce overestimation | `double=True` target computation |
| Dueling DQN | Wang et al., 2016 | Split Q into state value `V(s)` and action advantage `A(s,a)`, recombine with mean centering | `QNetwork(dueling=True)` |
| Prioritized Experience Replay | Schaul et al., 2016 | Sample transitions proportional to `|TD error|^alpha`, correct bias with `(N * P(i))^-beta` weights | `SumTree`, `PrioritizedReplayBuffer`, beta annealing by update progress |
| NoisyNets | Fortunato et al., 2018 | Learned per-layer Gaussian parameter noise replaces epsilon-greedy exploration | `NoisyLinear`, factorized noise reset each environment step, target layers noise-free |
| C51 | Bellemare et al., 2017 | Predict a categorical distribution over a fixed return support; project the Bellman update onto the support | `QNetwork(atoms=51)`, `project_distribution`, cross-entropy loss |
| Rainbow | Hessel et al., 2018 | Combine Double + Dueling + PER + NoisyNets + n-step + distributional | `rainbow` variant with all components |

Implementation details worth calling out:

- **Target networks** are hard-copied every `target_update_interval` updates and
  are kept in eval mode with NoisyNet noise disabled.
- **Dueling heads** for C51/Rainbow operate atom-by-atom:
  `(batch, action_dim, num_atoms)` with mean centering over actions.
- **PER** samples from a sum-tree over priority mass and updates priorities
  after each gradient step. New transitions enter with the current maximum
  priority so they are seen at least once.
- **n-step returns** are implemented by `NStepReplay`, which emits discounted
  windows with `gamma ** n_step` bootstrapping and flushes partial windows at
  episode boundaries. Truncations are treated as non-terminal for bootstrapping
  (`done=False`) but still flush the n-step queue.
- **C51 support** defaults to `[-10, 20]`. Rewards are `+1 / -1`, so a value of
  roughly 10-30 is plenty for the default 200-step episodes; support bounds are
  configurable through the CLI and `DQNConfig`.
- **Noisy exploration** disables epsilon-greedy (`epsilon_start = epsilon_end = 0`)
  and resamples factored Gaussian noise on each environment step. Deterministic
  evaluation temporarily evaluates the mean weights and restores noise after.

## 2. Algorithm variants in this repo

| CLI name | Double | Dueling | PER | Noisy | n-step | C51 |
|---|---|---|---|---|---|---|
| `dqn` | no | no | no | no | 1 | no |
| `double_dqn` | yes | no | no | no | 1 | no |
| `dueling_dqn` | yes | yes | no | no | 1 | no |
| `per_dqn` | yes | yes | yes | no | 1 | no |
| `noisy_dqn` | yes | yes | no | yes | 1 | no |
| `c51` | yes | yes | no | no | 1 | yes |
| `rainbow` | yes | yes | yes | yes | 3 | yes |

Each cumulative step keeps the earlier improvements so the ablation is
interpretable: `dueling_dqn` adds dueling on top of Double, `per_dqn` adds PER
on top of dueling + Double, and so on.

## 3. Environment design and why it is not Unity

The original Udacity environment was a Unity Linux binary (`Banana.x86_64`)
driven by the legacy `unityagents` package on Python 3.6. It cannot be installed
or executed in this standalone repository. `BananaNavEnv` is therefore a
transparent pure-NumPy 2-D navigation analogue that preserves the task
contract:

- **Observation:** 37 floats = 2 velocity components + 7 rays
  (`-90, -60, -30, 0, 30, 60, 90` degrees) × 5 features.
  Each ray reports yellow closeness, blue closeness, yellow side, blue side and
  wall closeness. Closeness is `cos(angle)^4 * max(0, 1 - distance / range)`
  with range 6, side multiplies closeness by `sin(angle)`, and wall closeness
  is `max(0, 1 - wall_distance / range)`.
- **Actions:** 4 discrete actions — `0` forward, `1` backward, `2` turn left,
  `3` turn right.
- **Reward:** `+1` per yellow banana collected, `-1` per blue banana collected,
  no time penalty, matching the original score contract.
- **Episode:** 200 steps by default; truncation is not treated as terminal.
- **Layout:** 8×8 arena, 12 yellow and 4 blue bananas, collection radius 1.0,
  move step 0.45, turn rate 0.35. Bananas respawn at least 2.0 units away from
  the agent after collection.

The layout was chosen after checking learnability at laptop scale. A sparser
5-yellow / 5-blue 12×12 layout gave random ≈ 0, greedy ≈ 12 and learned DQN
policies ≈ 1-3 after 20k transitions because positive transitions were too rare
for value propagation. The 8×8/12-yellow layout keeps random play around 3,
greedy around 36 and gives dense enough reward to distinguish value-based
variants in 20k transitions. This is an environment-design trade-off, not a
claim to reproduce Unity physics.

## 4. Reference baselines

Reference policies in `navrl/envs.py` are context only and never used for
training:

- `random`: uniform random action.
- `greedy_yellow`: rotate toward the nearest yellow banana, move forward when
  roughly aligned. Uses privileged simulator state, so it is an upper-bound
  behaviour reference rather than a deployable policy.
- `greedy_avoid_blue`: same, but steers away from a blue banana that is closer
  than the target yellow.
- `zero`: always move forward (used in `run_policy_episodes` tests).

## 5. Modern value-based RL beyond this repo

The Rainbow recipe is a strong tabular/discrete-action baseline, but value-based
RL has continued to evolve:

- **Distributional RL:** QR-DQN (Dabney et al., 2018) and IQN (Dabney et al.,
  2018) replace the fixed C51 support with quantile regression / implicit
  quantile networks; FQF (Yang et al., 2019) learns quantile fractions.
- **Recurrent and large-scale agents:** R2D2 (Kapturowski et al., 2019),
  Agent57 (Badia et al., 2020) and MEME (Kapturowski et al., 2023) combine
  recurrent state, distributed training, intrinsic exploration and much larger
  replay/update budgets.
- **Exploration and regularization:** Munchausen DQN (Vieillard et al., 2020)
  adds implicit policy entropy regularization; competitive variants such as
  BBF (Schwarzer et al., 2023) and REM (Agarwal et al., 2021) study replay
  ratios and ensembles for sample efficiency.
- **Offline value-based RL:** Conservative Q-Learning (Kumar et al., 2020) and
  IQL (Kostrikov et al., 2022) extend Q-learning to fixed datasets.
- **Model-based alternatives:** DreamerV3 (Hafner et al., 2023) learns a latent
  world model and actor-critic in imagination; TD-MPC2 (Hansen et al., 2024)
  combines planning with learned value functions for continuous control.

Natural next steps here:

1. Add QR-DQN/IQN heads and compare distributional parameterizations.
2. Add vectorized environments and parallel workers to scale to 1M+ transitions.
3. Add Gymnasium `CartPole-v1` / `LunarLander-v3` adapters to validate the
   agents against canonical discrete-control benchmarks.
4. Add prioritized n-step replay tests with recurrent hidden state (R2D2) and
   double-check distributional + PER interactions at scale.

## 6. Original notebook observations

The archived `Navigation.ipynb` / `Report.html` show an early implementation
that trained for 2,000 episodes (about 600k environment steps) and reached a
100-episode average score of 10.4, below the stated target of 13. The original
code also had several engineering issues that motivated the rewrite:

- hard-coded CUDA default tensor type (`torch.cuda.FloatTensor`), so CPU-only
  environments could not run;
- a `runner_optimizer` typo inside an unused `optimize` method;
- softmax output on the Q head followed by argmax (scale-invariant action
  selection, but unusual value semantics and a deprecation warning);
- Windows-style `save\\...` paths and a four-frame stack of the already-vector
  37-D observation, producing a 148-D input unrelated to the original state;
- target network copy every 50 episodes rather than a standard update schedule;
- no tests, seeding, reproducible evaluation, or CLI.

The archived files are kept untouched for provenance; the modern `navrl`
package is independent and does not depend on `unityagents`.

## References

- Mnih, V. et al. (2015). Human-level control through deep reinforcement
  learning. *Nature*.
- van Hasselt, H. et al. (2016). Deep Reinforcement Learning with Double
  Q-Learning. *AAAI*.
- Wang, Z. et al. (2016). Dueling Network Architectures for Deep Reinforcement
  Learning. *ICML*.
- Schaul, T. et al. (2016). Prioritized Experience Replay. *ICLR*.
- Fortunato, M. et al. (2018). Noisy Networks for Exploration. *ICLR*.
- Bellemare, M. et al. (2017). A Distributional Perspective on Reinforcement
  Learning. *ICML*.
- Hessel, M. et al. (2018). Rainbow: Combining Improvements in Deep
  Reinforcement Learning. *AAAI*.
- Dabney, W. et al. (2018). Distributional Reinforcement Learning with Quantile
  Regression. *AAAI*.
- Dabney, W. et al. (2018). Implicit Quantile Networks for Distributional
  Reinforcement Learning. *ICML*.
- Yang, D. et al. (2019). Flexible Exploration with Fully Parameterized Quantile
  Function. *NeurIPS*.
- Kapturowski, S. et al. (2019). Recurrent Experience Replay in Distributed
  Reinforcement Learning. *ICLR*.
- Badia, A. P. et al. (2020). Agent57: Outperforming the Atari Human Benchmark.
  *ICML*.
- Vieillard, N. et al. (2020). Munchausen Reinforcement Learning. *NeurIPS*.
- Kumar, A. et al. (2020). Conservative Q-Learning for Offline Reinforcement
  Learning. *NeurIPS*.
- Agarwal, R. et al. (2021). Deep Reinforcement Learning at the Edge of the
  Statistical Precipice. *NeurIPS*.
- Kostrikov, I. et al. (2022). Offline Reinforcement Learning with Implicit
  Q-Learning. *ICLR*.
- Schwarzer, M. et al. (2023). Bigger, Better, Faster: Human-level Atari with
  human-level data efficiency. *ICML*.
- Hafner, D. et al. (2023). Mastering Diverse Domains through World Models.
  *arXiv*.
- Hansen, N. et al. (2024). TD-MPC2: Scalable, Robust World Models for
  Continuous Control. *ICLR*.
