"""Value-based agents: DQN, Double DQN, Dueling, PER, NoisyNets, C51, Rainbow-lite."""

from __future__ import annotations

import copy
import dataclasses
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .buffers import NStepReplay, PrioritizedReplayBuffer, UniformReplayBuffer
from .networks import (
    QNetwork,
    categorical_q_values,
    distributional_support,
    gather_action_probs,
    project_distribution,
)


@dataclass
class DQNConfig:
    hidden_sizes: tuple[int, ...] = (128, 128)
    lr: float = 5e-4
    gamma: float = 0.99
    batch_size: int = 64
    buffer_size: int = 50_000
    learning_starts: int = 500
    target_update_interval: int = 500
    epsilon_start: float = 1.0
    epsilon_end: float = 0.02
    epsilon_decay_steps: int = 20_000
    double: bool = False
    dueling: bool = False
    noisy: bool = False
    per: bool = False
    per_alpha: float = 0.6
    per_beta_start: float = 0.4
    per_beta_frames: int = 100_000
    per_epsilon: float = 1e-6
    n_step: int = 1
    distributional: bool = False
    num_atoms: int = 51
    v_min: float = -10.0
    v_max: float = 20.0
    grad_clip_norm: float = 10.0
    adam_eps: float = 1e-4
    activation: str = "relu"
    dropout: float = 0.0


ALGORITHMS = (
    "dqn",
    "double_dqn",
    "dueling_dqn",
    "per_dqn",
    "noisy_dqn",
    "c51",
    "rainbow",
)


def _variant_config(name: str) -> DQNConfig:
    key = name.lower().replace("-", "_")
    cfg = DQNConfig()
    if key == "dqn":
        return cfg
    if key in ("double", "double_dqn"):
        return dataclasses.replace(cfg, double=True)
    if key in ("dueling", "dueling_dqn"):
        return dataclasses.replace(cfg, double=True, dueling=True)
    if key in ("per", "per_dqn"):
        return dataclasses.replace(cfg, double=True, dueling=True, per=True)
    if key in ("noisy", "noisy_dqn"):
        return dataclasses.replace(
            cfg,
            double=True,
            dueling=True,
            noisy=True,
            epsilon_start=0.0,
            epsilon_end=0.0,
        )
    if key in ("c51", "c51_dqn"):
        return dataclasses.replace(cfg, double=True, dueling=True, distributional=True)
    if key in ("rainbow", "rainbow_lite"):
        return dataclasses.replace(
            cfg,
            double=True,
            dueling=True,
            noisy=True,
            per=True,
            n_step=3,
            distributional=True,
            epsilon_start=0.0,
            epsilon_end=0.0,
        )
    raise ValueError(f"Unknown algorithm {name!r}. Choose from: {', '.join(ALGORITHMS)}")


def _apply_overrides(config: DQNConfig, overrides: dict[str, Any]) -> DQNConfig:
    valid = {field.name for field in dataclasses.fields(config)}
    cleaned = {}
    for key, value in overrides.items():
        if value is None:
            continue
        if key not in valid:
            raise TypeError(f"Unknown configuration field {key!r} for DQNConfig")
        if key == "hidden_sizes":
            if isinstance(value, int):
                value = (value,)
            value = tuple(int(v) for v in value)
        cleaned[key] = value
    return dataclasses.replace(config, **cleaned) if cleaned else config


class DQNAgent:
    """One configurable agent implementing the DQN family.

    Components are toggled through ``DQNConfig``: Double target selection,
    dueling heads, proportional PER, NoisyNets, n-step returns and C51
    distributional heads.  The ``rainbow`` variant enables all of them.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        config: DQNConfig | None = None,
        *,
        device: str | torch.device = "cpu",
        seed: int | None = None,
        algo: str = "dqn",
    ):
        self.config = config or DQNConfig()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.device = torch.device(device)
        self.algo = algo
        if seed is not None:
            torch.manual_seed(int(seed))
            np.random.seed(int(seed))
            self._rng = np.random.default_rng(int(seed))
        else:
            self._rng = np.random.default_rng(0)
        cfg = self.config

        atoms = cfg.num_atoms if cfg.distributional else None
        self.q_network = QNetwork(
            self.obs_dim,
            self.action_dim,
            cfg.hidden_sizes,
            dueling=cfg.dueling,
            noisy=cfg.noisy,
            atoms=atoms,
            activation=cfg.activation,
            dropout=cfg.dropout,
        ).to(self.device)
        self.target_network = copy.deepcopy(self.q_network).to(self.device)
        self.target_network.eval()
        if cfg.noisy:
            self.target_network.set_noise_enabled(False)
        for parameter in self.target_network.parameters():
            parameter.requires_grad_(False)

        self.optimizer = torch.optim.Adam(
            self.q_network.parameters(), lr=cfg.lr, eps=cfg.adam_eps
        )
        self.support = (
            distributional_support(cfg.v_min, cfg.v_max, cfg.num_atoms, self.device)
            if cfg.distributional
            else None
        )

        if cfg.per:
            inner: UniformReplayBuffer = PrioritizedReplayBuffer(
                self.obs_dim,
                capacity=cfg.buffer_size,
                seed=int(seed) if seed is not None else 0,
                alpha=cfg.per_alpha,
                beta_start=cfg.per_beta_start,
                beta_frames=cfg.per_beta_frames,
                epsilon=cfg.per_epsilon,
            )
        else:
            inner = UniformReplayBuffer(
                self.obs_dim,
                capacity=cfg.buffer_size,
                seed=int(seed) if seed is not None else 0,
            )
        self.buffer = inner
        if cfg.n_step > 1:
            self.replay: UniformReplayBuffer | NStepReplay = NStepReplay(
                inner, n_step=cfg.n_step, gamma=cfg.gamma
            )
            self.bootstrap_gamma = cfg.gamma ** cfg.n_step
        else:
            self.replay = inner
            self.bootstrap_gamma = cfg.gamma

        self.env_steps = 0
        self.update_steps = 0

    # ------------------------------------------------------------- properties
    @property
    def epsilon(self) -> float:
        cfg = self.config
        if cfg.epsilon_decay_steps <= 0:
            return float(cfg.epsilon_end)
        fraction = min(1.0, self.env_steps / float(cfg.epsilon_decay_steps))
        return float(cfg.epsilon_start + fraction * (cfg.epsilon_end - cfg.epsilon_start))

    @property
    def beta(self) -> float:
        if hasattr(self.replay, "beta_for_progress"):
            return float(self.replay.beta_for_progress(self.update_steps / max(1, self.config.per_beta_frames)))
        return 1.0

    # ------------------------------------------------------------ observations
    def _q_values(self, obs_tensor: torch.Tensor) -> torch.Tensor:
        output = self.q_network(obs_tensor)
        if self.config.distributional:
            return categorical_q_values(output, self.support)
        return output

    def act(self, obs: np.ndarray, deterministic: bool = False) -> int:
        cfg = self.config
        if not deterministic:
            epsilon = self.epsilon
            if epsilon > 0.0 and self._rng.random() < epsilon:
                self.env_steps += 1
                return int(self._rng.integers(self.action_dim))

        had_noise = self.q_network.has_noisy_layers
        if deterministic and had_noise:
            self.q_network.set_noise_enabled(False)
        elif had_noise:
            # Factorized Gaussian noise is resampled on every environment step.
            self.q_network.reset_noise()
        try:
            tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                q_values = self._q_values(tensor)
                action = int(q_values.argmax(dim=1).item())
        finally:
            if deterministic and had_noise:
                self.q_network.set_noise_enabled(True)
        if not deterministic:
            self.env_steps += 1
        return action

    # ------------------------------------------------------------------ memory
    def add_transition(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        *,
        episode_end: bool = False,
        env_id: int = 0,
    ) -> None:
        if isinstance(self.replay, NStepReplay):
            self.replay.add(
                obs,
                action,
                reward,
                next_obs,
                done,
                episode_end=episode_end,
                env_id=env_id,
            )
        else:
            self.replay.add(obs, action, reward, next_obs, done)

    def __len__(self) -> int:
        return len(self.replay)

    # ------------------------------------------------------------------ update
    def update(self) -> dict[str, float]:
        cfg = self.config
        beta = self.beta if cfg.per else None
        batch = self.replay.sample(cfg.batch_size, device=self.device, beta=beta)
        obs = batch["obs"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        next_obs = batch["next_obs"]
        dones = batch["dones"]
        weights = batch["weights"]

        if cfg.distributional:
            logits = self.q_network(obs)
            log_probs = F.log_softmax(logits, dim=-1)
            chosen_log_probs = gather_action_probs(log_probs, actions)
            with torch.no_grad():
                target_logits = self.target_network(next_obs)
                if cfg.double:
                    next_actions = self._q_values(next_obs).argmax(dim=1)
                else:
                    next_actions = categorical_q_values(target_logits, self.support).argmax(dim=1)
                next_probs = torch.softmax(target_logits, dim=-1)
                next_probs = gather_action_probs(next_probs, next_actions)
                target_probs = project_distribution(
                    next_probs, rewards, dones, self.bootstrap_gamma, self.support
                )
            elementwise_loss = -(target_probs * chosen_log_probs).sum(dim=-1)
            loss = (weights * elementwise_loss).mean()
            with torch.no_grad():
                predicted_q = gather_action_probs(
                    categorical_q_values(logits, self.support), actions
                )
                target_q = (target_probs * self.support.reshape(1, -1)).sum(dim=-1)
                td_error = predicted_q - target_q
                q_mean = predicted_q.mean()
        else:
            q_values = self.q_network(obs)
            q_sa = gather_action_probs(q_values, actions)
            with torch.no_grad():
                target_q_values = self.target_network(next_obs)
                if cfg.double:
                    next_actions = self._q_values(next_obs).argmax(dim=1)
                    next_q = gather_action_probs(target_q_values, next_actions)
                else:
                    next_q = target_q_values.max(dim=1).values
                target = rewards.squeeze(-1) + self.bootstrap_gamma * (
                    1.0 - dones.squeeze(-1)
                ) * next_q
            td_error = q_sa - target
            loss = (weights * F.smooth_l1_loss(q_sa, target, reduction="none")).mean()
            with torch.no_grad():
                q_mean = q_sa.mean()

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.grad_clip_norm and cfg.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), cfg.grad_clip_norm)
        self.optimizer.step()

        self.update_steps += 1
        if cfg.per:
            self.replay.update_priorities(
                batch["indices"], td_error.detach().abs().cpu().numpy()
            )
        if cfg.noisy:
            self.q_network.reset_noise()
        if self.update_steps % max(1, cfg.target_update_interval) == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
            self.target_network.eval()
            if cfg.noisy:
                self.target_network.set_noise_enabled(False)

        return {
            "loss": float(loss.item()),
            "q_mean": float(q_mean.item()),
            "td_error_abs": float(td_error.detach().abs().mean().item()),
            "epsilon": float(self.epsilon),
        }

    # ------------------------------------------------------------- checkpoints
    def save(self, path: str) -> None:
        checkpoint = {
            "algo": self.algo,
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "config": dataclasses.asdict(self.config),
            "q_network": self.q_network.state_dict(),
            "env_steps": self.env_steps,
            "update_steps": self.update_steps,
        }
        torch.save(checkpoint, path)

    def load(self, path: str) -> dict[str, Any]:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.q_network.load_state_dict(checkpoint["q_network"])
        if "env_steps" in checkpoint:
            self.env_steps = int(checkpoint["env_steps"])
        if "update_steps" in checkpoint:
            self.update_steps = int(checkpoint["update_steps"])
        return checkpoint

    def load_actor(self, path: str) -> dict[str, Any]:
        return self.load(path)


def make_agent(
    algo: str,
    obs_dim: int,
    action_dim: int,
    *,
    device: str | torch.device = "cpu",
    seed: int | None = None,
    hidden_sizes=None,
    **overrides,
):
    """Create a value-based agent variant by name."""
    key = algo.lower().replace("-", "_")
    config = _variant_config(key)
    if hidden_sizes is not None:
        overrides["hidden_sizes"] = hidden_sizes
    config = _apply_overrides(config, overrides)
    canonical = {
        "double": "double_dqn",
        "dueling": "dueling_dqn",
        "per": "per_dqn",
        "noisy": "noisy_dqn",
        "c51_dqn": "c51",
        "rainbow_lite": "rainbow",
    }.get(key, key)
    return DQNAgent(
        obs_dim,
        action_dim,
        config=config,
        device=device,
        seed=seed,
        algo=canonical,
    )
