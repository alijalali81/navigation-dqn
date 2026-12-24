"""Q networks, NoisyNets and C51 distributional helpers."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class NoisyLinear(nn.Module):
    """Factorized Gaussian noisy linear layer (Fortunato et al., 2018)."""

    def __init__(self, in_features: int, out_features: int, sigma_init: float | None = None):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        self.register_buffer("weight_epsilon", torch.zeros(out_features, in_features))
        self.register_buffer("bias_epsilon", torch.zeros(out_features))
        self.noise_enabled = True

        bound = 1.0 / math.sqrt(in_features)
        if sigma_init is None:
            sigma_init = 0.5 / math.sqrt(in_features)
        nn.init.uniform_(self.weight_mu, -bound, bound)
        nn.init.uniform_(self.bias_mu, -bound, bound)
        nn.init.constant_(self.weight_sigma, sigma_init)
        nn.init.constant_(self.bias_sigma, sigma_init)
        self.reset_noise()

    def reset_noise(self) -> None:
        with torch.no_grad():
            epsilon_in = torch.randn(self.in_features)
            epsilon_out = torch.randn(self.out_features)
            self.weight_epsilon.copy_(epsilon_out.outer(epsilon_in))
            self.bias_epsilon.copy_(epsilon_out)

    def set_noise_enabled(self, enabled: bool) -> None:
        self.noise_enabled = bool(enabled)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.noise_enabled:
            weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
            bias = self.bias_mu + self.bias_sigma * self.bias_epsilon
        else:
            weight = self.weight_mu
            bias = self.bias_mu
        return F.linear(x, weight, bias)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, noisy={self.noise_enabled}"


def _activation(name: str) -> nn.Module:
    key = name.lower()
    if key == "relu":
        return nn.ReLU()
    if key == "tanh":
        return nn.Tanh()
    if key == "elu":
        return nn.ELU()
    raise ValueError(f"Unknown activation: {name}")


def _linear(in_features: int, out_features: int, noisy: bool) -> nn.Module:
    return NoisyLinear(in_features, out_features) if noisy else nn.Linear(in_features, out_features)


class QNetwork(nn.Module):
    """MLP action-value network with optional dueling and C51 heads.

    Output shapes
    -------------
    * vanilla / dueling, non-distributional: ``(batch, action_dim)`` Q-values
    * vanilla / dueling, distributional: ``(batch, action_dim, num_atoms)`` logits
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: Sequence[int] = (128, 128),
        *,
        dueling: bool = False,
        noisy: bool = False,
        atoms: int | None = None,
        activation: str = "relu",
        dropout: float = 0.0,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.dueling = bool(dueling)
        self.noisy = bool(noisy)
        self.atoms = int(atoms) if atoms is not None else None
        self.hidden_sizes = tuple(int(h) for h in hidden_sizes)
        if not self.hidden_sizes:
            raise ValueError("hidden_sizes must contain at least one layer")

        layers: list[nn.Module] = []
        in_features = self.obs_dim
        for hidden in self.hidden_sizes:
            layers.append(_linear(in_features, hidden, self.noisy))
            layers.append(_activation(activation))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_features = hidden
        self.trunk = nn.Sequential(*layers)
        self.feature_dim = in_features

        output_dim = self.atoms if self.atoms is not None else 1
        if self.dueling:
            self.value_stream = _linear(self.feature_dim, output_dim, self.noisy)
            self.advantage_stream = _linear(self.feature_dim, self.action_dim * output_dim, self.noisy)
        else:
            self.head = _linear(self.feature_dim, self.action_dim * output_dim, self.noisy)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        features = self.trunk(obs)
        batch = features.shape[0]
        output_dim = self.atoms if self.atoms is not None else 1
        if self.dueling:
            value = self.value_stream(features).view(batch, 1, output_dim)
            advantage = self.advantage_stream(features).view(batch, self.action_dim, output_dim)
            combined = value + advantage - advantage.mean(dim=1, keepdim=True)
        else:
            combined = self.head(features).view(batch, self.action_dim, output_dim)
        if self.atoms is not None:
            return combined
        return combined.squeeze(-1)

    # ---------------------------------------------------------- noisy control
    def reset_noise(self) -> None:
        for module in self.modules():
            if isinstance(module, NoisyLinear):
                module.reset_noise()

    def set_noise_enabled(self, enabled: bool) -> None:
        for module in self.modules():
            if isinstance(module, NoisyLinear):
                module.set_noise_enabled(enabled)

    @property
    def has_noisy_layers(self) -> bool:
        return any(isinstance(module, NoisyLinear) for module in self.modules())


# --------------------------------------------------------------------------
# C51 helpers
# --------------------------------------------------------------------------
def distributional_support(v_min: float, v_max: float, num_atoms: int, device) -> torch.Tensor:
    return torch.linspace(float(v_min), float(v_max), int(num_atoms), device=device)


def categorical_q_values(logits: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    """Expected Q-values from logits shaped ``(..., num_atoms)``."""
    probs = F.softmax(logits, dim=-1)
    return (probs * support.reshape(*([1] * (logits.ndim - 1)), -1)).sum(dim=-1)


def project_distribution(
    next_probs: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    discount: float,
    support: torch.Tensor,
) -> torch.Tensor:
    """Project a categorical return distribution onto the fixed support.

    ``next_probs``: ``(batch, num_atoms)``; ``rewards``/``dones``: ``(batch, 1)``.
    """
    num_atoms = support.shape[0]
    v_min = support[0]
    v_max = support[-1]
    rewards = rewards.reshape(-1, 1)
    dones = dones.reshape(-1, 1)
    target = rewards + discount * (1.0 - dones) * support.reshape(1, -1)
    target = torch.clamp(target, v_min, v_max)
    b = (target - v_min) / (v_max - v_min) * (num_atoms - 1)
    lower = torch.floor(b).long().clamp(0, num_atoms - 1)
    upper = (lower + 1).clamp(max=num_atoms - 1)
    delta = b - lower.float()
    lower_weight = 1.0 - delta
    upper_weight = delta
    projected = torch.zeros_like(next_probs)
    projected.scatter_add_(1, lower, next_probs * lower_weight)
    projected.scatter_add_(1, upper, next_probs * upper_weight)
    return projected


def gather_action_probs(values: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Select ``actions`` from ``(batch, action_dim, ...)`` -> ``(batch, ...)``."""
    action_index = actions.view(-1, 1, *([1] * (values.ndim - 2)))
    expanded = action_index.expand(-1, 1, *values.shape[2:])
    return values.gather(1, expanded).squeeze(1)
