# Copyright (c) 2026 FastDSAC authors and EIT-EAST-Lab
# Licensed under the MIT License (see training/fast_dsac/LICENSE).
# Adapted from https://github.com/EIT-EAST-Lab/FastDSAC_official
# (fast_sac/fast_sac.py and fast_sac/fast_sac_learned_temperature.py) for MyoSuite.
"""Dimension-wise Entropy Modulation (DEM) actors and continuous Gaussian distributional critics."""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_activation(name: Literal["relu", "gelu", "silu"] = "relu") -> nn.Module:
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "gelu":
        return nn.GELU(approximate="tanh")
    if name == "silu":
        return nn.SiLU(inplace=True)
    raise ValueError(
        f"Unsupported activation {name!r}; expected 'relu', 'gelu', or 'silu'"
    )


def safe_tanh_log_det_jacobian(x: torch.Tensor) -> torch.Tensor:
    """Numerically stable ``log(1 - tanh(x)^2)`` transform correction."""
    return 2.0 * (math.log(2.0) - x - F.softplus(-2.0 * x))


class _BatchedLinear(nn.Module):
    """Batched ``(K, B, in_dim) -> (K, B, out_dim)`` linear layer using ``torch.bmm``."""

    def __init__(
        self,
        num_nets: int,
        in_features: int,
        out_features: int,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(num_nets, out_features, in_features, device=device)
        )
        self.bias = nn.Parameter(torch.empty(num_nets, 1, out_features, device=device))
        bound = 1.0 / math.sqrt(in_features)
        for idx in range(num_nets):
            nn.init.kaiming_uniform_(self.weight.data[idx], a=math.sqrt(5.0))
        nn.init.uniform_(self.bias.data, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.baddbmm(self.bias, x, self.weight.transpose(1, 2))


class _BatchedLayerNorm(nn.Module):
    """Batched ``(K, B, D)`` LayerNorm with independent affine parameters per critic."""

    def __init__(
        self,
        num_nets: int,
        dim: int,
        eps: float = 1e-5,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_nets, 1, dim, device=device))
        self.bias = nn.Parameter(torch.zeros(num_nets, 1, dim, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = F.layer_norm(x, (x.shape[-1],), eps=self.eps)
        return normed * self.weight + self.bias


class GaussianDistCritic(nn.Module):
    """Fused twin continuous Gaussian distributional critic ``(obs, act) -> (q1, q2)``.

    Evaluates both critics simultaneously via batched GEMMs ``(2, B, hidden)`` and
    returns ``(stocha_q1, stocha_q2)`` each of shape ``(B, 2)`` ``[mean, std]``.
    """

    def __init__(
        self,
        n_obs: int,
        n_act: int,
        hidden_dim: int = 1024,
        activation: Literal["gelu", "relu", "silu"] = "gelu",
        use_layer_norm: bool = True,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        in_dim = n_obs + n_act
        h1 = hidden_dim
        h2 = hidden_dim // 2
        h3 = hidden_dim // 4
        self.fc1 = _BatchedLinear(2, in_dim, h1, device=device)
        self.ln1: nn.Module = (
            _BatchedLayerNorm(2, h1, device=device) if use_layer_norm else nn.Identity()
        )
        self.act1 = _make_activation(activation)
        self.fc2 = _BatchedLinear(2, h1, h2, device=device)
        self.ln2: nn.Module = (
            _BatchedLayerNorm(2, h2, device=device) if use_layer_norm else nn.Identity()
        )
        self.act2 = _make_activation(activation)
        self.fc3 = _BatchedLinear(2, h2, h3, device=device)
        self.ln3: nn.Module = (
            _BatchedLayerNorm(2, h3, device=device) if use_layer_norm else nn.Identity()
        )
        self.act3 = _make_activation(activation)
        self.fc_out = _BatchedLinear(2, h3, 2, device=device)

    def forward_stacked(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(means, stds)`` each of shape ``(2, B)``."""
        x = torch.cat([obs, actions], dim=-1).unsqueeze(0).expand(2, -1, -1)
        x = self.act1(self.ln1(self.fc1(x)))
        x = self.act2(self.ln2(self.fc2(x)))
        x = self.act3(self.ln3(self.fc3(x)))
        out = self.fc_out(x)
        means = out[:, :, 0]
        stds = F.softplus(out[:, :, 1]) + 1e-6
        return means, stds

    def forward(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        means, stds = self.forward_stacked(obs, actions)
        q1 = torch.stack((means[0], stds[0]), dim=-1)
        q2 = torch.stack((means[1], stds[1]), dim=-1)
        return q1, q2


class DEMActor(nn.Module):
    """Stochastic actor with Dimension-wise Entropy Modulation (DEM) from FastDSAC."""

    expl_scales: torch.Tensor
    scale_min: torch.Tensor
    scale_max: torch.Tensor

    def __init__(
        self,
        n_obs: int,
        n_act: int,
        num_envs: int,
        hidden_dim: int = 512,
        init_scale: float = 0.01,
        log_std_min: float = -10.0,
        log_std_max: float = 1.0,
        scale_min: float = 0.5,
        scale_max: float = 2.0,
        dem_temperature: float = 1.0,
        activation: Literal["gelu", "relu", "silu"] = "gelu",
        use_layer_norm: bool = True,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if dem_temperature <= 0.0:
            raise ValueError("dem_temperature must be positive")
        self.n_obs = n_obs
        self.n_act = n_act
        self.n_envs = num_envs
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.dem_temperature = float(dem_temperature)

        h1 = hidden_dim
        h2 = hidden_dim // 2
        h3 = hidden_dim // 4
        self.net = nn.Sequential(
            nn.Linear(n_obs, h1, device=device),
            nn.LayerNorm(h1, device=device) if use_layer_norm else nn.Identity(),
            _make_activation(activation),
            nn.Linear(h1, h2, device=device),
            nn.LayerNorm(h2, device=device) if use_layer_norm else nn.Identity(),
            _make_activation(activation),
            nn.Linear(h2, h3, device=device),
            nn.LayerNorm(h3, device=device) if use_layer_norm else nn.Identity(),
            _make_activation(activation),
        )
        self.fc_out = nn.Linear(h3, n_act * 3, device=device)
        with torch.no_grad():
            nn.init.normal_(self.fc_out.weight[:n_act], 0.0, init_scale)
            nn.init.constant_(self.fc_out.bias[:n_act], 0.0)

        init_scales = (
            torch.rand(num_envs, 1, device=device) * (scale_max - scale_min) + scale_min
        )
        self.register_buffer("expl_scales", init_scales, persistent=False)
        self.register_buffer(
            "scale_min",
            torch.tensor(float(scale_min), dtype=torch.float32, device=device),
        )
        self.register_buffer(
            "scale_max",
            torch.tensor(float(scale_max), dtype=torch.float32, device=device),
        )

    def _get_dem_temperature(self) -> torch.Tensor | float:
        return self.dem_temperature

    def _compute_explr_weights(
        self,
        explr_logits: torch.Tensor,
        scale_multiplier: torch.Tensor | None = None,
    ) -> torch.Tensor:
        temp = self._get_dem_temperature()
        scaled = torch.clamp(explr_logits / temp, -20.0, 20.0)
        if scale_multiplier is not None:
            scaled = torch.clamp(scaled * scale_multiplier, -20.0, 20.0)
        return torch.softmax(scaled, dim=-1) * float(self.n_act)

    def _sample_from_params(
        self, mean: torch.Tensor, raw_log_std: torch.Tensor, explr_weight: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (
            torch.tanh(raw_log_std) + 1.0
        )
        std = (explr_weight * torch.exp(log_std)).clamp_min(1e-6)
        raw_action = mean + std * torch.randn_like(mean)
        action = torch.tanh(raw_action)
        var = std * std
        norm_log_prob = -0.5 * (
            ((raw_action - mean) ** 2) / (var + 1e-12)
            + 2.0 * torch.log(std)
            + math.log(2.0 * math.pi)
        )
        log_prob = (norm_log_prob - safe_tanh_log_det_jacobian(raw_action)).sum(
            dim=-1, keepdim=True
        )
        return action, log_prob, torch.tanh(mean)

    def deterministic_action(self, obs: torch.Tensor) -> torch.Tensor:
        h = self.net(obs)
        mean = self.fc_out(h)[..., : self.n_act]
        return torch.tanh(mean)

    def forward(
        self, obs: torch.Tensor, return_explr_weight: bool = False
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ):
        h = self.net(obs)
        mean, raw_log_std, explr_logits = torch.chunk(self.fc_out(h), 3, dim=-1)
        explr_weight = self._compute_explr_weights(explr_logits)
        action, log_prob, det_mean = self._sample_from_params(
            mean, raw_log_std, explr_weight
        )
        if return_explr_weight:
            return action, log_prob, det_mean, explr_weight
        return action, log_prob, det_mean

    @torch.no_grad()
    def explore(
        self,
        obs: torch.Tensor,
        dones: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> torch.Tensor:
        """Sample rollout actions on-device without CUDA-to-CPU synchronization."""
        if deterministic:
            return self.deterministic_action(obs)
        if dones is not None:
            new_scales = (
                torch.rand(self.n_envs, 1, device=obs.device)
                * (self.scale_max - self.scale_min)
                + self.scale_min
            )
            dones_mask = dones.view(-1, 1) > 0
            self.expl_scales.copy_(
                torch.where(dones_mask, new_scales, self.expl_scales)
            )
        h = self.net(obs)
        mean, raw_log_std, explr_logits = torch.chunk(self.fc_out(h), 3, dim=-1)
        explr_weight = self._compute_explr_weights(
            explr_logits, scale_multiplier=self.expl_scales
        )
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (
            torch.tanh(raw_log_std) + 1.0
        )
        std = (explr_weight * torch.exp(log_std)).clamp_min(1e-6)
        return torch.tanh(mean + std * torch.randn_like(mean))


class LearnedTempDEMActor(DEMActor):
    """Auto-temperature DEM actor with bounded learnable softmax temperature."""

    temperature_min: torch.Tensor
    temperature_max: torch.Tensor

    def __init__(
        self,
        n_obs: int,
        n_act: int,
        num_envs: int,
        hidden_dim: int = 512,
        init_scale: float = 0.01,
        log_std_min: float = -10.0,
        log_std_max: float = 1.0,
        scale_min: float = 0.5,
        scale_max: float = 2.0,
        dem_temperature: float = 1.0,
        temperature_min: float = 0.25,
        temperature_max: float = 10.0,
        activation: Literal["gelu", "relu", "silu"] = "gelu",
        use_layer_norm: bool = True,
        device: torch.device | str | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__(
            n_obs=n_obs,
            n_act=n_act,
            num_envs=num_envs,
            hidden_dim=hidden_dim,
            init_scale=init_scale,
            log_std_min=log_std_min,
            log_std_max=log_std_max,
            scale_min=scale_min,
            scale_max=scale_max,
            dem_temperature=dem_temperature,
            activation=activation,
            use_layer_norm=use_layer_norm,
            device=device,
        )
        if temperature_min <= 0.0 or temperature_max <= temperature_min:
            raise ValueError("Expected 0 < temperature_min < temperature_max")
        init_temp = min(max(float(dem_temperature), temperature_min), temperature_max)
        normed = min(
            max(
                (init_temp - temperature_min) / (temperature_max - temperature_min), eps
            ),
            1.0 - eps,
        )
        raw_init = math.log(normed) - math.log1p(-normed)
        self.raw_temperature = nn.Parameter(
            torch.tensor([raw_init], dtype=torch.float32, device=device)
        )
        self.register_buffer(
            "temperature_min",
            torch.tensor([temperature_min], dtype=torch.float32, device=device),
        )
        self.register_buffer(
            "temperature_max",
            torch.tensor([temperature_max], dtype=torch.float32, device=device),
        )
        self._temp_eps = eps

    def get_temperature(self) -> torch.Tensor:
        span = self.temperature_max - self.temperature_min
        return (
            self.temperature_min + span * torch.sigmoid(self.raw_temperature)
        ).clamp_min(self._temp_eps)

    def _get_dem_temperature(self) -> torch.Tensor:
        return self.get_temperature()
