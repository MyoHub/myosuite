# Copyright (c) 2026 Holiday Robotics
# Licensed under the MIT License (see training/flash_sac/LICENSE).
# Adapted from https://github.com/Holiday-Robot/FlashSAC (flash_rl/agents/flashSAC/{layer,network,agent}.py
# and flash_rl/agents/utils/distribution.py) for MyoSuite.
"""Inverted-residual unit-norm networks and Zeta noise repetition from FlashSAC."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def safe_tanh_log_det_jacobian(x: torch.Tensor) -> torch.Tensor:
    """Numerically stable ``log(1 - tanh(x)^2)`` transform correction."""
    return 2.0 * (math.log(2.0) - x - F.softplus(-2.0 * x))


class UnitLinear(nn.Module):
    """Bias-free orthogonal linear projection with unit-row weight normalization."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.w = nn.Linear(input_dim, output_dim, bias=False, device=device)
        nn.init.orthogonal_(self.w.weight, gain=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w(x)

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        self.w.weight.copy_(F.normalize(self.w.weight, dim=-1, eps=1e-8))


class UnitBatchNorm(nn.Module):
    """Batch normalization with coupled scale/bias norm constrained to ``sqrt(d)``."""

    running_mean: torch.Tensor
    running_var: torch.Tensor

    def __init__(
        self,
        input_dim: int,
        momentum: float = 0.01,
        eps: float = 1e-5,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(input_dim, device=device))
        self.bias = nn.Parameter(torch.zeros(input_dim, device=device))
        self.register_buffer("running_mean", torch.zeros(input_dim, device=device))
        self.register_buffer("running_var", torch.ones(input_dim, device=device))
        self.momentum = momentum
        self.eps = eps

    def forward(self, x: torch.Tensor, training: bool = False) -> torch.Tensor:
        return F.batch_norm(
            x,
            self.running_mean,
            self.running_var,
            self.weight,
            self.bias,
            training=training,
            momentum=self.momentum,
            eps=self.eps,
        )

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        scale, bias = self.weight.data, self.bias.data
        ndim = scale.shape[-1]
        sqsum = torch.sum(scale * scale + bias * bias, dim=-1, keepdim=True)
        norm_factor = math.sqrt(ndim) * torch.rsqrt(sqsum + 1e-8)
        self.weight.data.copy_(scale * norm_factor)
        self.bias.data.copy_(bias * norm_factor)


class UnitRMSNorm(nn.Module):
    """ONNX-compatible RMS normalization with gain constrained to ``sqrt(d)``."""

    def __init__(
        self,
        input_dim: int,
        eps: float = 1e-6,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(input_dim, device=device))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return x * inv_rms * self.weight

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        scale = self.weight.data
        ndim = scale.shape[-1]
        sqsum = torch.sum(scale * scale, dim=-1, keepdim=True)
        norm_factor = math.sqrt(ndim) * torch.rsqrt(sqsum + 1e-8)
        self.weight.data.copy_(scale * norm_factor)


class FlashSACEmbedder(nn.Module):
    """Input BatchNorm + unit-row linear embedder."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.norm = UnitBatchNorm(input_dim, device=device)
        self.w = UnitLinear(input_dim, hidden_dim, device=device)

    def forward(self, x: torch.Tensor, training: bool = False) -> torch.Tensor:
        return self.w(self.norm(x, training=training))


class FlashSACBlock(nn.Module):
    """Inverted residual block (4x expansion) with unit-sphere projections."""

    def __init__(
        self,
        hidden_dim: int,
        expansion: int = 4,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.w1 = UnitLinear(hidden_dim, hidden_dim * expansion, device=device)
        self.w2 = UnitLinear(hidden_dim * expansion, hidden_dim, device=device)
        self.norm1 = UnitBatchNorm(hidden_dim * expansion, device=device)
        self.norm2 = UnitBatchNorm(hidden_dim, device=device)

    def forward(self, x: torch.Tensor, training: bool = False) -> torch.Tensor:
        residual = x
        h = F.relu(self.norm1(self.w1(x), training=training))
        h = F.relu(self.norm2(self.w2(h), training=training))
        return h + residual


class NormalTanhPolicy(nn.Module):
    """Tanh-squashed Gaussian policy head with bounded ``log_std``."""

    def __init__(
        self,
        hidden_dim: int,
        action_dim: int,
        log_std_min: float = -10.0,
        log_std_max: float = 2.0,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.mean_w = UnitLinear(hidden_dim, action_dim, device=device)
        self.mean_bias = nn.Parameter(torch.zeros(action_dim, device=device))
        self.std_w = UnitLinear(hidden_dim, action_dim, device=device)
        self.std_bias = nn.Parameter(torch.zeros(action_dim, device=device))
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

    def get_mean_and_std(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = F.linear(x, self.mean_w.w.weight, self.mean_bias)
        raw_log_std = F.linear(x, self.std_w.w.weight, self.std_bias)
        log_std = self.log_std_min + (self.log_std_max - self.log_std_min) * 0.5 * (
            1.0 + torch.tanh(raw_log_std)
        )
        return mean, torch.exp(log_std)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, std = self.get_mean_and_std(x)
        raw_action = mean + std * torch.randn_like(mean)
        tanh_action = torch.tanh(raw_action)
        var = std * std
        norm_log_prob = -0.5 * (
            ((raw_action - mean) ** 2) / (var + 1e-12)
            + 2.0 * torch.log(std + 1e-12)
            + math.log(2.0 * math.pi)
        )
        log_prob = (norm_log_prob - safe_tanh_log_det_jacobian(raw_action)).sum(dim=-1)
        return tanh_action, log_prob


class FlashSACActor(nn.Module):
    """FlashSAC inverted-residual stochastic actor."""

    def __init__(
        self,
        input_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        num_blocks: int = 2,
        log_std_min: float = -10.0,
        log_std_max: float = 2.0,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.embedder = FlashSACEmbedder(
            input_dim=input_dim, hidden_dim=hidden_dim, device=device
        )
        self.encoder = nn.ModuleList(
            [FlashSACBlock(hidden_dim, device=device) for _ in range(num_blocks)]
        )
        self.post_norm = UnitRMSNorm(hidden_dim, device=device)
        self.predictor = NormalTanhPolicy(
            hidden_dim=hidden_dim,
            action_dim=action_dim,
            log_std_min=log_std_min,
            log_std_max=log_std_max,
            device=device,
        )
        self._linear_weights = [
            m.w.weight for m in self.modules() if isinstance(m, UnitLinear)
        ]
        self._other_norm_modules = [
            m
            for m in self.modules()
            if hasattr(m, "normalize_parameters")
            and m is not self
            and not isinstance(m, UnitLinear)
        ]
        self.normalize_parameters()

    def _encode(self, observations: torch.Tensor, training: bool) -> torch.Tensor:
        x = self.embedder(observations, training=training)
        for block in self.encoder:
            x = block(x, training=training)
        return self.post_norm(x)

    def get_mean_and_std(
        self, observations: torch.Tensor, training: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.predictor.get_mean_and_std(self._encode(observations, training))

    def deterministic_action(self, observations: torch.Tensor) -> torch.Tensor:
        x = self._encode(observations, training=False)
        mean = F.linear(x, self.predictor.mean_w.w.weight, self.predictor.mean_bias)
        return torch.tanh(mean)

    def forward(
        self, observations: torch.Tensor, training: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.predictor(self._encode(observations, training))

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        for w in self._linear_weights:
            w.copy_(F.normalize(w, dim=-1, eps=1e-8))
        for mod in self._other_norm_modules:
            mod.normalize_parameters()  # type: ignore[operator]


class EnsembleUnitLinear(nn.Module):
    """Batched ``(N, B, D)`` unit-row linear projection via ``torch.bmm``."""

    def __init__(
        self,
        num_ensemble: int,
        input_dim: int,
        output_dim: int,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(num_ensemble, output_dim, input_dim, device=device)
        )
        for idx in range(num_ensemble):
            nn.init.orthogonal_(self.weight.data[idx], gain=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.weight.transpose(1, 2))

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        self.weight.copy_(F.normalize(self.weight, dim=-1, eps=1e-8))


class EnsembleUnitBatchNorm(nn.Module):
    """Batched ``(N, B, D)`` BatchNorm with coupled norm ``sqrt(d)``."""

    running_mean: torch.Tensor
    running_var: torch.Tensor

    def __init__(
        self,
        num_ensemble: int,
        input_dim: int,
        momentum: float = 0.01,
        eps: float = 1e-5,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.momentum = momentum
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_ensemble, input_dim, device=device))
        self.bias = nn.Parameter(torch.zeros(num_ensemble, input_dim, device=device))
        self.register_buffer(
            "running_mean", torch.zeros(num_ensemble, input_dim, device=device)
        )
        self.register_buffer(
            "running_var", torch.ones(num_ensemble, input_dim, device=device)
        )

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        if training and x.shape[1] > 1:
            var, mean = torch.var_mean(x, dim=1, correction=0, keepdim=True)
            with torch.no_grad():
                bsz = x.shape[1]
                self.running_mean.lerp_(mean.squeeze(1).float(), self.momentum)
                self.running_var.lerp_(
                    (var.squeeze(1) * (bsz / (bsz - 1))).float(), self.momentum
                )
            normed = (x - mean) * torch.rsqrt(var + self.eps)
        else:
            normed = (x - self.running_mean.unsqueeze(1)) * torch.rsqrt(
                self.running_var.unsqueeze(1) + self.eps
            )
        return normed * self.weight.unsqueeze(1) + self.bias.unsqueeze(1)

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        scale, bias = self.weight.data, self.bias.data
        ndim = scale.shape[-1]
        sqsum = torch.sum(scale * scale + bias * bias, dim=-1, keepdim=True)
        norm_factor = math.sqrt(ndim) * torch.rsqrt(sqsum + 1e-8)
        self.weight.data.copy_(scale * norm_factor)
        self.bias.data.copy_(bias * norm_factor)


class EnsembleUnitRMSNorm(nn.Module):
    """Batched ``(N, B, D)`` RMS normalization."""

    def __init__(
        self,
        num_ensemble: int,
        input_dim: int,
        eps: float = 1e-6,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_ensemble, input_dim, device=device))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return x * inv_rms * self.weight.unsqueeze(1)

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        scale = self.weight.data
        ndim = scale.shape[-1]
        sqsum = torch.sum(scale * scale, dim=-1, keepdim=True)
        norm_factor = math.sqrt(ndim) * torch.rsqrt(sqsum + 1e-8)
        self.weight.data.copy_(scale * norm_factor)


class EnsembleFlashSACEmbedder(nn.Module):
    """Batched ensemble input embedder."""

    def __init__(
        self,
        num_ensemble: int,
        input_dim: int,
        hidden_dim: int,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.norm = EnsembleUnitBatchNorm(num_ensemble, input_dim, device=device)
        self.w = EnsembleUnitLinear(num_ensemble, input_dim, hidden_dim, device=device)

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        return self.w(self.norm(x, training=training))


class EnsembleFlashSACBlock(nn.Module):
    """Batched ensemble inverted-residual block."""

    def __init__(
        self,
        num_ensemble: int,
        hidden_dim: int,
        expansion: int = 4,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.w1 = EnsembleUnitLinear(
            num_ensemble, hidden_dim, hidden_dim * expansion, device=device
        )
        self.w2 = EnsembleUnitLinear(
            num_ensemble, hidden_dim * expansion, hidden_dim, device=device
        )
        self.norm1 = EnsembleUnitBatchNorm(
            num_ensemble, hidden_dim * expansion, device=device
        )
        self.norm2 = EnsembleUnitBatchNorm(num_ensemble, hidden_dim, device=device)

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        residual = x
        h = F.relu(self.norm1(self.w1(x), training=training))
        h = F.relu(self.norm2(self.w2(h), training=training))
        return h + residual


class EnsembleCategoricalValue(nn.Module):
    """Batched categorical value head over ``[min_v, max_v]``."""

    bin_values: torch.Tensor

    def __init__(
        self,
        num_ensemble: int,
        hidden_dim: int,
        num_bins: int,
        min_v: float,
        max_v: float,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.w = EnsembleUnitLinear(num_ensemble, hidden_dim, num_bins, device=device)
        self.bias = nn.Parameter(torch.zeros(num_ensemble, num_bins, device=device))
        self.register_buffer(
            "bin_values",
            torch.linspace(
                min_v, max_v, steps=num_bins, dtype=torch.float32, device=device
            ).view(1, 1, -1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.w(x) + self.bias.unsqueeze(1)
        log_prob = F.log_softmax(logits, dim=-1)
        values = torch.sum(torch.exp(log_prob) * self.bin_values, dim=-1)
        return values, log_prob


class FlashSACDoubleCritic(nn.Module):
    """Fused twin categorical distributional critic ``(2, B, num_bins)``."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        num_bins: int = 101,
        min_v: float = -5.0,
        max_v: float = 5.0,
        num_qs: int = 2,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.num_qs = num_qs
        self.num_bins = num_bins
        self.min_v = min_v
        self.max_v = max_v
        in_dim = obs_dim + action_dim
        self.embedder = EnsembleFlashSACEmbedder(
            num_qs, in_dim, hidden_dim, device=device
        )
        self.encoder = nn.ModuleList(
            [
                EnsembleFlashSACBlock(num_qs, hidden_dim, device=device)
                for _ in range(num_blocks)
            ]
        )
        self.post_norm = EnsembleUnitRMSNorm(num_qs, hidden_dim, device=device)
        self.predictor = EnsembleCategoricalValue(
            num_ensemble=num_qs,
            hidden_dim=hidden_dim,
            num_bins=num_bins,
            min_v=min_v,
            max_v=max_v,
            device=device,
        )
        self._ens_weights = [
            m.weight for m in self.modules() if isinstance(m, EnsembleUnitLinear)
        ]
        self._other_norm_modules = [
            m
            for m in self.modules()
            if hasattr(m, "normalize_parameters")
            and m is not self
            and not isinstance(m, EnsembleUnitLinear)
        ]
        self.normalize_parameters()

    def forward(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        training: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat((observations, actions), dim=-1)
        x = x.unsqueeze(0).expand(self.num_qs, -1, -1)
        x = self.embedder(x, training=training)
        for block in self.encoder:
            x = block(x, training=training)
        x = self.post_norm(x)
        return self.predictor(x)

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        for w in self._ens_weights:
            w.copy_(F.normalize(w, dim=-1, eps=1e-8))
        for mod in self._other_norm_modules:
            mod.normalize_parameters()  # type: ignore[operator]


class FlashSACTemperature(nn.Module):
    """Learnable SAC entropy temperature ``exp(log_temp)``."""

    def __init__(
        self,
        initial_value: float = 0.01,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.log_temp = nn.Parameter(
            torch.tensor([math.log(initial_value)], dtype=torch.float32, device=device)
        )

    def forward(self) -> torch.Tensor:
        return torch.exp(self.log_temp)


class ZetaNoiseSampler(nn.Module):
    """Per-environment truncated-Zeta action-noise repetition without host syncs."""

    zeta_cdf: torch.Tensor
    cached_noise: torch.Tensor
    cur_count: torch.Tensor
    cur_n: torch.Tensor

    def __init__(
        self,
        num_envs: int,
        action_dim: int,
        zeta_mu: float = 2.0,
        zeta_max: int = 16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if zeta_max < 1:
            raise ValueError("zeta_max must be >= 1")
        ns = torch.arange(1, zeta_max + 1, dtype=torch.float32, device=device)
        pmf = ns.pow(-zeta_mu)
        cdf = torch.cumsum(pmf / pmf.sum(), dim=0)
        cdf[-1] = 1.0
        self.num_envs = num_envs
        self.action_dim = action_dim
        self.register_buffer("zeta_cdf", cdf)
        self.register_buffer(
            "cached_noise", torch.randn(num_envs, action_dim, device=device)
        )
        self.register_buffer(
            "cur_count", torch.zeros(num_envs, dtype=torch.int32, device=device)
        )
        self.register_buffer(
            "cur_n", torch.ones(num_envs, dtype=torch.int32, device=device)
        )

    @torch.no_grad()
    def sample(
        self,
        actor: FlashSACActor,
        observations: torch.Tensor,
        dones: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> torch.Tensor:
        if deterministic:
            return actor.deterministic_action(observations)
        mean, std = actor.get_mean_and_std(observations, training=False)
        reinit = (self.cur_count == 0) | (self.cur_count >= self.cur_n)
        if dones is not None:
            reinit = reinit | (dones.view(-1) > 0)
        u = torch.rand(self.num_envs, 1, device=observations.device)
        new_n = (u > self.zeta_cdf.unsqueeze(0)).sum(dim=-1).to(torch.int32) + 1
        new_noise = torch.randn_like(mean)
        reinit_col = reinit.unsqueeze(-1)
        self.cached_noise.copy_(torch.where(reinit_col, new_noise, self.cached_noise))
        self.cur_n.copy_(torch.where(reinit, new_n, self.cur_n))
        next_count = torch.where(
            reinit, torch.zeros_like(self.cur_count), self.cur_count
        )
        self.cur_count.copy_(next_count + 1)
        return torch.tanh(mean + std * self.cached_noise)
