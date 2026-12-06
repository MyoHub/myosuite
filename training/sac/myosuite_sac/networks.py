# Copyright (c) 2026 FastDSAC authors and EIT-EAST-Lab (Dimension-wise Entropy Modulation
# actor and twin continuous Gaussian distributional critic adapted under MIT License; see
# training/sac/LICENSE).
# Copyright (c) 2026 Holiday Robotics (hyperspherical RMS feature normalization and
# truncated-Zeta action-noise repetition adapted under MIT License; see training/sac/LICENSE).
# Copyright (c) MyoSuite Authors (unified musculoskeletal SAC architecture licensed under
# Apache-2.0).
"""Hyperspherical-bottleneck DEM actor, twin Gaussian distributional critic, and Zeta noise."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def safe_tanh_log_det_jacobian(x: torch.Tensor) -> torch.Tensor:
    """Numerically stable ``log(1 - tanh(x)^2)`` transform correction."""
    return 2.0 * (math.log(2.0) - x - F.softplus(-2.0 * x))


class HypersphereNorm(nn.Module):
    """Project last-dimension features onto the ``sqrt(d)``-hypersphere (ONNX-native)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)


class _BatchedLinear(nn.Module):
    """Batched ``(K, B, in_dim) -> (K, B, out_dim)`` linear layer using ``torch.baddbmm``."""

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
        self.zeta_max = zeta_max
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
    def sample_noise(self, dones: torch.Tensor | None = None) -> torch.Tensor:
        """Return ``(num_envs, action_dim)`` noise with heavy-tailed Zeta step persistence."""
        if self.zeta_max == 1:
            return torch.randn_like(self.cached_noise)
        reinit = (self.cur_count == 0) | (self.cur_count >= self.cur_n)
        if dones is not None:
            reinit = reinit | (dones.view(-1) > 0)
        u = torch.rand(self.num_envs, 1, device=self.cached_noise.device)
        new_n = (u > self.zeta_cdf.unsqueeze(0)).sum(dim=-1).to(torch.int32) + 1
        new_noise = torch.randn_like(self.cached_noise)
        reinit_col = reinit.unsqueeze(-1)
        self.cached_noise.copy_(torch.where(reinit_col, new_noise, self.cached_noise))
        self.cur_n.copy_(torch.where(reinit, new_n, self.cur_n))
        next_count = torch.where(
            reinit, torch.zeros_like(self.cur_count), self.cur_count
        )
        self.cur_count.copy_(next_count + 1)
        return self.cached_noise


class SACActor(nn.Module):
    """Tapered MLP + hyperspherical bottleneck actor with Dimension-wise Entropy Modulation."""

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
        init_std: float = 0.35,
        log_std_min: float = -10.0,
        log_std_max: float = 2.0,
        use_dem: bool = True,
        dem_temperature: float = 1.0,
        dem_logit_clip: float = 3.0,
        use_hypersphere_norm: bool = True,
        scale_min: float = 0.5,
        scale_max: float = 1.5,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if dem_temperature <= 0.0:
            raise ValueError("dem_temperature must be positive")
        if dem_logit_clip <= 0.0:
            raise ValueError("dem_logit_clip must be positive")
        if not (log_std_min < log_std_max):
            raise ValueError("Expected log_std_min < log_std_max")
        if not (math.exp(log_std_min) < float(init_std) < math.exp(log_std_max)):
            raise ValueError(
                f"Expected exp(log_std_min) < init_std < exp(log_std_max), got init_std={init_std}"
            )
        self.n_obs = n_obs
        self.n_act = n_act
        self.num_envs = num_envs
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.use_dem = bool(use_dem)
        self.dem_temperature = float(dem_temperature)
        self.dem_logit_clip = float(dem_logit_clip)

        h1 = hidden_dim
        h2 = max(32, hidden_dim // 2)
        h3 = max(16, hidden_dim // 4, min(256, n_act))
        self.net = nn.Sequential(
            nn.Linear(n_obs, h1, device=device),
            nn.ReLU(inplace=True),
            nn.Linear(h1, h2, device=device),
            nn.ReLU(inplace=True),
            nn.Linear(h2, h3, device=device),
            HypersphereNorm(h3) if use_hypersphere_norm else nn.Identity(),
            nn.SiLU(),
        )
        out_mult = 3 if self.use_dem else 2
        self.fc_out = nn.Linear(h3, n_act * out_mult, device=device)
        target_log_std = math.log(float(init_std))
        frac = (target_log_std - self.log_std_min) / (
            self.log_std_max - self.log_std_min
        )
        tanh_target = min(max(2.0 * frac - 1.0, -0.999), 0.999)
        raw_std_bias = 0.5 * math.log((1.0 + tanh_target) / (1.0 - tanh_target))
        with torch.no_grad():
            nn.init.normal_(self.fc_out.weight, 0.0, init_scale)
            nn.init.constant_(self.fc_out.bias, 0.0)
            self.fc_out.bias[n_act : 2 * n_act].fill_(raw_std_bias)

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

    def _compute_explr_weights(
        self,
        explr_logits: torch.Tensor,
        scale_multiplier: torch.Tensor | None = None,
    ) -> torch.Tensor:
        clip_v = self.dem_logit_clip
        scaled = torch.clamp(explr_logits / self.dem_temperature, -clip_v, clip_v)
        if scale_multiplier is not None:
            scaled = torch.clamp(scaled * scale_multiplier, -clip_v, clip_v)
        return torch.softmax(scaled, dim=-1) * float(self.n_act)

    def get_mean_and_std(
        self,
        obs: torch.Tensor,
        scale_multiplier: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``float32`` pre-tanh Gaussian ``(mean, std)`` from ``obs``."""
        h = self.net(obs)
        with torch.autocast(device_type=h.device.type, enabled=False):
            out = self.fc_out(h.float())
        if self.use_dem:
            mean, raw_log_std, explr_logits = torch.chunk(out, 3, dim=-1)
            explr_w: torch.Tensor | float = self._compute_explr_weights(
                explr_logits, scale_multiplier=scale_multiplier
            )
        else:
            mean, raw_log_std = torch.chunk(out, 2, dim=-1)
            explr_w = 1.0
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (
            torch.tanh(raw_log_std) + 1.0
        )
        std = (explr_w * torch.exp(log_std)).clamp_min(1e-6)
        return mean, std

    def deterministic_action(self, obs: torch.Tensor) -> torch.Tensor:
        """Compute deterministic ``[-1, 1]`` ``tanh(mean)`` actions in ``float32``."""
        h = self.net(obs)
        if torch.jit.is_tracing():
            mean = self.fc_out(h)[..., : self.n_act]
        else:
            with torch.autocast(device_type=h.device.type, enabled=False):
                mean = self.fc_out(h.float())[..., : self.n_act]
        return torch.tanh(mean)

    def forward(
        self, obs: torch.Tensor, noise: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample reparameterised ``[-1, 1]`` actions and ``float32`` log-probabilities.

        Args:
            obs: Observations.
            noise: Standard normal noise of the sample (``None``: drawn here from the global
                random state).
        """
        mean, std = self.get_mean_and_std(obs)
        eps = torch.randn_like(mean) if noise is None else noise.to(mean.dtype)
        raw_action = mean + std * eps
        action = torch.tanh(raw_action)
        var = std * std
        norm_log_prob = -0.5 * (
            ((raw_action - mean) ** 2) / (var + 1e-12)
            + 2.0 * torch.log(std)
            + math.log(2.0 * math.pi)
        )
        log_prob = (norm_log_prob - safe_tanh_log_det_jacobian(raw_action)).sum(dim=-1)
        return action, log_prob

    @torch.no_grad()
    def explore(
        self,
        obs: torch.Tensor,
        noise_sampler: ZetaNoiseSampler | None = None,
        dones: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> torch.Tensor:
        """Sample rollout actions on-device.

        ``self.expl_scales`` modulates per-actuator DEM softmax concentration when
        ``use_dem=True``, and directly scales the per-environment Gaussian exploration
        radius when ``use_dem=False``.
        """
        if deterministic:
            return self.deterministic_action(obs)
        if dones is not None:
            done_mask = (dones.view(-1, 1) > 0).to(self.expl_scales.dtype)
            fresh_scales = (
                torch.rand_like(self.expl_scales) * (self.scale_max - self.scale_min)
                + self.scale_min
            )
            self.expl_scales.copy_(
                self.expl_scales * (1.0 - done_mask) + fresh_scales * done_mask
            )
        mean, std = self.get_mean_and_std(obs, scale_multiplier=self.expl_scales)
        noise = (
            noise_sampler.sample_noise(dones=dones)
            if noise_sampler is not None
            else torch.randn_like(mean)
        )
        if not self.use_dem:
            std = std * self.expl_scales
        return torch.tanh(mean + std * noise)


class GaussianDistCritic(nn.Module):
    """Fused twin continuous Gaussian distributional critic with hyperspherical bottleneck."""

    def __init__(
        self,
        n_obs: int,
        n_act: int,
        hidden_dim: int = 1024,
        use_hypersphere_norm: bool = True,
        std_bias: float = 1e-6,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        in_dim = n_obs + n_act
        h1 = hidden_dim
        h2 = max(32, hidden_dim // 2)
        h3 = max(16, hidden_dim // 4)
        self.std_bias = float(std_bias)
        self.fc1 = _BatchedLinear(2, in_dim, h1, device=device)
        self.act1 = nn.ReLU(inplace=True)
        self.fc2 = _BatchedLinear(2, h1, h2, device=device)
        self.act2 = nn.ReLU(inplace=True)
        self.fc3 = _BatchedLinear(2, h2, h3, device=device)
        self.post_norm: nn.Module = (
            HypersphereNorm(h3) if use_hypersphere_norm else nn.Identity()
        )
        self.act3 = nn.SiLU()
        self.fc_out = _BatchedLinear(2, h3, 2, device=device)

    def forward_stacked(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(means, stds)`` each of shape ``(2, B)``."""
        x = torch.cat((obs, actions), dim=-1).unsqueeze(0).expand(2, -1, -1)
        x = self.act1(self.fc1(x))
        x = self.act2(self.fc2(x))
        x = self.act3(self.post_norm(self.fc3(x)))
        with torch.autocast(device_type=x.device.type, enabled=False):
            out = self.fc_out(x.float())
        means = out[:, :, 0]
        stds = F.softplus(out[:, :, 1]) + self.std_bias
        return means, stds

    def forward(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return twin ``(mean, std)`` Gaussian Q-distribution tensors of shape ``(B, 2)``."""
        means, stds = self.forward_stacked(obs, actions)
        q1 = torch.stack((means[0], stds[0]), dim=-1)
        q2 = torch.stack((means[1], stds[1]), dim=-1)
        return q1, q2
