# Copyright (c) 2025 Younggyo Seo
# Licensed under the MIT License (see training/td3/LICENSE).
# Adapted from https://github.com/younggyoseo/FastTD3 (fast_td3/fast_td3_utils.py) for MyoSuite.
"""Return-based reward scaling of FastTD3, which keeps returns inside the critic's support."""

from __future__ import annotations

import torch
import torch.nn as nn

from myosuite_training.buffer import EmpiricalNormalization


class RewardNormalizer(nn.Module):
    """Divide rewards by the running std of the discounted return.

    The divisor is at least ``max|G| / g_max``. This is a heuristic that keeps scaled
    returns near ``[-g_max, g_max]`` across reward magnitudes; it is not a bound (the
    tracked return can underestimate the discounted return of a later state).

    Args:
        num_envs: Number of parallel environments.
        gamma: Discount of the tracked return.
        g_max: Bound on the scaled return; set it to the critic's ``min(|v_min|, |v_max|)``.
        device: Device of the statistics.
        epsilon: Added to the std before dividing.
    """

    G: torch.Tensor
    G_r_max: torch.Tensor

    def __init__(
        self,
        num_envs: int,
        gamma: float,
        g_max: float,
        device: torch.device | str | None = None,
        epsilon: float = 1e-8,
    ) -> None:
        super().__init__()
        self.register_buffer("G", torch.zeros(num_envs, device=device))
        self.register_buffer("G_r_max", torch.zeros((), device=device))
        self.G_rms = EmpiricalNormalization(shape=1, device=device)
        self.gamma = gamma
        self.g_max = g_max
        self.epsilon = epsilon

    @torch.no_grad()
    def update_stats(self, rewards: torch.Tensor, dones: torch.Tensor) -> None:
        """Advance the per-environment discounted returns by one step.

        Args:
            rewards: Raw rewards ``(num_envs,)``.
            dones: Episode ends ``(num_envs,)``; as upstream, a done step restarts the
                return from its own reward.
        """
        self.G.mul_(self.gamma * (1.0 - dones.float())).add_(rewards)
        self.G_rms.update(self.G.view(-1, 1))
        self.G_r_max.copy_(torch.maximum(self.G_r_max, self.G.abs().max()))

    def forward(self, rewards: torch.Tensor) -> torch.Tensor:
        """Scale ``rewards`` (any shape) by the current divisor."""
        denominator = torch.maximum(
            self.G_rms.std[0] + self.epsilon, self.G_r_max / self.g_max
        )
        return rewards / denominator
