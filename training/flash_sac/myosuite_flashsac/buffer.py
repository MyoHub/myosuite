# Copyright (c) 2026 Holiday Robotics
# Copyright (c) 2025 Younggyo Seo
# Copyright (c) 2024 LeanRL developers
# Licensed under the MIT License (see training/flash_sac/LICENSE).
# RewardNormalizer adapted from https://github.com/Holiday-Robot/FlashSAC
# (flash_rl/agents/utils/reward_normalization.py). SimpleReplayBuffer adapted from
# https://github.com/younggyoseo/FastTD3 (fast_td3/fast_td3_utils.py) and LeanRL.
"""Vectorised n-step replay buffer and adaptive return-based RewardNormalizer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn


class RewardNormalizer(nn.Module):
    """Adaptive discounted-return variance & max-return reward scaler from FlashSAC."""

    g_r: torch.Tensor
    g_r_max: torch.Tensor
    rms_mean: torch.Tensor
    rms_var: torch.Tensor
    rms_count: torch.Tensor

    def __init__(
        self,
        num_envs: int,
        gamma: float = 0.99,
        g_max: float = 5.0,
        eps: float = 1e-8,
        rms_eps: float = 1e-4,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.g_max = float(g_max)
        self.eps = float(eps)
        self.rms_eps = float(rms_eps)
        self.register_buffer(
            "g_r", torch.zeros(num_envs, dtype=torch.float32, device=device)
        )
        self.register_buffer(
            "g_r_max", torch.zeros((), dtype=torch.float32, device=device)
        )
        self.register_buffer(
            "rms_mean", torch.zeros((), dtype=torch.float32, device=device)
        )
        self.register_buffer(
            "rms_var", torch.ones((), dtype=torch.float32, device=device)
        )
        self.register_buffer(
            "rms_count", torch.zeros((), dtype=torch.float32, device=device)
        )

    @torch.no_grad()
    def update(self, rewards: torch.Tensor, dones: torch.Tensor) -> None:
        """Update running return statistics from one vectorised ``(num_envs,)`` step."""
        done_f = (dones > 0).float()
        new_g = self.gamma * (1.0 - done_f) * self.g_r + rewards.float()
        self.g_r.copy_(new_g)
        self.g_r_max.copy_(torch.maximum(self.g_r_max, torch.max(torch.abs(new_g))))

        sample_mean = new_g.mean()
        sample_var = new_g.var(unbiased=False)
        sample_count = float(new_g.numel())
        delta = sample_mean - self.rms_mean
        total_count = self.rms_count + sample_count
        ratio = sample_count / total_count
        new_mean = self.rms_mean + delta * ratio
        m_a = self.rms_var * (self.rms_count + self.rms_eps)
        m_b = sample_var * sample_count
        m2 = m_a + m_b + delta.square() * self.rms_count * ratio
        self.rms_mean.copy_(new_mean)
        self.rms_var.copy_(m2 / total_count)
        self.rms_count.copy_(total_count)

    @torch.no_grad()
    def scale(self, rewards: torch.Tensor) -> torch.Tensor:
        """Normalize a batch of rewards using running return variance and ``g_max``."""
        var_denom = torch.sqrt(self.rms_var + self.eps)
        min_denom = self.g_r_max / self.g_max
        denom = torch.maximum(var_denom, min_denom).clamp_min(self.eps)
        return rewards / denom


class SimpleReplayBuffer(nn.Module):
    """Circular per-environment replay buffer supporting n-step returns and truncations."""

    def __init__(
        self,
        n_env: int,
        buffer_size: int,
        n_obs: int,
        n_act: int,
        n_steps: int = 1,
        gamma: float = 0.99,
        device: torch.device | str | None = None,
        obs_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.n_env = n_env
        self.buffer_size = buffer_size
        self.n_obs = n_obs
        self.n_act = n_act
        self.n_steps = n_steps
        self.gamma = gamma
        self.device = device
        self.obs_dtype = obs_dtype

        self.observations = torch.zeros(
            (n_env, buffer_size, n_obs), device=device, dtype=obs_dtype
        )
        self.next_observations = torch.zeros(
            (n_env, buffer_size, n_obs), device=device, dtype=obs_dtype
        )
        self.actions = torch.zeros(
            (n_env, buffer_size, n_act), device=device, dtype=obs_dtype
        )
        self.rewards = torch.zeros(
            (n_env, buffer_size), device=device, dtype=torch.float32
        )
        self.dones = torch.zeros((n_env, buffer_size), device=device, dtype=torch.long)
        self.truncations = torch.zeros(
            (n_env, buffer_size), device=device, dtype=torch.long
        )
        self.ptr = 0

    @torch.no_grad()
    def extend(self, transition: Mapping[str, Any]) -> None:
        """Append one vectorised step ``(n_env, ...)`` into the circular buffer."""
        nxt = transition["next"]
        pos = self.ptr % self.buffer_size
        self.observations[:, pos] = transition["observations"].to(self.obs_dtype)
        self.actions[:, pos] = transition["actions"].to(self.obs_dtype)
        self.rewards[:, pos] = nxt["rewards"]
        self.dones[:, pos] = nxt["dones"]
        self.truncations[:, pos] = nxt["truncations"]
        self.next_observations[:, pos] = nxt["observations"].to(self.obs_dtype)
        self.ptr += 1

    @torch.no_grad()
    def sample(self, batch_per_env: int) -> dict[str, Any]:
        """Sample ``n_env * batch_per_env`` transitions with n-step discounted returns."""
        if self.n_steps == 1:
            indices = torch.randint(
                0,
                min(self.buffer_size, self.ptr),
                (self.n_env, batch_per_env),
                device=self.device,
            )
            obs_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_obs)
            act_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_act)
            observations = (
                torch.gather(self.observations, 1, obs_indices)
                .reshape(self.n_env * batch_per_env, self.n_obs)
                .float()
            )
            next_observations = (
                torch.gather(self.next_observations, 1, obs_indices)
                .reshape(self.n_env * batch_per_env, self.n_obs)
                .float()
            )
            actions = (
                torch.gather(self.actions, 1, act_indices)
                .reshape(self.n_env * batch_per_env, self.n_act)
                .float()
            )
            rewards = torch.gather(self.rewards, 1, indices).reshape(
                self.n_env * batch_per_env
            )
            dones = torch.gather(self.dones, 1, indices).reshape(
                self.n_env * batch_per_env
            )
            truncations = torch.gather(self.truncations, 1, indices).reshape(
                self.n_env * batch_per_env
            )
            effective_n_steps = torch.ones_like(dones, dtype=torch.float32)
        else:
            current_pos = self.ptr % self.buffer_size
            curr_truncations: torch.Tensor | None = None
            if self.ptr >= self.buffer_size:
                curr_truncations = self.truncations[:, current_pos - 1].clone()
                self.truncations[:, current_pos - 1] = (
                    curr_truncations.bool() | ~self.dones[:, current_pos - 1].bool()
                ).long()
                indices = torch.randint(
                    0,
                    self.buffer_size,
                    (self.n_env, batch_per_env),
                    device=self.device,
                )
            else:
                max_start_idx = max(1, self.ptr - self.n_steps + 1)
                indices = torch.randint(
                    0,
                    max_start_idx,
                    (self.n_env, batch_per_env),
                    device=self.device,
                )

            obs_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_obs)
            act_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_act)
            observations = (
                torch.gather(self.observations, 1, obs_indices)
                .reshape(self.n_env * batch_per_env, self.n_obs)
                .float()
            )
            actions = (
                torch.gather(self.actions, 1, act_indices)
                .reshape(self.n_env * batch_per_env, self.n_act)
                .float()
            )

            seq_offsets = torch.arange(self.n_steps, device=self.device).view(1, 1, -1)
            all_indices = (indices.unsqueeze(-1) + seq_offsets) % self.buffer_size

            all_rewards = torch.gather(
                self.rewards.unsqueeze(-1).expand(-1, -1, self.n_steps), 1, all_indices
            )
            all_dones = torch.gather(
                self.dones.unsqueeze(-1).expand(-1, -1, self.n_steps), 1, all_indices
            )
            all_truncations = torch.gather(
                self.truncations.unsqueeze(-1).expand(-1, -1, self.n_steps),
                1,
                all_indices,
            )

            stop_flags = ((all_dones > 0) | (all_truncations > 0)).float()
            stop_shifted = torch.cat(
                [torch.zeros_like(stop_flags[:, :, :1]), stop_flags[:, :, :-1]], dim=2
            )
            done_masks = torch.cumprod(1.0 - stop_shifted, dim=2)
            effective_n_steps_2d = done_masks.sum(dim=2)

            discounts = torch.pow(
                self.gamma, torch.arange(self.n_steps, device=self.device)
            )
            n_step_rewards = (all_rewards * done_masks * discounts.view(1, 1, -1)).sum(
                dim=2
            )

            first_done = torch.argmax((all_dones > 0).float(), dim=2)
            first_trunc = torch.argmax((all_truncations > 0).float(), dim=2)
            first_done = torch.where(
                all_dones.sum(dim=2) == 0, self.n_steps - 1, first_done
            )
            first_trunc = torch.where(
                all_truncations.sum(dim=2) == 0, self.n_steps - 1, first_trunc
            )
            final_indices = torch.minimum(first_done, first_trunc)
            final_next_obs_indices = torch.gather(
                all_indices, 2, final_indices.unsqueeze(-1)
            ).squeeze(-1)

            final_next_observations = self.next_observations.gather(
                1, final_next_obs_indices.unsqueeze(-1).expand(-1, -1, self.n_obs)
            ).float()
            final_dones = self.dones.gather(1, final_next_obs_indices)
            final_truncations = self.truncations.gather(1, final_next_obs_indices)

            rewards = n_step_rewards.reshape(self.n_env * batch_per_env)
            dones = final_dones.reshape(self.n_env * batch_per_env)
            truncations = final_truncations.reshape(self.n_env * batch_per_env)
            effective_n_steps = effective_n_steps_2d.reshape(self.n_env * batch_per_env)
            next_observations = final_next_observations.reshape(
                self.n_env * batch_per_env, self.n_obs
            )

            if curr_truncations is not None:
                self.truncations[:, current_pos - 1] = curr_truncations

        return {
            "observations": observations,
            "actions": actions,
            "next": {
                "rewards": rewards,
                "dones": dones,
                "truncations": truncations,
                "observations": next_observations,
                "effective_n_steps": effective_n_steps,
            },
        }
