# Copyright (c) 2025 Younggyo Seo
# Licensed under the MIT License (see training/td3/LICENSE).
# Adapted from https://github.com/younggyoseo/FastTD3 (fast_td3/fast_td3.py) for MyoSuite.
"""Deterministic actor and distributional (C51) twin critic of FastTD3 (Seo et al., 2025)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class DistributionalQNetwork(nn.Module):
    """Categorical (C51) Q-network over a fixed value support ``[v_min, v_max]``.

    Args:
        n_obs: Observation dimension.
        n_act: Action dimension.
        num_atoms: Number of support atoms.
        v_min: Lowest representable return.
        v_max: Highest representable return.
        hidden_dim: Width of the first hidden layer (then ``/2`` and ``/4``).
        device: Parameter device.
    """

    def __init__(
        self,
        n_obs: int,
        n_act: int,
        num_atoms: int,
        v_min: float,
        v_max: float,
        hidden_dim: int,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_obs + n_act, hidden_dim, device=device),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2, device=device),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 4, device=device),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, num_atoms, device=device),
        )
        self.v_min = v_min
        self.v_max = v_max
        self.num_atoms = num_atoms

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Return atom logits ``(batch, num_atoms)``."""
        return self.net(torch.cat([obs, actions], dim=1))

    def projection(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        bootstrap: torch.Tensor,
        discount: torch.Tensor,
        q_support: torch.Tensor,
    ) -> torch.Tensor:
        """Project the target distribution of ``r + bootstrap * discount * Z`` onto the support.

        Args:
            obs: Next observations.
            actions: Next (smoothed target-policy) actions.
            rewards: (n-step) rewards, shape ``(batch,)``.
            bootstrap: ``1`` where the return continues past the window, else ``0``.
            discount: ``gamma ** n`` per sample.
            q_support: Support atoms ``(num_atoms,)``.

        Returns:
            Projected probabilities ``(batch, num_atoms)``.
        """
        delta_z = (self.v_max - self.v_min) / (self.num_atoms - 1)
        batch_size = rewards.shape[0]

        target_z = (
            rewards.unsqueeze(1)
            + bootstrap.unsqueeze(1) * discount.unsqueeze(1) * q_support
        ).clamp(self.v_min, self.v_max)
        # Clamp so float rounding at v_max cannot index past the last atom.
        b = ((target_z - self.v_min) / delta_z).clamp(0.0, self.num_atoms - 1)
        lower = torch.floor(b).long()
        upper = torch.ceil(b).long()

        # When b lands exactly on an atom, split its mass to a neighbour so none is lost.
        is_int = lower == upper
        l_mask = is_int & (lower > 0)
        u_mask = is_int & (lower == 0)
        lower = torch.where(l_mask, lower - 1, lower)
        upper = torch.where(u_mask, upper + 1, upper)

        next_dist = F.softmax(self.forward(obs, actions), dim=1)
        proj_dist = torch.zeros_like(next_dist)
        offset = (
            torch.arange(batch_size, device=rewards.device).unsqueeze(1)
            * self.num_atoms
        ).expand(batch_size, self.num_atoms)
        proj_dist.view(-1).index_add_(
            0, (lower + offset).view(-1), (next_dist * (upper.float() - b)).view(-1)
        )
        proj_dist.view(-1).index_add_(
            0, (upper + offset).view(-1), (next_dist * (b - lower.float())).view(-1)
        )
        return proj_dist


class Critic(nn.Module):
    """Twin distributional critic sharing one value support.

    Args:
        n_obs: Observation dimension.
        n_act: Action dimension.
        num_atoms: Number of support atoms.
        v_min: Lowest representable return.
        v_max: Highest representable return.
        hidden_dim: Width of the first hidden layer.
        device: Parameter device.
    """

    q_support: torch.Tensor

    def __init__(
        self,
        n_obs: int,
        n_act: int,
        num_atoms: int = 101,
        v_min: float = -10.0,
        v_max: float = 10.0,
        hidden_dim: int = 512,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if num_atoms < 2 or not v_min < v_max:
            raise ValueError(
                f"Expected num_atoms >= 2 and v_min < v_max, got {num_atoms}, [{v_min}, {v_max}]"
            )
        self.qnet1 = DistributionalQNetwork(
            n_obs, n_act, num_atoms, v_min, v_max, hidden_dim, device=device
        )
        self.qnet2 = DistributionalQNetwork(
            n_obs, n_act, num_atoms, v_min, v_max, hidden_dim, device=device
        )
        self.register_buffer(
            "q_support", torch.linspace(v_min, v_max, num_atoms, device=device)
        )

    def forward(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the atom logits of both critics."""
        return self.qnet1(obs, actions), self.qnet2(obs, actions)

    def projection(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        bootstrap: torch.Tensor,
        discount: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Projected target distributions of both critics; see :meth:`DistributionalQNetwork.projection`."""
        return (
            self.qnet1.projection(
                obs, actions, rewards, bootstrap, discount, self.q_support
            ),
            self.qnet2.projection(
                obs, actions, rewards, bootstrap, discount, self.q_support
            ),
        )

    def get_value(self, probs: torch.Tensor) -> torch.Tensor:
        """Expected value ``(batch,)`` of atom probabilities ``(batch, num_atoms)``."""
        return torch.sum(probs * self.q_support, dim=1)


class Actor(nn.Module):
    """Deterministic tanh actor with per-environment exploration noise scales.

    Each environment draws its Gaussian noise scale from ``U(std_min, std_max)`` and
    redraws it when its episode ends, so the batch explores at several noise levels.

    Args:
        n_obs: Observation dimension.
        n_act: Action dimension.
        num_envs: Number of parallel environments.
        init_scale: Std of the output layer's initial weights.
        hidden_dim: Width of the first hidden layer (then ``/2`` and ``/4``).
        std_min: Lowest exploration noise scale.
        std_max: Highest exploration noise scale.
        device: Parameter device.
    """

    noise_scales: torch.Tensor
    std_min: torch.Tensor
    std_max: torch.Tensor

    def __init__(
        self,
        n_obs: int,
        n_act: int,
        num_envs: int,
        init_scale: float = 0.01,
        hidden_dim: int = 512,
        std_min: float = 0.001,
        std_max: float = 0.4,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if not 0.0 <= std_min <= std_max:
            raise ValueError(
                f"Expected 0 <= std_min <= std_max, got {std_min}, {std_max}"
            )
        self.n_act = n_act
        self.n_envs = num_envs
        self.net = nn.Sequential(
            nn.Linear(n_obs, hidden_dim, device=device),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2, device=device),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 4, device=device),
            nn.ReLU(),
        )
        self.fc_mu = nn.Sequential(
            nn.Linear(hidden_dim // 4, n_act, device=device),
            nn.Tanh(),
        )
        nn.init.normal_(self.fc_mu[0].weight, 0.0, init_scale)
        nn.init.constant_(self.fc_mu[0].bias, 0.0)

        noise_scales = (
            torch.rand(num_envs, 1, device=device) * (std_max - std_min) + std_min
        )
        self.register_buffer("noise_scales", noise_scales)
        self.register_buffer("std_min", torch.as_tensor(std_min, device=device))
        self.register_buffer("std_max", torch.as_tensor(std_max, device=device))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Deterministic action in ``[-1, 1]`` for normalized observations."""
        return self.fc_mu(self.net(obs))

    def explore(
        self, obs: torch.Tensor, dones: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Noisy exploration action in ``[-1, 1]``.

        Args:
            obs: Normalized observations ``(num_envs, n_obs)``.
            dones: Episode ends of the previous step; those environments redraw their noise scale.

        Returns:
            Actions ``(num_envs, n_act)``.
        """
        if dones is not None and bool((dones > 0).any()):
            new_scales = (
                torch.rand(self.n_envs, 1, device=obs.device)
                * (self.std_max - self.std_min)
                + self.std_min
            )
            self.noise_scales.copy_(
                torch.where(dones.view(-1, 1) > 0, new_scales, self.noise_scales)
            )
        act = self(obs)
        return (act + torch.randn_like(act) * self.noise_scales).clamp(-1.0, 1.0)


class SymmetricActor(Actor):
    """Actor whose policy is equivariant to a left-right reflection of the environment.

    The raw output is the mean of the network's response to the observation and the
    mirrored response to the mirrored observation, so ``pi(M o) = P pi(o)`` holds exactly
    for the map ``(M, P)``. It expects normalized observations whose statistics are mirror
    symmetric (the trainer updates the normalizer with both an observation and its mirror).

    Args:
        obs_index: Mirrored observation source indices.
        obs_sign: Mirrored observation signs.
        act_index: Mirrored action source indices.
        **kwargs: Arguments of :class:`Actor`.
    """

    def __init__(
        self,
        obs_index: torch.Tensor,
        obs_sign: torch.Tensor,
        act_index: torch.Tensor,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.register_buffer("obs_index", obs_index.clone())
        self.register_buffer("obs_sign", obs_sign.clone())
        self.register_buffer("act_index", act_index.clone())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Mirror-equivariant action in ``[-1, 1]`` for normalized observations."""
        both = self.net(torch.cat([obs, obs[:, self.obs_index] * self.obs_sign]))
        raw = self.fc_mu[0](both)
        n = obs.shape[0]
        return torch.tanh(0.5 * (raw[:n] + raw[n:][:, self.act_index]))
