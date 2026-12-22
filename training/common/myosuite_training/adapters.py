# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Tensor vector-environment adapter over ``myosuite.make_env`` for CPU and ``mjlab``.

Moved from ``training/sac/myosuite_sac/env.py`` (``feat/training-sac`` at c9b7a7a1, not
yet on ``dev``) so off-policy methods can share one copy of the terminal-observation,
time-out and action-bound handling.
"""

from __future__ import annotations

from typing import Any, Literal

import gymnasium as gym
import numpy as np
import torch

from myosuite import make_env
from myosuite.core.config import EnvConfig
from myosuite.utils.sb3_sweep import solved_from_info
from myosuite_training.evaluation import has_cpu_registration


def scale_unit_actions(
    actions: torch.Tensor, action_low: torch.Tensor, action_high: torch.Tensor
) -> torch.Tensor:
    """Clamp ``actions`` to ``[-1, 1]`` and map them linearly onto ``[action_low, action_high]``.

    Args:
        actions: Policy actions in ``[-1, 1]``, shape ``(..., n_act)``.
        action_low: Lower environment bounds, shape ``(n_act,)``.
        action_high: Upper environment bounds, shape ``(n_act,)``.

    Returns:
        Environment actions with the shape of ``actions``.
    """
    clamped = actions.clamp(-1.0, 1.0)
    return action_low + 0.5 * (clamped + 1.0) * (action_high - action_low)


def resolve_device(device_spec: str, backend: str) -> torch.device:
    """Resolve ``"auto"`` to ``cuda:0`` for ``mjlab`` when CUDA is available, else CPU.

    Args:
        device_spec: ``"auto"`` or any ``torch.device`` string.
        backend: ``"cpu"`` or ``"mjlab"``.

    Returns:
        The device to train on.
    """
    if device_spec != "auto":
        return torch.device(device_spec)
    if backend == "mjlab" and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def _bounds_from_term_cfg(
    cfg: Any, dim: int, unwrapped: Any, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    action_mode = getattr(cfg, "action_mode", None)
    if action_mode == "excitation":
        return (
            torch.zeros(dim, dtype=torch.float32, device=device),
            torch.ones(dim, dtype=torch.float32, device=device),
        )
    if action_mode in ("sigmoid", "direct") or (
        type(cfg).__name__ == "SARMuscleActivationActionCfg"
    ):
        return (
            torch.full((dim,), -1.0, dtype=torch.float32, device=device),
            torch.full((dim,), 1.0, dtype=torch.float32, device=device),
        )
    if hasattr(cfg, "normalize_act") and not bool(cfg.normalize_act):
        entity = unwrapped.scene[cfg.entity_name]
        ctrl_ids = entity.indexing.ctrl_ids.cpu().tolist()
        ctrl_range = unwrapped.sim.mj_model.actuator_ctrlrange[ctrl_ids]
        return (
            torch.as_tensor(ctrl_range[:, 0], dtype=torch.float32, device=device),
            torch.as_tensor(ctrl_range[:, 1], dtype=torch.float32, device=device),
        )
    if not hasattr(cfg, "action_range"):
        raise TypeError(
            f"Unsupported mjlab action term config {type(cfg).__name__}: "
            "expected action_mode='excitation', normalize_act=False, or action_range."
        )
    low_val, high_val = cfg.action_range
    return (
        torch.full((dim,), float(low_val), dtype=torch.float32, device=device),
        torch.full((dim,), float(high_val), dtype=torch.float32, device=device),
    )


def _resolve_mjlab_term_bounds(
    term: Any, unwrapped: Any, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    dim = int(term.action_dim)
    if hasattr(term, "action_map") and hasattr(term.cfg, "base"):
        base_dim = len(term.action_map.muscle_names)
        base_lo, base_hi = _bounds_from_term_cfg(
            term.cfg.base, base_dim, unwrapped, device
        )
        if dim != base_dim:
            return (
                torch.full(
                    (dim,),
                    float(base_lo.min().item()),
                    dtype=torch.float32,
                    device=device,
                ),
                torch.full(
                    (dim,),
                    float(base_hi.max().item()),
                    dtype=torch.float32,
                    device=device,
                ),
            )
        return base_lo, base_hi
    return _bounds_from_term_cfg(term.cfg, dim, unwrapped, device)


def _make_worker_env(env_id: str, task_kwargs: dict[str, Any]) -> gym.Env:
    return make_env(EnvConfig(env_id=env_id, task_kwargs=dict(task_kwargs)))


class VecEnvAdapter:
    """Vector environment exposing ``(num_envs, num_obs)`` float32 tensors to off-policy trainers.

    ``step`` takes policy actions in ``[-1, 1]``, maps them onto the environment's action
    bounds and resets finished environments itself. It returns the post-reset observation
    and, in ``infos``, the pre-reset ``terminal_obs`` and ``time_outs = truncated &
    ~terminated``. When an environment was reset, ``terminal_obs`` is a separate tensor,
    never a view of the post-reset buffer; on steps without a reset it may be the same
    tensor as the returned observation, so treat both as read-only. Backends:
    ``"cpu"`` (in-process ``sync`` or multi-process ``async`` Gymnasium) and ``"mjlab"``
    (``ManagerBasedRlEnv`` with ``auto_reset=False``).

    Args:
        env_id: Registered MyoSuite environment id.
        backend: ``"cpu"`` or ``"mjlab"``.
        num_envs: Number of parallel environments.
        device: Device of the returned tensors.
        seed: Base seed; CPU environment ``i`` is reset with ``seed + i``.
        cpu_vec_mode: ``"sync"`` (in-process) or ``"async"`` (one process per env).
        task_kwargs: Extra task keyword arguments passed to ``EnvConfig``.
    """

    def __init__(
        self,
        env_id: str,
        *,
        backend: Literal["cpu", "mjlab"] = "cpu",
        num_envs: int = 1,
        device: torch.device | str = "cpu",
        seed: int = 1,
        cpu_vec_mode: Literal["sync", "async"] = "sync",
        task_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        self.env_id = env_id
        self.backend = backend
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.seed = seed
        self.cpu_vec_mode = cpu_vec_mode
        self._task_kwargs = dict(task_kwargs) if task_kwargs else {}
        self._cpu_envs: list[Any] = []
        self._async_env: Any = None
        self._mjlab_env: Any = None

        if backend == "cpu":
            try:
                if cpu_vec_mode == "async" and num_envs > 1:
                    import functools

                    if not hasattr(gym.vector, "AutoresetMode"):
                        raise RuntimeError(
                            "cpu_vec_mode='async' requires gymnasium>=1.1 "
                            "(AutoresetMode.DISABLED); use cpu_vec_mode='sync' or "
                            "upgrade gymnasium>=1.1."
                        )
                    fns = [
                        functools.partial(_make_worker_env, env_id, self._task_kwargs)
                        for _ in range(num_envs)
                    ]
                    self._async_env = gym.vector.AsyncVectorEnv(
                        fns,
                        context="spawn",
                        autoreset_mode=gym.vector.AutoresetMode.DISABLED,
                    )
                    obs, _ = self._async_env.reset(seed=seed)
                    self.num_obs = int(obs.shape[-1])
                    single_act = self._async_env.single_action_space
                    self.num_actions = int(np.prod(single_act.shape))
                    self.action_low = torch.as_tensor(
                        single_act.low, dtype=torch.float32, device=self.device
                    )
                    self.action_high = torch.as_tensor(
                        single_act.high, dtype=torch.float32, device=self.device
                    )
                else:
                    for rank in range(num_envs):
                        env = make_env(
                            EnvConfig(
                                env_id=env_id, task_kwargs=dict(self._task_kwargs)
                            )
                        )
                        self._cpu_envs.append(env)
                        env.reset(seed=seed + rank)
                    first = self._cpu_envs[0]
                    self.num_obs = int(np.prod(first.observation_space.shape))
                    self.num_actions = int(np.prod(first.action_space.shape))
                    self.action_low = torch.as_tensor(
                        first.action_space.low, dtype=torch.float32, device=self.device
                    )
                    self.action_high = torch.as_tensor(
                        first.action_space.high, dtype=torch.float32, device=self.device
                    )
            except BaseException:
                self.close()
                raise
        elif backend == "mjlab":
            try:
                self._init_mjlab(env_id, num_envs, seed)
            except BaseException:
                self.close()
                raise
        else:
            raise ValueError(
                f"Unsupported backend {backend!r}; expected 'cpu' or 'mjlab'"
            )

    def _init_mjlab(self, env_id: str, num_envs: int, seed: int) -> None:
        from mjlab.tasks.registry import load_rl_cfg

        self._mjlab_env = make_env(
            EnvConfig(
                env_id=env_id,
                num_envs=num_envs,
                task_kwargs=dict(self._task_kwargs),
            ),
            backend="mjlab",
            device=str(self.device),
            seed=seed,
        )
        self._mjlab_actor_groups: tuple[str, ...] = tuple(
            load_rl_cfg(env_id).obs_groups["actor"]
        )
        unwrapped = self._mjlab_env.unwrapped
        if not hasattr(unwrapped.cfg, "auto_reset"):
            raise RuntimeError(
                "VecEnvAdapter needs mjlab>=1.6 (ManagerBasedRlEnvCfg.auto_reset)."
            )
        unwrapped.cfg.auto_reset = False
        obs_dict, _ = self._mjlab_env.reset(seed=seed)
        cat_obs = self._cat_mjlab_obs(obs_dict)
        self.num_obs = int(cat_obs.shape[-1])
        self.num_actions = int(unwrapped.action_manager.total_action_dim)
        cpu_bounds: tuple[torch.Tensor, torch.Tensor] | None = None
        if has_cpu_registration(env_id):
            cpu_ref = make_env(
                EnvConfig(env_id=env_id, task_kwargs=dict(self._task_kwargs))
            )
            try:
                if cpu_ref.action_space.shape == (self.num_actions,):
                    cpu_bounds = (
                        torch.as_tensor(
                            cpu_ref.action_space.low,
                            dtype=torch.float32,
                            device=self.device,
                        ),
                        torch.as_tensor(
                            cpu_ref.action_space.high,
                            dtype=torch.float32,
                            device=self.device,
                        ),
                    )
            finally:
                cpu_ref.close()
        if cpu_bounds is not None:
            self.action_low, self.action_high = cpu_bounds
        else:
            low_parts: list[torch.Tensor] = []
            high_parts: list[torch.Tensor] = []
            for term_name in unwrapped.action_manager.active_terms:
                term = unwrapped.action_manager.get_term(term_name)
                lo, hi = _resolve_mjlab_term_bounds(term, unwrapped, self.device)
                low_parts.append(lo)
                high_parts.append(hi)
            self.action_low = (
                torch.cat(low_parts)
                if low_parts
                else torch.full(
                    (self.num_actions,),
                    -1.0,
                    dtype=torch.float32,
                    device=self.device,
                )
            )
            self.action_high = (
                torch.cat(high_parts)
                if high_parts
                else torch.full(
                    (self.num_actions,),
                    1.0,
                    dtype=torch.float32,
                    device=self.device,
                )
            )

    def _cat_mjlab_obs(self, obs: Any) -> torch.Tensor:
        if isinstance(obs, torch.Tensor):
            return obs.float()
        parts = [obs[group].float() for group in self._mjlab_actor_groups]
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

    @property
    def task_kwargs(self) -> dict[str, Any]:
        """Task arguments the environments were built with; evaluation needs the same."""
        return dict(self._task_kwargs)

    @property
    def step_dt(self) -> float | None:
        """Control period of the ``mjlab`` environment (``None`` on the CPU backend)."""
        if self._mjlab_env is None:
            return None
        step_dt = getattr(self._mjlab_env.unwrapped, "step_dt", None)
        return None if step_dt is None else float(step_dt)

    def scale_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Map ``[-1, 1]`` policy actions onto the environment's action bounds."""
        return scale_unit_actions(actions, self.action_low, self.action_high)

    def reset(self, *, seed: int | None = None) -> torch.Tensor:
        """Reset all environments.

        Args:
            seed: Base seed; defaults to the constructor seed.

        Returns:
            ``(num_envs, num_obs)`` float32 observations.
        """
        base_seed = self.seed if seed is None else seed
        if self.backend == "cpu":
            if self._async_env is not None:
                obs, _ = self._async_env.reset(seed=base_seed)
                return torch.as_tensor(
                    np.asarray(obs, dtype=np.float32).reshape(self.num_envs, -1),
                    dtype=torch.float32,
                    device=self.device,
                )
            obs_list = []
            for rank, env in enumerate(self._cpu_envs):
                obs, _ = env.reset(seed=base_seed + rank)
                obs_list.append(np.asarray(obs, dtype=np.float32).reshape(-1))
            return torch.as_tensor(
                np.stack(obs_list, axis=0), dtype=torch.float32, device=self.device
            )
        obs_dict, _ = self._mjlab_env.reset(seed=base_seed)
        return self._cat_mjlab_obs(obs_dict)

    @torch.no_grad()
    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Step all environments and reset the finished ones.

        Args:
            actions: ``(num_envs, num_actions)`` policy actions in ``[-1, 1]``.

        Returns:
            ``(next_obs, rewards, dones, infos)``: post-reset observations, rewards,
            ``terminated | truncated`` as ``long``, and ``infos`` with ``terminal_obs``,
            ``time_outs`` and, on CPU, ``solved``.
        """
        env_actions = self.scale_actions(actions)
        if self.backend == "cpu":
            act_np = env_actions.detach().cpu().numpy()
            if self._async_env is not None:
                obs_arr, rew_arr, term_arr, trunc_arr, info_dict = self._async_env.step(
                    act_np
                )
                done_mask = np.logical_or(term_arr, trunc_arr)
                timeout_mask = np.logical_and(trunc_arr, ~term_arr)
                solved_np = np.zeros(self.num_envs, dtype=np.float32)
                for idx in range(self.num_envs):
                    per_info: dict[str, Any] = {}
                    if "solved" in info_dict:
                        per_info["solved"] = info_dict["solved"][idx]
                    if "rwd_dict" in info_dict and isinstance(
                        info_dict["rwd_dict"], dict
                    ):
                        rwd_s = info_dict["rwd_dict"].get("solved")
                        if rwd_s is not None:
                            per_info["rwd_dict"] = {"solved": rwd_s[idx]}
                    solved_np[idx] = float(solved_from_info(per_info))
                term_obs_np = np.asarray(obs_arr, dtype=np.float32).reshape(
                    self.num_envs, -1
                )
                next_obs_np = term_obs_np
                if bool(done_mask.any()):
                    reset_obs, _ = self._async_env.reset(
                        options={"reset_mask": done_mask}
                    )
                    next_obs_np = np.asarray(reset_obs, dtype=np.float32).reshape(
                        self.num_envs, -1
                    )
                return (
                    torch.as_tensor(
                        next_obs_np, dtype=torch.float32, device=self.device
                    ),
                    torch.as_tensor(
                        np.asarray(rew_arr, dtype=np.float32),
                        dtype=torch.float32,
                        device=self.device,
                    ),
                    torch.as_tensor(
                        done_mask.astype(np.int64), dtype=torch.long, device=self.device
                    ),
                    {
                        "terminal_obs": torch.as_tensor(
                            term_obs_np, dtype=torch.float32, device=self.device
                        ),
                        "time_outs": torch.as_tensor(
                            timeout_mask.astype(np.int64),
                            dtype=torch.long,
                            device=self.device,
                        ),
                        "solved": torch.as_tensor(
                            solved_np, dtype=torch.float32, device=self.device
                        ),
                    },
                )

            next_obs_list: list[np.ndarray] = []
            term_obs_list: list[np.ndarray] = []
            rewards = np.zeros(self.num_envs, dtype=np.float32)
            dones = np.zeros(self.num_envs, dtype=np.int64)
            time_outs = np.zeros(self.num_envs, dtype=np.int64)
            solved = np.zeros(self.num_envs, dtype=np.float32)

            for idx, env in enumerate(self._cpu_envs):
                obs, rew, terminated, truncated, info = env.step(act_np[idx])
                obs_arr = np.asarray(obs, dtype=np.float32).reshape(-1)
                term_obs_list.append(obs_arr)
                done = bool(terminated or truncated)
                rewards[idx] = float(rew)
                dones[idx] = int(done)
                time_outs[idx] = int(bool(truncated and not terminated))
                solved[idx] = float(solved_from_info(info))
                if done:
                    reset_obs, _ = env.reset()
                    next_obs_list.append(
                        np.asarray(reset_obs, dtype=np.float32).reshape(-1)
                    )
                else:
                    next_obs_list.append(obs_arr)

            next_obs_t = torch.as_tensor(
                np.stack(next_obs_list, axis=0), dtype=torch.float32, device=self.device
            )
            term_obs_t = torch.as_tensor(
                np.stack(term_obs_list, axis=0), dtype=torch.float32, device=self.device
            )
            rew_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
            done_t = torch.as_tensor(dones, dtype=torch.long, device=self.device)
            timeout_t = torch.as_tensor(time_outs, dtype=torch.long, device=self.device)
            solved_t = torch.as_tensor(solved, dtype=torch.float32, device=self.device)
            return (
                next_obs_t,
                rew_t,
                done_t,
                {
                    "terminal_obs": term_obs_t,
                    "time_outs": timeout_t,
                    "solved": solved_t,
                },
            )

        obs_dict, rew, term, trunc, _ = self._mjlab_env.step(env_actions)
        terminal_obs = self._cat_mjlab_obs(obs_dict)
        done = term | trunc
        ids = done.nonzero(as_tuple=False).squeeze(-1)
        next_obs = terminal_obs
        if len(ids) > 0:
            # The reset may refill the buffers the observation tensor points to.
            terminal_obs = terminal_obs.clone()
            obs2, _ = self._mjlab_env.reset(env_ids=ids)
            next_obs = self._cat_mjlab_obs(obs2)
        return (
            next_obs,
            rew.float(),
            done.long(),
            {
                "terminal_obs": terminal_obs,
                "time_outs": (trunc & ~term).long(),
            },
        )

    def close(self) -> None:
        """Close all underlying environments."""
        if self._async_env is not None:
            self._async_env.close()
            self._async_env = None
        envs, self._cpu_envs = list(self._cpu_envs), []
        for env in envs:
            env.close()
        if self._mjlab_env is not None:
            self._mjlab_env.close()
            self._mjlab_env = None
