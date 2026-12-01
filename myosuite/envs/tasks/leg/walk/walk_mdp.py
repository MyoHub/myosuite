# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""MDP terms of the leg walking task (mjlab twin of CPU ``LegWalkEnvV0``).

Observation terms mirror ``LegWalkEnvV0._get_obs_dict``, the reward terms call the shared
:func:`walk_env_reward`, and the termination is the CPU ``_get_done``. Rewards and the
termination read derived quantities after the task's ``sync_forward`` term, like the CPU
env after ``mj_forward``.

Body ids, body masses and target vectors are resolved on the device once per term, so
the step makes no host-device copies. The ``fallen`` termination
(:class:`WalkDone`) evaluates the CPU reward dict once per step; the reward terms and
the success metric of that step read it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg

from myosuite.envs.backends.mjlab.mjlab_env_base import MjlabEntityAccessor
from myosuite.envs.tasks.leg.walk.env import mask_discomfort_limits
from myosuite.core.terms.base_obs import com_linear_velocity
from myosuite.core.terms.base_reward import (
    locomotion_solved,
    locomotion_streak,
    locomotion_sustained,
    walk_env_reward,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.manager_base import ManagerTermBaseCfg

# Termination key of :class:`WalkDone`, which the reward and metric terms read.
FALLEN_TERM = "fallen"


@dataclass(frozen=True)
class WalkParams:
    """Constants of ``LegWalkEnvV0`` needed by the reward and the done condition.

    Attributes:
        hip_flex_indices: ``qpos`` indices of ``hip_flexion_{l,r}``.
        hip_angle_indices: ``qpos`` indices of ``hip_adduction_{l,r}``, ``hip_rotation_{l,r}``.
        target_rot: Target root quaternion (CPU: ``key_qpos[0][3:7]``).
        target_vel: ``(target_x_vel, target_y_vel)`` of the centre of mass.
        min_height: Centre-of-mass height below which the episode ends.
        max_rot: Rotation limit of the done condition.
        hip_period: Steps of the reference hip cycle.
        knee_margin: Terrain env: the episode also ends when the centre of mass is less than
            this above the mean foot height (CPU ``_get_knee_condition``); ``None``: off.
        discomfort_qpos_indices: Entity-local ``qpos`` indices of independent lower-limb joints.
        subtalar_indices: ``qpos`` indices of ``subtalar_angle_{l,r}`` when present.
        ankle_indices: ``qpos`` indices of ``ankle_angle_{l,r}`` when present.
        mtp_indices: ``qpos`` indices of ``mtp_angle_{l,r}`` when present.
        ankle_plantar_signs: Per-joint plantarflexion signs matching ``ankle_indices``.
        mtp_curl_signs: Per-joint toe-curl signs matching ``mtp_indices``.
    """

    hip_flex_indices: tuple[int, int]
    hip_angle_indices: tuple[int, int, int, int]
    target_rot: tuple[float, ...]
    target_vel: tuple[float, float]
    min_height: float
    max_rot: float
    hip_period: int
    knee_margin: float | None = None
    discomfort_qpos_indices: tuple[int, ...] = ()
    subtalar_indices: tuple[int, ...] = ()
    ankle_indices: tuple[int, ...] = ()
    mtp_indices: tuple[int, ...] = ()
    ankle_plantar_signs: tuple[float, ...] = ()
    mtp_curl_signs: tuple[float, ...] = ()


class WalkModel:
    """Body masses, ids, and masked lower-limb joint limits of the walk entity, on the env device.

    Args:
        env: The environment.
        entity: Scene entity key of the legs.
        walk: Optional task parameters supplying ``discomfort_qpos_indices``.
    """

    def __init__(
        self, env: ManagerBasedRlEnv, entity: str, walk: WalkParams | None = None
    ) -> None:
        model = env.sim.mj_model
        # The CPU centre of mass weighs every body of the model.
        self.mass = torch.as_tensor(
            model.body_mass, dtype=torch.float32, device=env.device
        )
        self.total_mass = self.mass.sum()
        self.rootid = torch.as_tensor(model.body_rootid, device=env.device).long()
        ids = {
            name: int(model.body(f"{entity}/{name}").id)
            for name in ("torso", "pelvis", "talus_l", "talus_r")
        }
        self.torso, self.pelvis = ids["torso"], ids["pelvis"]
        self.left, self.right = ids["talus_l"], ids["talus_r"]
        self.feet = torch.tensor([self.left, self.right], device=env.device)
        self.joint_limits: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = (
            mask_discomfort_limits(
                *MjlabEntityAccessor(env, entity).joint_limits(),
                walk.discomfort_qpos_indices,
            )
            if walk is not None
            else None
        )


def _com(env: ManagerBasedRlEnv, model: WalkModel) -> torch.Tensor:
    """Mass-weighted centre of mass ``(N, 3)`` of all bodies."""
    return (model.mass[None, :, None] * env.sim.data.xipos).sum(1) / model.total_mass


def com_velocity(env: ManagerBasedRlEnv, model: WalkModel) -> torch.Tensor:
    """CPU ``_get_com_velocity``: planar centre-of-mass velocity, negated (the model faces -y)."""
    data = env.sim.data  # no entity.data API for cvel / subtree_com (AGENTS.md)
    velocity = com_linear_velocity(
        torch, model.mass, data.cvel, data.xipos, data.subtree_com[:, model.rootid]
    )
    return -velocity[:, :2]


class _WalkTerm(ManagerTermBase):
    """Term holding the :class:`WalkModel` of its ``asset_cfg`` entity."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(env)
        self.model = WalkModel(
            env, cfg.params["asset_cfg"].name, cfg.params.get("walk")
        )


def qpos_without_xy(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    return MjlabEntityAccessor(env, asset_cfg.name).joint_pos()[:, 2:]


class ComVelocity(_WalkTerm):
    """Observation ``com_vel``."""

    def __call__(
        self, env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
    ) -> torch.Tensor:
        return com_velocity(env, self.model)


class TorsoAngle(_WalkTerm):
    """Observation ``torso_angle``: torso orientation quaternion."""

    def __call__(
        self, env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
    ) -> torch.Tensor:
        return env.sim.data.xquat[:, self.model.torso]


class FeetHeights(_WalkTerm):
    """Observation ``feet_heights``: z of both tali."""

    def __call__(
        self, env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
    ) -> torch.Tensor:
        return env.sim.data.xpos[:, self.model.feet, 2]


class Height(_WalkTerm):
    """Observation ``height``: centre-of-mass height."""

    def __call__(
        self, env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
    ) -> torch.Tensor:
        return _com(env, self.model)[:, 2:3]


def feet_rel_positions(env: ManagerBasedRlEnv, model: WalkModel) -> torch.Tensor:
    """CPU ``_get_feet_relative_position``: both tali relative to the pelvis, ``(N, 6)``."""
    xpos = env.sim.data.xpos
    return torch.cat(
        [
            xpos[:, model.left] - xpos[:, model.pelvis],
            xpos[:, model.right] - xpos[:, model.pelvis],
        ],
        1,
    )


class FeetRelPositions(_WalkTerm):
    """Observation ``feet_rel_positions``: tali relative to the pelvis."""

    def __call__(
        self, env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
    ) -> torch.Tensor:
        return feet_rel_positions(env, self.model)


def phase_var(env: ManagerBasedRlEnv, hip_period: int) -> torch.Tensor:
    steps = env.episode_length_buf.float()
    return ((steps / hip_period) % 1.0).unsqueeze(-1)


def muscle_length(env: ManagerBasedRlEnv) -> torch.Tensor:
    return env.sim.data.actuator_length


def muscle_velocity(env: ManagerBasedRlEnv) -> torch.Tensor:
    return env.sim.data.actuator_velocity.clip(-100.0, 100.0)


def muscle_force(env: ManagerBasedRlEnv) -> torch.Tensor:
    return (env.sim.data.actuator_force / 1000.0).clip(-100.0, 100.0)


def walk_components(
    env: ManagerBasedRlEnv,
    walk: WalkParams,
    asset_cfg: SceneEntityCfg,
    model: WalkModel,
    target_rot: torch.Tensor,
    target_vel: torch.Tensor,
) -> dict[str, Any]:
    """All CPU ``LegWalkEnvV0`` reward entries (shared ``walk_env_reward``) for the state.

    Args:
        env: The environment.
        walk: Task constants.
        asset_cfg: Robot entity.
        model: Body masses and ids of the entity.
        target_rot: ``walk.target_rot`` on the env device.
        target_vel: ``walk.target_vel`` on the env device.

    Returns:
        The reward dict of :func:`walk_env_reward` plus ``vel_error``.
    """
    accessor = MjlabEntityAccessor(env, asset_cfg.name)
    com_vel = com_velocity(env, model)
    joint_limits = (
        model.joint_limits
        if model.joint_limits is not None
        else mask_discomfort_limits(
            *accessor.joint_limits(), walk.discomfort_qpos_indices
        )
    )
    task_state = {
        "qpos": accessor.joint_pos(),
        "height": _com(env, model)[:, 2],
        "com_vel": com_vel,
        "phase_var": phase_var(env, walk.hip_period),
        "feet_rel_positions": feet_rel_positions(env, model),
        "joint_limits": joint_limits,
    }
    comps = walk_env_reward(
        accessor,
        task_state,
        hip_flex_indices=walk.hip_flex_indices,
        hip_angle_indices=walk.hip_angle_indices,
        target_rot=target_rot,
        target_vel=walk.target_vel,
        min_height=walk.min_height,
        max_rot=walk.max_rot,
        subtalar_indices=walk.subtalar_indices,
        ankle_indices=walk.ankle_indices,
        mtp_indices=walk.mtp_indices,
        ankle_plantar_sign=walk.ankle_plantar_signs or -1.0,
        mtp_curl_sign=walk.mtp_curl_signs or 1.0,
    )
    if walk.knee_margin is not None:
        feet = env.sim.data.xpos[:, model.feet, 2].mean(1)
        knee = (task_state["height"] - feet) < walk.knee_margin
        comps["done"] = torch.logical_or(comps["done"], knee)
    comps["vel_error"] = torch.linalg.norm(target_vel - com_vel, dim=1)
    return comps


class WalkDone(_WalkTerm):
    """Termination ``fallen`` (CPU ``_get_done``): centre of mass too low or root rotated too far.

    It evaluates the whole CPU reward dict of the step (after ``sync_forward``) and keeps
    it for the reward terms and the success metric, which mjlab evaluates next in the same
    step, on the same state.
    """

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        self._walk: WalkParams = cfg.params["walk"]
        self._asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self._target_rot = torch.tensor(self._walk.target_rot, device=env.device)
        self._target_vel = torch.tensor(self._walk.target_vel, device=env.device)
        MjlabEntityAccessor(env, self._asset_cfg.name).warm_cache()
        self._components: dict[str, Any] = {}
        self._step = -1  # common_step_counter of _components

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """Forget the components: they describe the state before the reset."""
        del env_ids
        self._step = -1

    def components(self, env: ManagerBasedRlEnv) -> dict[str, Any]:
        """The reward dict of the current state, evaluated once per env step."""
        if self._step != env.common_step_counter:
            self._components = walk_components(
                env,
                self._walk,
                self._asset_cfg,
                self.model,
                self._target_rot,
                self._target_vel,
            )
            self._step = env.common_step_counter
        return self._components

    def __call__(
        self, env: ManagerBasedRlEnv, walk: WalkParams, asset_cfg: SceneEntityCfg
    ) -> torch.Tensor:
        self._step = -1  # first walk term of the step: evaluate the new state
        return self.components(env)["done"].bool()


def _step_components(env: ManagerBasedRlEnv) -> dict[str, Any]:
    """The step's reward dict, from the ``fallen`` termination term."""
    done: WalkDone = env.termination_manager.get_term_cfg(FALLEN_TERM).func
    return done.components(env)


def walk_term(
    env: ManagerBasedRlEnv, key: str, walk: WalkParams, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """One entry (``key``) of the CPU reward dict, as a float tensor.

    ``walk`` / ``asset_cfg`` are those of the ``fallen`` term, which evaluates the dict.
    """
    return _step_components(env)[key].float()


def _on_target(env: ManagerBasedRlEnv) -> torch.Tensor:
    comps = _step_components(env)
    return locomotion_solved(
        torch,
        comps["vel_error"],
        comps["done"].bool(),
        joint_discomfort=comps["joint_discomfort"],
    )


def walk_on_target(env: ManagerBasedRlEnv) -> torch.Tensor:
    """CPU ``on_target``: upright and within the tolerance of the target velocity."""
    return _on_target(env).float()


class WalkSolved(ManagerTermBase):
    """CPU ``solved``: on target on every control step of the last second.

    Holds the count of consecutive on-target steps of every env; a reset clears it.
    ``target_x_vel`` / ``target_y_vel`` duplicate ``walk.target_vel`` so tools (the eval
    videos) can read the commanded velocity from the metric's parameters.
    """

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(env)
        self._steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self._steps[slice(None) if env_ids is None else env_ids] = 0

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        target_x_vel: float,
        target_y_vel: float,
        walk: WalkParams,
        asset_cfg: SceneEntityCfg,
    ) -> torch.Tensor:
        self._steps = locomotion_streak(self._steps, _on_target(env))
        return locomotion_sustained(self._steps, env.step_dt).float()


class WalkTaskOnlyReward(ManagerTermBase):
    """CPU ``reward_mode='task_only'`` reward: ``solved - (1.0 if done and not solved else 0.0)``."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(env)
        self._steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self._steps[slice(None) if env_ids is None else env_ids] = 0

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        walk: WalkParams,
        asset_cfg: SceneEntityCfg,
    ) -> torch.Tensor:
        del walk, asset_cfg
        comps = _step_components(env)
        done = comps["done"].bool()
        on_tgt = locomotion_solved(
            torch,
            comps["vel_error"],
            done,
            joint_discomfort=comps["joint_discomfort"],
        )
        self._steps = locomotion_streak(self._steps, on_tgt)
        solved = locomotion_sustained(self._steps, env.step_dt)
        return solved.float() - (done & ~solved).float()


from myosuite.envs.backends.mjlab.bootstrap import (  # noqa: E402
    finish_deferred_mjlab_bootstrap as _finish_deferred_mjlab_bootstrap,
)

_finish_deferred_mjlab_bootstrap(__name__)
del _finish_deferred_mjlab_bootstrap
