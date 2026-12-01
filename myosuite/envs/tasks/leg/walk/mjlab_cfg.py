# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Leg walking task (mjlab twin of CPU ``LegWalkEnvV0``).

Every task parameter is read from the CPU registration of the same ``env_id`` (see
``cpu_reference``); the model, action pipeline, observation, reward, termination and reset
follow the CPU env.
"""

from __future__ import annotations

import functools

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import SimulationCfg

from myosuite.envs.gymnasium_env import check_obs_keys
from myosuite.envs.backends.mjlab.tasks import cpu_reference as ref
from myosuite.envs.backends.mjlab.tasks import mdp
from myosuite.envs.tasks.leg.walk import walk_mdp
from myosuite.envs.tasks.leg.walk.terrain import add_terrain
from myosuite.envs.tasks.leg.stand.mjlab_cfg import (
    _NCONMAX,
    _NJMAX,
    hide_terrain,
)
from myosuite.envs.tasks.leg.walk.env import (
    LegWalkEnvV0,
    sagittal_flexion_sign,
    walk_leg_discomfort_qpos_indices,
)

ENTITY = "robot"
# LegTerrainEnvV0 ends the episode when the centre of mass is < 0.61 m above the feet.
_KNEE_MARGIN = 0.61


def _qpos_index(info: ref.CompiledModelInfo, name: str) -> int:
    return int(info.jnt_qposadr[info.joint_names.index(name)])


def _opt_qpos_indices(info: ref.CompiledModelInfo, *names: str) -> tuple[int, ...]:
    return tuple(_qpos_index(info, n) for n in names if n in info.joint_names)


def _opt_flexion_signs(info: ref.CompiledModelInfo, *names: str) -> tuple[float, ...]:
    return tuple(
        sagittal_flexion_sign(info.jnt_axis_z[info.joint_names.index(n)])
        for n in names
        if n in info.joint_names
    )


def walk_params(
    task: ref.CpuTaskSpec, info: ref.CompiledModelInfo
) -> walk_mdp.WalkParams:
    """Constants of the CPU ``LegWalkEnvV0`` registration of *task*."""
    kw = task.kwargs
    target_rot = kw.get("target_rot")
    if target_rot is None:  # CPU: the root orientation of keyframe 0 (or qpos0)
        ref_qpos = info.key_qpos[0] if info.key_qpos else info.qpos0
        target_rot = ref_qpos[3:7]
    return walk_mdp.WalkParams(
        hip_flex_indices=(
            _qpos_index(info, "hip_flexion_l"),
            _qpos_index(info, "hip_flexion_r"),
        ),
        hip_angle_indices=tuple(
            _qpos_index(info, n)
            for n in (
                "hip_adduction_l",
                "hip_adduction_r",
                "hip_rotation_l",
                "hip_rotation_r",
            )
        ),
        target_rot=tuple(float(x) for x in target_rot),
        target_vel=(
            float(kw.get("target_x_vel", 0.0)),
            float(kw.get("target_y_vel", 1.2)),
        ),
        min_height=float(kw.get("min_height", 0.8)),
        max_rot=float(kw.get("max_rot", 0.8)),
        hip_period=int(kw.get("hip_period", 100)),
        knee_margin=_KNEE_MARGIN if kw.get("terrain") else None,
        discomfort_qpos_indices=walk_leg_discomfort_qpos_indices(
            info.joint_names, info.jnt_qposadr, info.couplings
        ),
        subtalar_indices=_opt_qpos_indices(
            info, "subtalar_angle_l", "subtalar_angle_r"
        ),
        ankle_indices=_opt_qpos_indices(info, "ankle_angle_l", "ankle_angle_r"),
        mtp_indices=_opt_qpos_indices(info, "mtp_angle_l", "mtp_angle_r"),
        ankle_plantar_signs=_opt_flexion_signs(info, "ankle_angle_l", "ankle_angle_r"),
        mtp_curl_signs=_opt_flexion_signs(info, "mtp_angle_l", "mtp_angle_r"),
    )


def make_leg_walk_env_cfg(env_id: str, play: bool = False) -> ManagerBasedRlEnvCfg:
    """mjlab twin of the CPU ``LegWalkEnvV0`` / ``LegTerrainEnvV0`` registration of *env_id*.

    Args:
        env_id: CPU env id (also the mjlab task id).
        play: Play/eval variant (identical: the CPU env has no noise or DR).

    Returns:
        The env config.

    Raises:
        NotImplementedError: For ``reset_type`` other than ``"init"``.
    """
    del play
    task = ref.cpu_task_spec(env_id)
    kw = task.kwargs
    if kw.get("reset_type", "init") != "init":
        raise NotImplementedError("Only reset_type='init' is ported.")
    info = ref.compiled_info(task)
    robot = SceneEntityCfg(ENTITY)
    if kw.get("terrain"):  # height field baked in (see terrain.py)
        model_edit = functools.partial(
            add_terrain, terrain=kw["terrain"], variant=kw.get("variant")
        )
    else:
        model_edit = hide_terrain
    walk = walk_params(task, info)
    hip_period = walk.hip_period

    obs_funcs = {
        "qpos_without_xy": (walk_mdp.qpos_without_xy, {"asset_cfg": robot}),
        "qvel": (mdp.qvel, {"asset_cfg": robot}),
        "com_vel": (walk_mdp.ComVelocity, {"asset_cfg": robot}),
        "torso_angle": (walk_mdp.TorsoAngle, {"asset_cfg": robot}),
        "feet_heights": (walk_mdp.FeetHeights, {"asset_cfg": robot}),
        "height": (walk_mdp.Height, {"asset_cfg": robot}),
        "feet_rel_positions": (walk_mdp.FeetRelPositions, {"asset_cfg": robot}),
        "phase_var": (walk_mdp.phase_var, {"hip_period": hip_period}),
        "muscle_length": (walk_mdp.muscle_length, {}),
        "muscle_velocity": (walk_mdp.muscle_velocity, {}),
        "muscle_force": (walk_mdp.muscle_force, {}),
        "act": (mdp.act, {"asset_cfg": robot}),
    }
    obs_keys = list(kw.get("obs_keys", LegWalkEnvV0.DEFAULT_OBS_KEYS))
    if info.na > 0 and "act" not in obs_keys:
        obs_keys.append("act")
    check_obs_keys(obs_keys, obs_funcs, "mjlab walk twin")
    terms = {
        key: ObservationTermCfg(func=obs_funcs[key][0], params=obs_funcs[key][1])
        for key in obs_keys
    }
    observations = {
        "actor": ObservationGroupCfg(terms),
        "critic": ObservationGroupCfg(dict(terms)),
    }

    weights = (
        kw.get("weighted_reward_keys") or LegWalkEnvV0.DEFAULT_RWD_KEYS_AND_WEIGHTS
    )
    rewards = (
        {
            "task_only": RewardTermCfg(
                func=walk_mdp.WalkTaskOnlyReward,
                weight=1.0,
                params={"walk": walk, "asset_cfg": robot},
            )
        }
        if kw.get("reward_mode", "default") == "task_only"
        else {
            key: RewardTermCfg(
                func=walk_mdp.walk_term,
                weight=float(weight),
                params={"key": key, "walk": walk, "asset_cfg": robot},
            )
            for key, weight in weights.items()
        }
    )
    terminations = {
        mdp.SYNC_TERM: TerminationTermCfg(func=mdp.sync_forward),
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        # Also evaluates the step's reward dict for the reward terms and the metric.
        walk_mdp.FALLEN_TERM: TerminationTermCfg(
            func=walk_mdp.WalkDone, params={"walk": walk, "asset_cfg": robot}
        ),
    }
    # Standard success metric (Episode_Metrics/success): the CPU "solved" flag.
    metrics = {
        "success": MetricsTermCfg(
            func=walk_mdp.WalkSolved,
            params={
                "target_x_vel": walk.target_vel[0],
                "target_y_vel": walk.target_vel[1],
                "walk": walk,
                "asset_cfg": robot,
            },
            reduce="last",
        ),
        # Share of the episode's steps on target (the CPU "on_target" flag).
        "on_target": MetricsTermCfg(func=walk_mdp.walk_on_target, reduce="mean"),
    }
    # CPU reset_type "init": keyframe 2 when >=3 keys exist, else keyframe 0 / qpos0.
    if len(info.key_qpos) >= 3:
        reset_qpos, reset_qvel = info.key_qpos[2], info.key_qvel[2]
    elif info.key_qpos:
        reset_qpos = info.key_qpos[0]
        reset_qvel = (0.0,) * info.nv
    else:
        reset_qpos = info.qpos0
        reset_qvel = (0.0,) * info.nv
    events = {
        "reset_scene_to_default": EventTermCfg(
            func=mdp.reset_to_cpu_state,
            mode="reset",
            params={
                "asset_cfg": robot,
                "qpos": reset_qpos,
                "qvel": reset_qvel,
                "couplings": info.couplings,
            },
        ),
    }

    step_dt = info.opt_timestep * task.frame_skip
    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            entities={
                ENTITY: ref.robot_entity_cfg(
                    task, init_qpos=reset_qpos, spec_edits=(model_edit,)
                )
            },
            num_envs=1,
        ),
        observations=observations,
        actions={"muscles": ref.action_cfg(task, ENTITY)},
        rewards=rewards,
        terminations=terminations,
        metrics=metrics,
        events=events,
        sim=SimulationCfg(mujoco=info.mujoco_cfg, njmax=_NJMAX, nconmax=_NCONMAX),
        decimation=task.frame_skip,
        episode_length_s=ref.episode_length_s(task.max_episode_steps, step_dt),
        scale_rewards_by_dt=False,
    )


from myosuite.envs.backends.mjlab.bootstrap import (  # noqa: E402
    finish_deferred_mjlab_bootstrap as _finish_deferred_mjlab_bootstrap,
)

_finish_deferred_mjlab_bootstrap(__name__)
del _finish_deferred_mjlab_bootstrap
