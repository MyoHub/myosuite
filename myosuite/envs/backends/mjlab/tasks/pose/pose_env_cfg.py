# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Joint-pose task configuration (mjlab twin of CPU ``PoseEnvV0`` / ``TorsoEnvV0``).

Model-specific configurations live in ``config/``. Every task parameter is read
from the CPU registration of the same ``env_id`` (see ``cpu_reference``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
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
from myosuite.envs.backends.mjlab.tasks.pose import mdp
from myosuite.envs.tasks.arm.pose.env import PoseEnvV0
from myosuite.envs.tasks.torso.pose.env import TorsoEnvV0

ENTITY = "robot"
COMMAND = "pose"

_REWARD_FUNCS = {
    "pose": mdp.pose_dist,
    "sparse": mdp.pose_dist,
    "bonus": mdp.pose_bonus,
    "penalty": mdp.pose_penalty,
    "solved": mdp.pose_solved,
    "done": mdp.pose_done,
}


@dataclass(frozen=True)
class _PoseVariant:
    """How a CPU pose env class specializes the shared pose task.

    Attributes:
        default_obs_keys: Class ``DEFAULT_OBS_KEYS``.
        default_weights: Class ``DEFAULT_RWD_KEYS_AND_WEIGHTS``.
        default_pose_thd: Constructor default of ``pose_thd``.
        far_thd: Distance above which the penalty applies and the episode ends.
        target_always_mean: Target is the range mean (``TorsoEnvV0``).
    """

    default_obs_keys: tuple[str, ...]
    default_weights: dict[str, float]
    default_pose_thd: float
    far_thd: float
    target_always_mean: bool


_POSE_ENV = _PoseVariant(
    default_obs_keys=tuple(PoseEnvV0.DEFAULT_OBS_KEYS),
    default_weights=dict(PoseEnvV0.DEFAULT_RWD_KEYS_AND_WEIGHTS),
    default_pose_thd=0.35,
    far_thd=2 * math.pi,
    target_always_mean=False,
)
_TORSO_ENV = _PoseVariant(
    default_obs_keys=tuple(TorsoEnvV0.DEFAULT_OBS_KEYS),
    default_weights=dict(TorsoEnvV0.DEFAULT_RWD_KEYS_AND_WEIGHTS),
    default_pose_thd=0.25,
    far_thd=math.pi,
    target_always_mean=True,
)


def _target_bounds(
    task: ref.CpuTaskSpec, variant: _PoseVariant
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return target bounds in the CPU pose vector order."""
    kw = task.kwargs
    fixed = variant.target_always_mean or kw.get("target_type", "generate") == "fixed"
    ranges = kw.get("target_jnt_range")
    if ranges is not None:
        if kw.get("model_recipe") == "hand_pose":
            from myosuite.envs.tasks.hand.targets import ordered_hand_ranges

            ranges = ordered_hand_ranges(ranges)
        rng = np.array(list(ranges.values()), dtype=float)
        low, high = rng[:, 0], rng[:, 1]
        if fixed:
            low = high = rng.mean(axis=1)
    else:
        low = high = np.asarray(kw["target_jnt_value"], dtype=float)
    return tuple(low.tolist()), tuple(high.tolist())


def _make_env_cfg(env_id: str, variant: _PoseVariant) -> ManagerBasedRlEnvCfg:
    task = ref.cpu_task_spec(env_id)
    kw = task.kwargs
    info = ref.compiled_info(task)
    robot = SceneEntityCfg(ENTITY)

    low, high = _target_bounds(task, variant)
    hand_targets = (
        kw.get("model_recipe") == "hand_pose" and info.model_generation != "v0"
    )
    commands = {
        COMMAND: mdp.JointPoseCommandCfg(
            entity_name=ENTITY,
            low=low,
            high=high,
            hand_targets=hand_targets,
        )
    }

    obs_funcs = {
        "qpos": (mdp.qpos, {"asset_cfg": robot}),
        "qvel": (mdp.qvel, {"asset_cfg": robot}),
        "act": (mdp.act, {"asset_cfg": robot}),
        "pose_err": (mdp.pose_err, {"command_name": COMMAND, "asset_cfg": robot}),
    }
    chains = ref.free_joint_chains(info)  # freejoints turned into 6-DoF chains
    if chains:  # keep the CPU observation layout
        obs_funcs["qpos"] = (mdp.qpos_chains, {"asset_cfg": robot, "chains": chains})
        obs_funcs["qvel"] = (mdp.qvel_chains, {"asset_cfg": robot, "chains": chains})
    obs_keys = list(kw.get("obs_keys", variant.default_obs_keys))
    if info.na > 0 and "act" not in obs_keys:
        obs_keys.append("act")
    check_obs_keys(obs_keys, obs_funcs, "mjlab pose twin")
    terms = {
        key: ObservationTermCfg(func=obs_funcs[key][0], params=obs_funcs[key][1])
        for key in obs_keys
    }
    observations = {
        "actor": ObservationGroupCfg(terms),
        "critic": ObservationGroupCfg(dict(terms)),
    }

    pose_params = {
        "command_name": COMMAND,
        "pose_thd": float(kw.get("pose_thd", variant.default_pose_thd)),
        "far_thd": variant.far_thd,
        "asset_cfg": robot,
    }
    rewards = {}
    for key, weight in kw.get("weighted_reward_keys", variant.default_weights).items():
        if key == "act_reg":
            rewards[key] = RewardTermCfg(
                func=mdp.act_norm, weight=float(weight), params={"asset_cfg": robot}
            )
        else:
            rewards[key] = RewardTermCfg(
                func=_REWARD_FUNCS[key], weight=float(weight), params=pose_params
            )

    terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "pose_diverged": TerminationTermCfg(
            func=mdp.pose_diverged,
            params={
                "command_name": COMMAND,
                "far_thd": variant.far_thd,
                "asset_cfg": robot,
            },
        ),
    }

    # Standard success metric (logged as Episode_Metrics/success): the CPU
    # "solved" flag on the final step of the episode.
    metrics = {
        "success": MetricsTermCfg(
            func=mdp.pose_solved, params=pose_params, reduce="last"
        )
    }

    events = {
        "reset_scene_to_default": EventTermCfg(
            func=mdp.reset_scene_to_default, mode="reset"
        ),
    }
    if kw.get("reset_type", "init") == "random":
        events["reset_joints_random"] = EventTermCfg(
            func=mdp.reset_joints_uniform_in_range,
            mode="reset",
            params={
                "asset_cfg": robot,
                "hand_targets": commands[COMMAND].hand_targets,
            },
        )
    if kw.get("weight_bodyname") is not None:
        events["carry_weight"] = EventTermCfg(
            func=mdp.randomize_carry_weight,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg(
                    ENTITY, body_names=(kw["weight_bodyname"],)
                ),
                "mass_range": tuple(kw["weight_range"]),
            },
        )

    step_dt = info.opt_timestep * task.frame_skip
    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            entities={
                ENTITY: ref.robot_entity_cfg(
                    task, spec_edits=(ref.demote_extra_freejoints,)
                )
            },
            num_envs=1,
        ),
        observations=observations,
        actions={"muscles": ref.action_cfg(task, ENTITY)},
        commands=commands,
        rewards=rewards,
        terminations=terminations,
        metrics=metrics,
        events=events,
        sim=SimulationCfg(
            mujoco=info.mujoco_cfg, nconmax=ref.HAND_NCONMAX if hand_targets else None
        ),
        decimation=task.frame_skip,
        episode_length_s=ref.episode_length_s(task.max_episode_steps, step_dt),
        scale_rewards_by_dt=False,
    )


def make_pose_env_cfg(env_id: str, play: bool = False) -> ManagerBasedRlEnvCfg:
    """mjlab twin of the CPU ``PoseEnvV0`` registration of *env_id*.

    Args:
        env_id: CPU env id (also the mjlab task id).
        play: Play/eval variant (identical: the CPU env has no noise or DR to
            switch off).

    Returns:
        The env config.
    """
    del play
    return _make_env_cfg(env_id, _POSE_ENV)


def make_torso_pose_env_cfg(env_id: str, play: bool = False) -> ManagerBasedRlEnvCfg:
    """mjlab twin of the CPU ``TorsoEnvV0`` registration of *env_id*.

    Args:
        env_id: CPU env id (also the mjlab task id).
        play: Play/eval variant (identical to the training variant).

    Returns:
        The env config.
    """
    del play
    return _make_env_cfg(env_id, _TORSO_ENV)


from myosuite.envs.backends.mjlab.bootstrap import (  # noqa: E402
    finish_deferred_mjlab_bootstrap as _finish_deferred_mjlab_bootstrap,
)

_finish_deferred_mjlab_bootstrap(__name__)
del _finish_deferred_mjlab_bootstrap
