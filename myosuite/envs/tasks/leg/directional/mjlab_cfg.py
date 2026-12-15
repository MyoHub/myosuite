# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Directional leg locomotion (mjlab twin of the CPU ``myoLegDirectional*-v0`` envs).

The CPU envs are ``TaskConfig`` driven (``ModularTaskEnv``); model, timing, heading and
reward parameters are read from that config. Model, action pipeline and reset (keyframe 0)
are the CPU ones, so policies transfer between the backends.
"""

from __future__ import annotations

from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import SimulationCfg

from myosuite.envs.backends.mjlab.tasks import cpu_reference as ref
from myosuite.envs.backends.mjlab.tasks import mdp
from myosuite.envs.tasks.leg.directional import directional_mdp as dmdp
from myosuite.envs.tasks.leg.stand.mjlab_cfg import _NCONMAX, _NJMAX

ENTITY = "robot"
COMMAND = "heading"


def make_leg_directional_env_cfg(
    env_id: str, play: bool = False
) -> ManagerBasedRlEnvCfg:
    """mjlab twin of the CPU ``TaskConfig`` registration of *env_id*.

    Args:
        env_id: CPU env id (also the mjlab task id).
        play: Play/eval variant (identical: the CPU env has no noise or DR).

    Returns:
        The env config.

    Raises:
        ValueError: If ``make_env`` asks for another ``ctrl_dt``: the timing is part
            of the task config, as on the CPU.
    """
    del play
    import myosuite  # noqa: F401, PLC0415  (registers the CPU envs)

    # Read through cpu_task_spec, so EnvConfig.features and overrides reach the twin.
    cpu = ref.cpu_task_spec(env_id)
    config = cpu.kwargs["task_config"]
    frame_skip = int(cpu.kwargs.get("frame_skip", config.backend.n_substeps))
    if frame_skip != config.backend.n_substeps:
        raise ValueError(
            f"{env_id} takes its timing from task_config.backend, so ctrl_dt cannot change."
        )
    reward_extra = config.reward.extra
    task = ref.CpuTaskSpec(
        env_id,
        {"model_path": config.model, "frame_skip": frame_skip},
        config.max_episode_steps,
        wrappers=cpu.wrappers,
    )
    info = ref.compiled_info(task)
    robot = SceneEntityCfg(ENTITY)
    speed = float(reward_extra["target_speed"])
    reward_params = {"command_name": COMMAND, "target_speed": speed, "asset_cfg": robot}

    commands = {
        COMMAND: mdp.HeadingCommandCfg(
            heading_dir=tuple(config.obs.extra["heading_dir"]),
            randomize=bool(reward_extra.get("randomize_heading", False)),
        )
    }
    obs_funcs = {
        "joint_pos": (mdp.qpos, {"asset_cfg": robot}),
        "joint_vel": (dmdp.joint_vel, {"asset_cfg": robot}),
        "muscle_act": (mdp.act, {"asset_cfg": robot}),
        "root_planar_vel": (dmdp.root_planar_vel, {"asset_cfg": robot}),
        "heading_cmd": (dmdp.heading_cmd, {"command_name": COMMAND}),
    }
    terms = {
        key: ObservationTermCfg(func=obs_funcs[key][0], params=obs_funcs[key][1])
        for key in config.obs.keys
    }
    observations = {
        "actor": ObservationGroupCfg(terms),
        "critic": ObservationGroupCfg(dict(terms)),
    }
    reward_funcs = {
        "heading": (dmdp.heading_term, reward_params),
        "act_reg": (dmdp.act_reg_term, {"asset_cfg": robot}),
    }
    rewards = {
        term: RewardTermCfg(
            func=reward_funcs[term][0],
            weight=float(config.reward.weight_for(term)),
            params=reward_funcs[term][1],
        )
        for term in config.reward.terms
    }
    terminations = {
        # The fall check and the heading reward read the root pose and velocity:
        # refresh them before scoring (CPU runs mj_forward right after stepping).
        mdp.SYNC_TERM: TerminationTermCfg(func=mdp.sync_forward),
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "fallen": TerminationTermCfg(func=dmdp.fallen, params=reward_params),
    }
    metrics = {
        "success": MetricsTermCfg(
            func=dmdp.HeadingSolved,
            params={**reward_params, "window_s": config.reward.solved_window_s},
            reduce="last",
        ),
        # Share of the episode's steps on target (the CPU "on_target" flag).
        "on_target": MetricsTermCfg(
            func=dmdp.heading_on_target, params=reward_params, reduce="mean"
        ),
    }
    # ModularTaskEnv.reset: keyframe 0 (qpos and qvel), on the joint couplings.
    events = {
        "reset_scene_to_default": EventTermCfg(
            func=mdp.reset_to_cpu_state,
            mode="reset",
            params={
                "asset_cfg": robot,
                "qpos": info.key_qpos[0],
                "qvel": info.key_qvel[0],
                "couplings": info.couplings,
            },
        ),
    }

    # ModularTaskEnv applies the task timestep after compiling the model.
    mujoco_cfg = replace(info.mujoco_cfg, timestep=config.backend.sim_dt)
    step_dt = mujoco_cfg.timestep * task.frame_skip
    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            entities={ENTITY: ref.robot_entity_cfg(task, init_qpos=info.key_qpos[0])},
            num_envs=1,
        ),
        observations=observations,
        actions={
            "muscles": ref.action_cfg(
                task, ENTITY, action_range=(0.0, 1.0), muscle_excitation="linear"
            )
        },
        commands=commands,
        rewards=rewards,
        terminations=terminations,
        metrics=metrics,
        events=events,
        sim=SimulationCfg(mujoco=mujoco_cfg, njmax=_NJMAX, nconmax=_NCONMAX),
        decimation=task.frame_skip,
        episode_length_s=ref.episode_length_s(task.max_episode_steps, step_dt),
        scale_rewards_by_dt=False,
    )


from myosuite.envs.backends.mjlab.bootstrap import (  # noqa: E402
    finish_deferred_mjlab_bootstrap as _finish_deferred_mjlab_bootstrap,
)

_finish_deferred_mjlab_bootstrap(__name__)
del _finish_deferred_mjlab_bootstrap
