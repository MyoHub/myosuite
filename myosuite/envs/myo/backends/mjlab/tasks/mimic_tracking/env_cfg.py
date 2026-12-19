# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""mjlab twin of ``myoMimic-v0`` (``myosuite.envs.myo.tasks.mimic.tracking.env.MimicEnv``).

Preset, overrides, model, control step and muscle-command features are read from the
CPU registration (``EnvConfig.task_kwargs``), so both halves are one MDP: the body on a
plane with the foot contact sensors (no ground for a body without contact bodies), the
CPU physics options, actions clipped to [0, 1] (motors mapped onto their control
range), the ``policy`` and ``goal`` observation groups, MimicReward, the failure rule
and the clip end as a time-out. A fixed-root body is a fixed-base entity.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Any

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.actuator.actuator import TransmissionType
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from myosuite.core.muscle_conditions import apply_sarcopenia_to_spec
from myosuite.envs.myo.backends.mjlab.tasks import cpu_reference as ref
from myosuite.envs.myo.backends.mjlab.tasks import mdp as base_mdp
from myosuite.envs.myo.tasks.mimic.tracking.config import MimicTaskCfg, resolve_task
from myosuite.envs.myo.tasks.mimic.tracking.models import (
    DEFAULT_MODEL,
    GROUND_BODY,
    TOUCH_SENSOR,
    MimicModelCfg,
    body_info,
    compiled_body,
    compiled_scene,
    model_cfg,
    task_on_model,
)

from . import mdp
from .commands import MotionCommandCfg

ENTITY = "robot"
CMD = {"command_name": "motion"}


def _body_spec(
    model: MimicModelCfg, self_collisions: bool, sarcopenia: dict | None
) -> mujoco.MjSpec:
    spec = model.build_spec(self_collisions)
    if sarcopenia is not None:
        apply_sarcopenia_to_spec(spec, force_scale=sarcopenia.get("force_scale", 0.5))
    if _has_balls(body := compiled_body(model.name)):
        spec.add_key(name="init_state", qpos=body.qpos0.tolist())
    return spec


def _has_balls(m: mujoco.MjModel) -> bool:
    return bool((m.jnt_type == int(mujoco.mjtJoint.mjJNT_BALL)).any())


def _size_compliant_userdata(spec: mujoco.MjSpec) -> None:
    """Reserve myo_sim's compliant-tendon fibre state in the scene (attach drops ``nuserdata``)."""
    from myo_sim import compliant  # noqa: PLC0415

    compliant.size_userdata(spec)


def _install_compliant_tendons(env: Any, env_ids: Any) -> None:
    """Startup event: myo_sim's Warp plant (compliant tendons, fast tendons and pipeline,
    reduced couplings, solver tolerance), then the step graph is captured again."""
    from myo_sim.warp import install_plant  # noqa: PLC0415

    plant = install_plant(env.sim.mj_model, env.sim.wp_model)
    env.sim.create_graph()
    env._compliant_tendons = plant


def _skip_ball_targets(env: Any, env_ids: Any) -> None:
    """Startup event for bodies with ball joints: controls are written without position targets.

    mjlab has one position target per joint, but ``joint_pos`` has four columns per ball,
    so its backfill of cleared targets after a reset fails. The muscles have no targets.
    """
    robot = env.scene[ENTITY]
    robot.write_data_to_sim = robot._apply_actuator_controls


def _entity_cfg(
    model: MimicModelCfg, task: MimicTaskCfg, cpu: ref.CpuTaskSpec
) -> EntityCfg:
    m = compiled_body(model.name)
    info = body_info(model.name)
    if (
        info.fixed_root
    ):  # mjlab welds a fixed base to a mocap body at the init pose: the world frame
        pos, rot = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)
    else:
        pos, rot = m.qpos0[:3], m.qpos0[3:7]
    actuators = [
        XmlActuatorCfg(
            target_names_expr=model.muscle_tendon_expr,
            transmission_type=TransmissionType.TENDON,
            command_field="effort",
        )
    ]
    for names, trn in (
        (info.motor_joint_names, TransmissionType.JOINT),
        (info.motor_site_names, TransmissionType.SITE),
    ):
        if names:
            actuators.append(
                XmlActuatorCfg(
                    target_names_expr=tuple(f"^{n}$" for n in names),
                    transmission_type=trn,
                    command_field="effort",
                )
            )
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=tuple(map(float, pos)),
            rot=tuple(map(float, rot)),
            # mjlab's joint_pos has one value per joint: balls need _body_spec's keyframe
            joint_pos=None if _has_balls(m) else {".*": 0.0},
            joint_vel={".*": 0.0},
        ),
        spec_fn=functools.partial(
            _body_spec,
            model,
            task.self_collisions,
            cpu.wrapper_kwargs("SarcopeniaWrapper"),
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=tuple(actuators),
            soft_joint_pos_limit_factor=1.0,
        ),
    )


def make_mimic_env_cfg(env_id: str, play: bool = False) -> ManagerBasedRlEnvCfg:
    """mjlab twin of the CPU registration of *env_id*.

    Args:
        env_id: CPU env id (also the mjlab task id).
        play: One env playing every clip from its start, no time limit, auto-reset.

    Returns:
        The env config.
    """
    cpu = ref.cpu_task_spec(env_id)
    kw = cpu.kwargs
    model = model_cfg(kw.get("model", DEFAULT_MODEL))
    task = task_on_model(
        resolve_task(kw.get("preset", "supermimic"), kw.get("overrides")), model.name
    )
    if play:
        task = dataclasses.replace(
            task,
            episode_length_s=None,
            reset=dataclasses.replace(task.reset, mode="start", auto_reset=True),
        )
    cpu_model = compiled_scene(model.name, task.self_collisions)
    timestep = float(cpu_model.opt.timestep)
    compliant = cpu_model.nuserdata > 0
    capacity = (model.nconmax, model.njmax)
    if compliant:  # myo_sim sizes the Warp buffers of its compliant bodies
        from myo_sim.warp import recommended_capacities  # noqa: PLC0415

        ncon, njmax = recommended_capacities(cpu_model)
        capacity = (ncon, max(model.njmax, njmax))

    observations = {
        "policy": ObservationGroupCfg(
            terms={
                n: ObservationTermCfg(func=mdp.track_obs, params={**CMD, "name": n})
                for n in task.obs.policy
            },
            concatenate_terms=True,
            enable_corruption=False,
        ),
        "goal": ObservationGroupCfg(
            terms={"goal": ObservationTermCfg(func=mdp.goal, params=dict(CMD))},
            concatenate_terms=True,
            enable_corruption=False,
        ),
    }
    rc = task.reward
    if task.reward_fn is None:
        rewards = {  # mjlab multiplies the weights by the step dt
            f"mimic_{t.name}": RewardTermCfg(
                func=mdp.track_reward,
                weight=t.weight * rc.scale / rc.ref_dt,
                params={**CMD, "name": t.name, "kernel": t.kernel},
            )
            for t in rc.terms
        }
    else:  # a method's reward per step; the proposed one is still computed (task_reward)
        step_dt = timestep * cpu.frame_skip
        rewards = {
            "custom": RewardTermCfg(
                func=mdp.custom_reward,
                weight=1.0 / step_dt,
                params={
                    **CMD,
                    "terms": tuple((t.name, t.kernel) for t in rc.terms),
                    "step_weights": rc.step_weights(step_dt),
                },
            )
        }
    terminations = {
        base_mdp.SYNC_TERM: TerminationTermCfg(func=base_mdp.sync_forward),
        "time_out": TerminationTermCfg(func=base_mdp.time_out, time_out=True),
        "motion_end": TerminationTermCfg(
            func=mdp.motion_end, params=dict(CMD), time_out=True
        ),
        **{
            f"{name}_dev": TerminationTermCfg(
                func=mdp.track_failure, params={**CMD, "name": name, "threshold": thr}
            )
            for name, thr in task.failure.thresholds().items()
        },
    }
    if task.episode_length_s is None:
        terminations.pop("time_out")
    # actions clipped to [0, 1] and motors mapped onto their range, as MimicEnv.step
    action = dataclasses.replace(
        ref.action_cfg(cpu, ENTITY, action_range=(0.0, 1.0), muscle_sigmoid=False),
        motor_ctrl_range=True,
    )
    sensors = ()
    if model.ground:
        sensors = (
            ContactSensorCfg(
                name=TOUCH_SENSOR,
                primary=ContactMatch(
                    mode="body", pattern=model.foot_bodies, entity=ENTITY
                ),
                secondary=ContactMatch(mode="body", pattern=GROUND_BODY),
                fields=("force",),
                reduce="netforce",
            ),
        )
    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane") if model.ground else None,
            num_envs=1 if play else 1024,
            entities={ENTITY: _entity_cfg(model, task, cpu)},
            spec_fn=_size_compliant_userdata if compliant else None,
            sensors=sensors,
        ),
        observations=observations,
        actions={"muscles": action},
        commands={
            "motion": MotionCommandCfg(
                task=task,
                model=model.name,
                entity_name=ENTITY,
                touch_sensor_name=TOUCH_SENSOR if model.ground else None,
            )
        },
        events={
            name: EventTermCfg(func=func, mode="startup")
            for name, func, used in (
                ("ball_targets", _skip_ball_targets, _has_balls(cpu_model)),
                ("compliant_tendons", _install_compliant_tendons, compliant),
            )
            if used
        },
        rewards=rewards,
        terminations=terminations,
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name=ENTITY,
            body_name=model.tracked_bodies[0],
            distance=3.0,
            fovy=55.0,
            elevation=-5.0,
            azimuth=120.0,
        ),
        sim=SimulationCfg(
            nconmax=capacity[0],
            njmax=capacity[1],
            mujoco=ref.mujoco_cfg_from_model(cpu_model, timestep=timestep),
        ),
        decimation=cpu.frame_skip,
        episode_length_s=1e9
        if task.episode_length_s is None
        else task.episode_length_s,
        auto_reset=task.reset.auto_reset,
    )
