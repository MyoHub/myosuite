# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""mjlab twin of ``myoMimic-v0`` (``myosuite.envs.tasks.mimic.tracking.env.MimicEnv``).

Preset, overrides, model, control step and muscle-command features are read from the
CPU registration (``EnvConfig.task_kwargs``), so both halves are one MDP: the body on a
plane with the foot contact sensors, the CPU physics options, excitations clipped to
[0, 1], the ``policy`` and ``goal`` observation groups, MimicReward, the failure rule
and the clip end as a time-out.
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
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from myosuite.core.muscle_conditions import apply_sarcopenia_to_spec
from myosuite.envs.backends.mjlab.tasks import cpu_reference as ref
from myosuite.envs.backends.mjlab.tasks import mdp as base_mdp
from myosuite.envs.tasks.mimic.tracking.config import MimicTaskCfg, resolve_task
from myosuite.envs.tasks.mimic.tracking.models import (
    DEFAULT_MODEL,
    GROUND_BODY,
    TOUCH_SENSOR,
    MimicModelCfg,
    compiled_body,
    compiled_scene,
    model_cfg,
)

import myosuite.envs.tasks.mimic.mjlab_mdp as mdp
from myosuite.envs.tasks.mimic.mjlab_commands import MotionCommandCfg

ENTITY = "robot"
CMD = {"command_name": "motion"}
_NJMAX, _NCONMAX = 768, 96  # MuscleMimic's per-env MuJoCo-Warp budget for this body


def _body_spec(
    model: MimicModelCfg,
    self_collisions: bool,
    sarcopenia: dict | None,
    subject_profile: Any = None,
    key_qpos: tuple[float, ...] | None = None,
) -> mujoco.MjSpec:
    spec = model.build_spec(self_collisions, subject_profile=subject_profile)
    if sarcopenia is not None:
        apply_sarcopenia_to_spec(spec, force_scale=sarcopenia.get("force_scale", 0.5))
    if key_qpos is not None:
        for k in list(spec.keys):
            spec.delete(k)
        spec.add_key(name="init_state", qpos=list(key_qpos))
    return spec


def _entity_cfg(
    model: MimicModelCfg,
    task: MimicTaskCfg,
    cpu: ref.CpuTaskSpec,
    subject_profile: Any = None,
) -> EntityCfg:
    m = compiled_body(model.name, subject_profile=subject_profile)
    root_q = m.qpos0[:7]
    has_ball = any(int(t) == int(mujoco.mjtJoint.mjJNT_BALL) for t in m.jnt_type)
    actuators: list[XmlActuatorCfg] = [
        XmlActuatorCfg(
            target_names_expr=model.muscle_tendon_expr,
            transmission_type=TransmissionType.TENDON,
            command_field="effort",
        )
    ]
    joint_act_targets = [
        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(tid))
        for trn, tid in zip(m.actuator_trntype, m.actuator_trnid[:, 0])
        if int(trn) == int(mujoco.mjtTrn.mjTRN_JOINT)
    ]
    if joint_act_targets:
        actuators.append(
            XmlActuatorCfg(
                target_names_expr=tuple(
                    f"^{n}$" for n in dict.fromkeys(joint_act_targets) if n
                ),
                transmission_type=TransmissionType.JOINT,
                command_field="effort",
            )
        )
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=tuple(map(float, root_q[:3])),
            rot=tuple(map(float, root_q[3:7])),
            joint_pos=None if has_ball else {".*": 0.0},
            joint_vel={".*": 0.0},
        ),
        spec_fn=functools.partial(
            _body_spec,
            model,
            task.self_collisions,
            cpu.wrapper_kwargs("SarcopeniaWrapper"),
            subject_profile,
            tuple(map(float, m.qpos0)) if has_ball else None,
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
    task = resolve_task(kw.get("preset", "supermimic"), kw.get("overrides"))
    model = model_cfg(kw.get("model", DEFAULT_MODEL))
    subject_profile = kw.get("subject_profile")
    if play:
        task = dataclasses.replace(
            task,
            episode_length_s=None,
            reset=dataclasses.replace(task.reset, mode="start", auto_reset=True),
        )
    cpu_model = compiled_scene(
        model.name, task.self_collisions, subject_profile=subject_profile
    )
    timestep = float(cpu_model.opt.timestep)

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
    # excitations clipped to [0, 1], as MimicEnv.step
    action = ref.action_cfg(cpu, ENTITY, action_range=(0.0, 1.0), muscle_sigmoid=False)
    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"),
            num_envs=1 if play else 1024,
            entities={ENTITY: _entity_cfg(model, task, cpu, subject_profile)},
            sensors=(
                ContactSensorCfg(
                    name=TOUCH_SENSOR,
                    primary=ContactMatch(
                        mode="body", pattern=model.foot_bodies, entity=ENTITY
                    ),
                    secondary=ContactMatch(mode="body", pattern=GROUND_BODY),
                    fields=("force",),
                    reduce="netforce",
                ),
            ),
        ),
        observations=observations,
        actions={"muscles": action},
        commands={
            "motion": MotionCommandCfg(
                task=task,
                model=model.name,
                subject_profile=subject_profile,
                entity_name=ENTITY,
            )
        },
        events={},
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
            nconmax=_NCONMAX,
            njmax=_NJMAX,
            mujoco=ref.mujoco_cfg_from_model(cpu_model, timestep=timestep),
        ),
        decimation=cpu.frame_skip,
        episode_length_s=1e9
        if task.episode_length_s is None
        else task.episode_length_s,
        auto_reset=task.reset.auto_reset,
    )


from myosuite.envs.backends.mjlab.bootstrap import (  # noqa: E402
    finish_deferred_mjlab_bootstrap as _finish_deferred_mjlab_bootstrap,
)

_finish_deferred_mjlab_bootstrap(__name__)
del _finish_deferred_mjlab_bootstrap
