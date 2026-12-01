# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Leg walk environment — migrated from BaseV0 to MyoGymnasiumEnv.

Replaces walk_v0.WalkEnvV0 for myoLegWalk-v0 and variants, preserving its
observation schema with biomechanical discomfort and stride-symmetry rewards.
"""

from __future__ import annotations

import collections
import os
from collections.abc import Mapping, Sequence
from typing import Any

import mujoco
import numpy as np
import gymnasium as gym
from gymnasium.utils import EzPickle

from myosuite.core.body_scaling import scale_spec
from myosuite.core.model_builder import ModelBuilder
from myosuite.envs.muscle_stages import CtrlStageHost
from myosuite.envs.gymnasium_env import CpuEnvAccessor, MyoGymnasiumEnv
from myosuite.core.terms.base_reward import (
    WALK_DEFAULT_RWD_KEYS_AND_WEIGHTS,
    locomotion_solved,
    locomotion_streak,
    locomotion_sustained,
    walk_env_reward,
)
from myosuite.physics.joint_coupling import JointCouplings
from myosuite.physics.quat_math import quat2mat
from myosuite.core.terms.base_obs import com_linear_velocity

WALK_LEG_JOINT_NAMES: tuple[str, ...] = (
    "hip_flexion_l",
    "hip_flexion_r",
    "hip_adduction_l",
    "hip_adduction_r",
    "hip_rotation_l",
    "hip_rotation_r",
    "knee_angle_l",
    "knee_angle_r",
    "ankle_angle_l",
    "ankle_angle_r",
    "subtalar_angle_l",
    "subtalar_angle_r",
    "mtp_angle_l",
    "mtp_angle_r",
)


def walk_leg_discomfort_qpos_indices(
    joint_names: Sequence[str],
    jnt_qposadr: Sequence[int],
    couplings: JointCouplings,
) -> tuple[int, ...]:
    """Independent ``qpos`` indices of ``WALK_LEG_JOINT_NAMES`` present in the model."""
    excluded = set(int(i) for i in couplings.locked_qpos) | set(
        int(i) for i in couplings.dep_qpos
    )
    adr_by_name = {
        name: int(adr) for name, adr in zip(joint_names, jnt_qposadr, strict=True)
    }
    return tuple(
        adr_by_name[n]
        for n in WALK_LEG_JOINT_NAMES
        if n in adr_by_name and adr_by_name[n] not in excluded
    )


def sagittal_flexion_sign(axis_z: float) -> float:
    """Sign mapping joint ``qpos`` to plantarflexion / toe curl from local ``z`` axis.

    In OpenSim/MyoSim foot frames (``+x`` anterior, ``+y`` superior, ``+z`` lateral
    right), a ``+z`` joint axis makes ``+qpos`` dorsiflexion (so plantarflexion/curl
    is ``-1.0``), whereas a ``-z`` axis (such as ``myolegs`` MTP) makes ``+qpos`` curl (``+1.0``).
    """
    return -1.0 if float(axis_z) >= 0.0 else 1.0


def mask_discomfort_limits(
    lo: Any, hi: Any, limited: Any, active_qpos_indices: Sequence[int]
) -> tuple[Any, Any, Any]:
    """Return ``(lo, hi, active_limited)`` restricted to *active_qpos_indices* without mutating *limited*."""
    mask = limited.clone() if hasattr(limited, "clone") else limited.copy()
    mask[:] = False
    for qa in active_qpos_indices:
        if 0 <= int(qa) < mask.shape[0]:
            mask[int(qa)] = True
    return lo, hi, mask & limited


class LegWalkEnvV0(CtrlStageHost, MyoGymnasiumEnv, EzPickle):
    """Locomotion task for the musculoskeletal leg model.

    Migrated from walk_v0.WalkEnvV0 (BaseV0) with shared biomechanical locomotion rewards.

    ``scales`` and ``total_mass`` build the model for a subject with
    :func:`myosuite.core.body_scaling.scale_model` (the mjlab twin builds the
    same model). Spaces are unchanged; the reset keyframe keeps its nominal
    ground clearance. Fall threshold ``min_height`` stays a task parameter.
    """

    supports_scales = True

    DEFAULT_OBS_KEYS = [
        "qpos_without_xy",
        "qvel",
        "com_vel",
        "torso_angle",
        "feet_heights",
        "height",
        "feet_rel_positions",
        "phase_var",
        "muscle_length",
        "muscle_velocity",
        "muscle_force",
    ]
    DEFAULT_RWD_KEYS_AND_WEIGHTS = dict(WALK_DEFAULT_RWD_KEYS_AND_WEIGHTS)

    MYO_CREDIT = """\
    MyoSuite: A contact-rich simulation suite for musculoskeletal motor control
        Vittorio Caggiano, Huawei Wang, Guillaume Durandau, Massimo Sartori, Vikash Kumar
        L4DC-2019 | https://sites.google.com/view/myosuite
    """

    def __init__(
        self,
        model_path: str | None = None,
        obsd_model_path: str | None = None,
        seed: int | None = None,
        obs_keys: list | None = None,
        weighted_reward_keys: dict[str, float] | None = None,
        min_height: float = 0.8,
        max_rot: float = 0.8,
        hip_period: int = 100,
        reset_type: str = "init",
        target_x_vel: float = 0.0,
        target_y_vel: float = 1.2,
        target_rot: np.ndarray | None = None,
        normalize_act: bool = True,
        frame_skip: int = 10,
        scales: Mapping[str, Any] | str | os.PathLike[str] | None = None,
        total_mass: float | None = None,
        subject_profile: Any = None,
        model_recipe: str | None = None,
        reward_mode: str = "default",
        **kwargs: Any,
    ) -> None:
        if reward_mode not in ("default", "task_only"):
            raise ValueError(
                f"reward_mode must be 'default' or 'task_only', got {reward_mode!r}"
            )
        self.reward_mode = reward_mode
        MyoGymnasiumEnv.__init__(
            self, frame_skip=frame_skip, render_mode=kwargs.get("render_mode")
        )
        EzPickle.__init__(
            self,
            model_path,
            obsd_model_path,
            seed,
            obs_keys=obs_keys or self.DEFAULT_OBS_KEYS,
            weighted_reward_keys=weighted_reward_keys,
            min_height=min_height,
            max_rot=max_rot,
            hip_period=hip_period,
            reset_type=reset_type,
            target_x_vel=target_x_vel,
            target_y_vel=target_y_vel,
            target_rot=target_rot,
            normalize_act=normalize_act,
            frame_skip=frame_skip,
            scales=scales,
            total_mass=total_mass,
            subject_profile=subject_profile,
            model_recipe=model_recipe,
            reward_mode=reward_mode,
            **kwargs,
        )

        if model_recipe is not None:
            from myosuite.core.model_builder import build_from_recipe
            from myosuite.physics.compliant_plant import prepare_spec_for_plant

            recipe_kw = (
                {"subject_profile": subject_profile}
                if subject_profile is not None
                else {}
            )
            if scales is None and total_mass is None:
                self.model, self._mj_spec = build_from_recipe(model_recipe, **recipe_kw)
            else:
                _, self._mj_spec = build_from_recipe(model_recipe, **recipe_kw)
                self._mj_spec = prepare_spec_for_plant(
                    scale_spec(self._mj_spec, scales, total_mass=total_mass)
                )
                self.model = self._mj_spec.compile()
        else:
            if model_path is None:
                from myosuite.envs.assets._resolve import resolve_leg_xml

                model_path = str(resolve_leg_xml("myolegs_with_torso.xml"))
            builder = ModelBuilder.from_xml_file(model_path)
            if subject_profile is not None:
                builder = builder.apply_subject_profile(subject_profile)
            if scales is None and total_mass is None:
                self.model, self._mj_spec = builder.build()
            else:
                from myosuite.physics.compliant_plant import prepare_spec_for_plant

                self._mj_spec = builder.build_spec()
                self._mj_spec = prepare_spec_for_plant(
                    scale_spec(self._mj_spec, scales, total_mass=total_mass)
                )
                self.model = self._mj_spec.compile()
        self.data = mujoco.MjData(self.model)
        self._ctrl_dt = float(self.model.opt.timestep * frame_skip)

        self.min_height = min_height
        self.max_rot = max_rot
        self.hip_period = hip_period
        self.reset_type = reset_type
        self.target_x_vel = target_x_vel
        self.target_y_vel = target_y_vel
        self.target_rot = target_rot
        self.steps = 0
        self._on_target_steps = 0
        self.normalize_act = normalize_act

        if self.model.nkey > 0:
            self._init_qpos = self.model.key_qpos[0].copy()
            self._init_qvel = np.zeros_like(self.model.key_qvel[0]).copy()
        else:
            self._init_qpos = self.model.qpos0.copy()
            self._init_qvel = np.zeros(self.model.nv, dtype=np.float64)

        self.rwd_keys_wt = weighted_reward_keys or dict(
            self.DEFAULT_RWD_KEYS_AND_WEIGHTS
        )
        self.obs_keys = list(obs_keys or self.DEFAULT_OBS_KEYS)
        if self.model.na > 0 and "act" not in self.obs_keys:
            self.obs_keys.append("act")

        self._muscle_act_ind = self.model.actuator_dyntype == mujoco.mjtDyn.mjDYN_MUSCLE

        try:
            tid = self.model.geom("terrain").id
            self.model.geom_rgba[tid, 3] = 0.0
            self.model.geom_pos[tid] = np.array([0.0, 0.0, -10.0])
        except (KeyError, AttributeError):
            # Flat-ground models have no "terrain" geom to hide; nothing to do.
            pass

        self._input_seed = seed
        import gymnasium as _gym

        _gym.Env.reset(self, seed=seed)

        self._accessor = CpuEnvAccessor(self.model, self.data, self._ctrl_dt)

        # Indices for walk_env_reward (shared term).
        def _qadr(name: str) -> int:
            return int(self.model.jnt_qposadr[self.model.joint(name).id])

        def _opt_qadr_and_signs(
            *names: str,
        ) -> tuple[tuple[int, ...], tuple[float, ...]]:
            adrs: list[int] = []
            signs: list[float] = []
            for n in names:
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
                if jid >= 0:
                    adrs.append(int(self.model.jnt_qposadr[jid]))
                    signs.append(sagittal_flexion_sign(self.model.jnt_axis[jid, 2]))
            return tuple(adrs), tuple(signs)

        self._hip_flex_indices = (_qadr("hip_flexion_l"), _qadr("hip_flexion_r"))
        self._hip_angle_indices = (
            _qadr("hip_adduction_l"),
            _qadr("hip_adduction_r"),
            _qadr("hip_rotation_l"),
            _qadr("hip_rotation_r"),
        )
        self._subtalar_indices, _ = _opt_qadr_and_signs(
            "subtalar_angle_l", "subtalar_angle_r"
        )
        self._ankle_indices, self._ankle_plantar_signs = _opt_qadr_and_signs(
            "ankle_angle_l", "ankle_angle_r"
        )
        self._mtp_indices, self._mtp_curl_signs = _opt_qadr_and_signs(
            "mtp_angle_l", "mtp_angle_r"
        )
        joint_names = tuple(self.model.joint(i).name for i in range(self.model.njnt))
        discomfort_qpos = walk_leg_discomfort_qpos_indices(
            joint_names,
            tuple(int(a) for a in self.model.jnt_qposadr),
            JointCouplings.from_model(self.model),
        )
        self._indep_joint_limits = mask_discomfort_limits(
            *self._accessor.joint_limits(), discomfort_qpos
        )
        obs = self._obs_dict_to_vec(self._get_obs_dict(self._accessor))
        self.observation_space = self._unbounded_obs_space(obs.size)
        self.action_space = self._build_normalized_action_space(normalize_act)

    def _apply_action(self, action: np.ndarray) -> None:
        ctrl = np.clip(action, self.action_space.low, self.action_space.high).astype(
            np.float64
        )
        if self.model.na > 0 and self.normalize_act:
            ctrl[self._muscle_act_ind] = self._map_muscle_excitation(
                ctrl[self._muscle_act_ind]
            )
        elif self.normalize_act and self.model.nu > 0:
            cr = self.model.actuator_ctrlrange
            ctrl = cr[:, 0] + ctrl * (cr[:, 1] - cr[:, 0])
        ctrl = self._run_ctrl_stages(ctrl)
        self.data.ctrl[:] = ctrl

    def _get_com(self) -> np.ndarray:
        mass = np.expand_dims(self.model.body_mass, -1)
        return np.sum(mass * self.data.xipos, 0) / np.sum(mass)

    def _get_com_velocity(self) -> np.ndarray:
        model, data = self.model, self.data
        velocity = com_linear_velocity(
            np,
            model.body_mass,
            data.cvel,
            data.xipos,
            data.subtree_com[model.body_rootid],
        )
        return -velocity[:2]  # the model faces -y

    def _get_height(self) -> float:
        return float(self._get_com()[2])

    def _get_torso_angle(self) -> np.ndarray:
        body_id = self.model.body("torso").id
        return self.data.xquat[body_id].copy()

    def _get_feet_heights(self) -> np.ndarray:
        foot_id_l = self.model.body("talus_l").id
        foot_id_r = self.model.body("talus_r").id
        return np.array(
            [
                float(self.data.xpos[foot_id_l][2]),
                float(self.data.xpos[foot_id_r][2]),
            ]
        )

    def _get_feet_relative_position(self) -> np.ndarray:
        foot_id_l = self.model.body("talus_l").id
        foot_id_r = self.model.body("talus_r").id
        pelvis = self.model.body("pelvis").id
        return np.array(
            [
                self.data.xpos[foot_id_l] - self.data.xpos[pelvis],
                self.data.xpos[foot_id_r] - self.data.xpos[pelvis],
            ]
        )

    def _get_angle(self, names: list[str]) -> np.ndarray:
        return np.array(
            [
                float(self.data.qpos[self.model.jnt_qposadr[self.model.joint(n).id]])
                for n in names
            ]
        )

    def _get_vel_reward(self) -> float:
        vel = self._get_com_velocity()
        return float(
            np.exp(-np.square(self.target_y_vel - vel[1]))
            + np.exp(-np.square(self.target_x_vel - vel[0]))
        )

    def _get_ref_rotation_rew(self) -> float:
        target_rot = (
            self.target_rot if self.target_rot is not None else self._init_qpos[3:7]
        )
        return float(
            np.exp(-np.linalg.norm(5.0 * (self.data.qpos[3:7].copy() - target_rot)))
        )

    def _get_joint_angle_rew(self, joint_names: list[str]) -> float:
        mag = float(np.mean(np.abs(self._get_angle(joint_names))))
        return float(np.exp(-5 * mag))

    def _get_done(self) -> int:
        if self._get_height() < self.min_height:
            return 1
        if self._get_rot_condition():
            return 1
        return 0

    def _get_rot_condition(self) -> int:
        # Root freejoint quat: legacy v0 models put -90 deg z on qpos[3:7] so local +x
        # faces -y; composed v1 models put -90 deg z inside "Full Body" so local -y faces -y.
        quat = self.data.qpos[3:7].copy()
        target_rot = (
            self.target_rot if self.target_rot is not None else self._init_qpos[3:7]
        )
        fwd_local = (
            np.array([1.0, 0.0, 0.0])
            if abs(float(target_rot[3])) > 0.5
            else np.array([0.0, -1.0, 0.0])
        )
        return 1 if np.abs((quat2mat(quat) @ fwd_local)[0]) > self.max_rot else 0

    def _muscle_lengths(self) -> np.ndarray:
        return self.data.actuator_length.copy()

    def _muscle_forces(self) -> np.ndarray:
        return np.clip(self.data.actuator_force / 1000, -100, 100)

    def _muscle_velocities(self) -> np.ndarray:
        return np.clip(self.data.actuator_velocity, -100, 100)

    def _get_obs_dict(self, accessor: CpuEnvAccessor) -> dict[str, np.ndarray]:
        t = accessor.time()
        qpos = accessor.joint_pos()
        qvel = accessor.joint_vel() * accessor.dt()
        phase_var = (self.steps / self.hip_period) % 1
        obs: dict[str, np.ndarray] = {
            "t": np.array([t]),
            "time": np.array([t]),
            "qpos_without_xy": qpos[2:].copy(),
            "qvel": qvel.copy(),
            "com_vel": np.array([self._get_com_velocity().copy()]),
            "torso_angle": np.array([self._get_torso_angle().copy()]),
            "feet_heights": self._get_feet_heights().copy(),
            "height": np.array([self._get_height()]),
            "feet_rel_positions": self._get_feet_relative_position().copy(),
            "phase_var": np.array([phase_var], dtype=np.float32),
            "muscle_length": self._muscle_lengths(),
            "muscle_velocity": self._muscle_velocities(),
            "muscle_force": self._muscle_forces(),
        }
        if self.model.na > 0:
            obs["act"] = accessor.muscle_act()
        return obs

    def _obs_dict_to_vec(self, obs_dict: dict[str, np.ndarray]) -> np.ndarray:
        return self._obs_keys_to_vec(obs_dict)

    def get_reward_dict(self, obs_dict: dict[str, np.ndarray]) -> dict[str, Any]:
        target_rot = (
            self.target_rot if self.target_rot is not None else self._init_qpos[3:7]
        )
        task_state: dict[str, Any] = {
            "qpos": self.data.qpos.copy(),
            "height": float(obs_dict["height"][0]),
            "com_vel": np.asarray(obs_dict["com_vel"][0]),
            "phase_var": obs_dict["phase_var"],
            "feet_rel_positions": obs_dict["feet_rel_positions"],
            "joint_limits": self._indep_joint_limits,
        }
        if self.model.na > 0 and "act" in obs_dict:
            task_state["act"] = obs_dict["act"]
        term_rwd = walk_env_reward(
            self._accessor,
            task_state,
            hip_flex_indices=self._hip_flex_indices,
            hip_angle_indices=self._hip_angle_indices,
            target_rot=target_rot,
            target_vel=(self.target_x_vel, self.target_y_vel),
            min_height=self.min_height,
            max_rot=self.max_rot,
            subtalar_indices=self._subtalar_indices,
            ankle_indices=self._ankle_indices,
            mtp_indices=self._mtp_indices,
            ankle_plantar_sign=self._ankle_plantar_signs,
            mtp_curl_sign=self._mtp_curl_signs,
        )
        vel_reward = float(term_rwd["vel_reward"])
        joint_discomfort = float(term_rwd["joint_discomfort"])
        done = self._get_done()
        com_vel = np.asarray(task_state["com_vel"]).ravel()
        vel_error = float(
            np.hypot(self.target_x_vel - com_vel[0], self.target_y_vel - com_vel[1])
        )
        on_target = bool(
            locomotion_solved(
                np, vel_error, bool(done), joint_discomfort=joint_discomfort
            )
        )
        streak = locomotion_streak(self._on_target_steps, on_target)
        rwd_dict = collections.OrderedDict(
            (
                ("vel_reward", vel_reward),
                ("cyclic_hip", float(term_rwd["cyclic_hip"])),
                ("ref_rot", float(term_rwd["ref_rot"])),
                ("joint_angle_rew", float(term_rwd["joint_angle_rew"])),
                ("joint_discomfort", joint_discomfort),
                ("posture_discomfort", float(term_rwd["posture_discomfort"])),
                ("gait_asymmetry", float(term_rwd["gait_asymmetry"])),
                ("muscle_effort", float(term_rwd["muscle_effort"])),
                ("act_mag", float(term_rwd["act_mag"])),
                ("sparse", vel_reward),
                ("solved", bool(locomotion_sustained(streak, self.dt))),
                ("on_target", on_target),
                ("done", done),
            )
        )
        if self.reward_mode == "task_only":
            rwd_dict["dense"] = float(rwd_dict["solved"]) - (
                1.0 if bool(done) and not bool(rwd_dict["solved"]) else 0.0
            )
        else:
            rwd_dict["dense"] = float(
                np.sum(
                    [
                        self.rwd_keys_wt[k] * rwd_dict[k]
                        for k in self.rwd_keys_wt
                        if k in rwd_dict
                    ]
                )
            )
        return rwd_dict

    def _get_randomized_initial_state(self) -> tuple[np.ndarray, np.ndarray]:
        if self.model.nkey >= 4:
            k_idx = 2 if self.np_random.uniform() < 0.5 else 3
            qpos = self.model.key_qpos[k_idx].copy()
            qvel = self.model.key_qvel[k_idx].copy()
        elif self.model.nkey > 0:
            qpos = self.model.key_qpos[0].copy()
            qvel = self.model.key_qvel[0].copy()
        else:
            qpos = self._init_qpos.copy()
            qvel = self._init_qvel.copy()
        rot_state = qpos[3:7].copy()
        height = qpos[2]
        noise = self.np_random.normal(0, 0.02, size=qpos.shape)
        # Keep any quaternion ball joints unit-length
        for j in range(self.model.njnt):
            if self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL:
                qa = int(self.model.jnt_qposadr[j])
                noise[qa : qa + 4] = 0.0
        qpos = qpos + noise
        qpos[3:7] = rot_state
        qpos[2] = height
        return qpos, qvel

    def reset_task(self, np_random: np.random.Generator) -> dict[str, Any]:
        return {}

    def step(
        self, action: np.ndarray, **kwargs: Any
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self._apply_action(action)
        self._step_physics()
        self.steps += 1
        self._accessor = CpuEnvAccessor(self.model, self.data, self._ctrl_dt)
        obs_dict = self._get_obs_dict(self._accessor)
        rwd_dict = self.get_reward_dict(obs_dict)
        self._on_target_steps = locomotion_streak(
            self._on_target_steps, rwd_dict["on_target"]
        )
        return self._finalize_step(obs_dict, rwd_dict)

    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
        **kwargs: Any,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        import gymnasium as _gym

        _gym.Env.reset(self, seed=seed)
        self._run_reset_stages()
        self.steps = 0
        self._on_target_steps = 0
        mujoco.mj_resetData(self.model, self.data)
        if self.reset_type == "random":
            qpos, qvel = self._get_randomized_initial_state()
        elif self.reset_type == "init" and self.model.nkey >= 3:
            qpos = self.model.key_qpos[2].copy()
            qvel = self.model.key_qvel[2].copy()
        else:
            qpos = self._init_qpos.copy()
            qvel = self._init_qvel.copy()
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        self._project_joint_couplings()
        self._refresh_physics_after_reset()
        self._task_state = self.reset_task(self.np_random)
        self._accessor = CpuEnvAccessor(self.model, self.data, self._ctrl_dt)
        obs = self._obs_dict_to_vec(self._get_obs_dict(self._accessor))
        obs = self._ensure_obs_gymnasium_compliant(obs)
        return obs, {}

    @property
    def dt(self) -> float:
        return self._ctrl_dt


class LegTerrainEnvV0(LegWalkEnvV0):
    """Terrain locomotion (rough/hilly/stairs); extends LegWalkEnvV0.

    Migrated from walk_v0.TerrainEnvV0 (BaseV0). Same obs/reward + knee done.
    Its knee threshold (0.61 m) is fixed for the nominal body, so it takes no
    ``scales``.
    """

    supports_scales = False

    def __init__(
        self,
        model_path: str,
        obsd_model_path: str | None = None,
        seed: int | None = None,
        terrain: str = "rough",
        variant: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model_path,
            obsd_model_path=obsd_model_path,
            seed=seed,
            **kwargs,
        )
        # Re-record ctor args so pickling keeps terrain/variant (parent omits them).
        EzPickle.__init__(
            self,
            model_path,
            obsd_model_path,
            seed,
            terrain=terrain,
            variant=variant,
            **kwargs,
        )
        self.terrain = terrain
        self.variant = variant

    def _get_done(self) -> int:
        if self._get_height() < self.min_height:
            return 1
        if self._get_rot_condition():
            return 1
        if self._get_knee_condition():
            return 1
        return 0

    def _get_knee_condition(self) -> int:
        feet_heights = self._get_feet_heights()
        com_height = self._get_height()
        return 1 if com_height - float(np.mean(feet_heights)) < 0.61 else 0

    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        gym.Env.reset(self, seed=seed)
        self._run_reset_stages()
        self.steps = 0
        self._on_target_steps = 0
        rng = self.np_random
        if self.terrain == "rough":
            rough = rng.uniform(low=-0.5, high=0.5, size=(10000,))
            normalized_data = (rough - np.min(rough)) / (np.max(rough) - np.min(rough))
            scalar, offset = 0.08, 0.02
            self.model.hfield_data[:] = normalized_data * scalar - offset
        elif self.terrain == "hilly":
            flat_length, frequency = 3000, 3
            scalar = (
                0.63
                if self.variant == "fixed"
                else float(rng.uniform(low=0.53, high=0.73))
            )
            combined_data = np.concatenate(
                (
                    -2 * np.ones(flat_length),
                    -2
                    + 0.5
                    * (
                        np.sin(
                            np.linspace(0, frequency * np.pi, int(1e4 - flat_length))
                            + np.pi / 2
                        )
                        - 1
                    ),
                )
            )
            normalized_data = (combined_data - combined_data.min()) / (
                combined_data.max() - combined_data.min()
            )
            self.model.hfield_data[:] = np.flip(
                normalized_data.reshape(100, 100) * scalar, [0, 1]
            ).reshape(10000)
        elif self.terrain == "stairs":
            num_stairs = 12
            stair_height = 0.1
            flat = 5200 - (1e4 - 5200) % num_stairs
            stairs_width = (1e4 - flat) // num_stairs
            scalar = (
                2.5
                if self.variant == "fixed"
                else float(rng.uniform(low=1.5, high=3.5))
            )
            stair_parts = [
                np.full((int(stairs_width // 100), 100), -2 + stair_height * j)
                for j in range(num_stairs)
            ]
            new_terrain_data = np.concatenate(
                [np.full((int(flat // 100), 100), -2)] + stair_parts, axis=0
            )
            normalized_data = (new_terrain_data + 2) / (2 + stair_height * num_stairs)
            self.model.hfield_data[:] = np.flip(
                normalized_data.reshape(100, 100) * scalar, [0, 1]
            ).reshape(10000)
        tid = self.model.geom("terrain").id
        self._upload_hfield_to_renderers(int(self.model.geom_dataid[tid]))
        self.model.geom_rgba[tid, 3] = 1.0
        self.model.geom_pos[tid] = np.array([0.0, 0.0, 0.0])
        self.model.geom_contype[tid] = 1
        self.model.geom_conaffinity[tid] = 1

        mujoco.mj_resetData(self.model, self.data)
        if self.reset_type == "random":
            qpos, qvel = self._get_randomized_initial_state()
        elif self.reset_type == "init" and self.model.nkey >= 3:
            qpos = self.model.key_qpos[2].copy()
            qvel = self.model.key_qvel[2].copy()
        else:
            qpos = self._init_qpos.copy()
            qvel = self._init_qvel.copy()
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        self._project_joint_couplings()
        self._refresh_physics_after_reset()
        self._task_state = self.reset_task(self.np_random)
        self._accessor = CpuEnvAccessor(self.model, self.data, self._ctrl_dt)
        obs = self._obs_dict_to_vec(self._get_obs_dict(self._accessor))
        obs = self._ensure_obs_gymnasium_compliant(obs)
        return obs, {}
