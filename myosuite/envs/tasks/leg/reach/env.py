# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Leg (torso) reach environment — migrated from BaseV0 to MyoGymnasiumEnv.

Replaces walk_v0.ReachEnvV0 for myoLegStandRandom-v0 and variants.
Preserves identical obs/reward schema and semantics for parity.
"""

from __future__ import annotations

import collections
from typing import Any

import mujoco
import numpy as np
from gymnasium.utils import EzPickle

from myosuite.core.model_builder import ModelBuilder
from myosuite.envs.muscle_stages import CtrlStageHost
from myosuite.envs.gymnasium_env import CpuEnvAccessor, MyoGymnasiumEnv


class LegReachEnvV0(CtrlStageHost, MyoGymnasiumEnv, EzPickle):
    """Torso/leg reaching task: stand still and reach target site positions.

    Migrated from walk_v0.ReachEnvV0 (BaseV0). Same obs/reward contract.
    """

    supports_subject_profile = True

    DEFAULT_OBS_KEYS = ["qpos", "qvel", "tip_pos", "reach_err"]
    DEFAULT_RWD_KEYS_AND_WEIGHTS = {
        "reach": 1.0,
        "bonus": 4.0,
        "penalty": 50,
        "act_reg": 1,
    }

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
        target_reach_range: dict | None = None,
        joint_random_range: tuple[float, float] = (0.0, 0.0),
        far_th: float = 0.35,
        obs_keys: list | None = None,
        weighted_reward_keys: dict[str, float] | None = None,
        normalize_act: bool = True,
        frame_skip: int = 10,
        model_recipe: str | None = None,
        subject_profile: Any = None,
        **kwargs: Any,
    ) -> None:
        MyoGymnasiumEnv.__init__(
            self, frame_skip=frame_skip, render_mode=kwargs.get("render_mode")
        )
        EzPickle.__init__(
            self,
            model_path,
            obsd_model_path,
            seed,
            target_reach_range=target_reach_range,
            joint_random_range=joint_random_range,
            far_th=far_th,
            obs_keys=obs_keys or self.DEFAULT_OBS_KEYS,
            weighted_reward_keys=weighted_reward_keys
            or self.DEFAULT_RWD_KEYS_AND_WEIGHTS,
            normalize_act=normalize_act,
            frame_skip=frame_skip,
            model_recipe=model_recipe,
            subject_profile=subject_profile,
            **kwargs,
        )

        if target_reach_range is None:
            raise ValueError("target_reach_range is required")

        if model_recipe is not None:
            from myosuite.core.model_builder import build_from_recipe

            recipe_kw = (
                {"subject_profile": subject_profile}
                if subject_profile is not None
                else {}
            )
            self.model, self._mj_spec = build_from_recipe(model_recipe, **recipe_kw)
        else:
            if model_path is None:
                raise ValueError("Either model_path or model_recipe is required")
            builder = ModelBuilder.from_xml_file(model_path)
            if subject_profile is not None:
                builder = builder.apply_subject_profile(subject_profile)
            self.model, self._mj_spec = builder.build()
        self.data = mujoco.MjData(self.model)
        self._ctrl_dt = float(self.model.opt.timestep * frame_skip)

        self.target_reach_range = target_reach_range
        self.joint_random_range = joint_random_range
        self.far_th = far_th
        self.normalize_act = normalize_act

        self.tip_sids = [self.model.site(s).id for s in target_reach_range]
        self.target_sids = [
            self.model.site(s + "_target").id for s in target_reach_range
        ]

        self.rwd_keys_wt = weighted_reward_keys or self.DEFAULT_RWD_KEYS_AND_WEIGHTS
        self.obs_keys = list(obs_keys or self.DEFAULT_OBS_KEYS)
        if self.model.na > 0 and "act" not in self.obs_keys:
            self.obs_keys.append("act")

        self._muscle_act_ind = self.model.actuator_dyntype == mujoco.mjtDyn.mjDYN_MUSCLE

        self._init_qpos = self.model.key_qpos[0].copy()
        self._init_qvel = self.model.key_qvel[0].copy()

        geom_1_indices = np.where(self.model.geom_group == 1)[0]
        self.model.geom_rgba[geom_1_indices, 3] = 0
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
        full_obs = self._get_obs_dict(self._accessor)
        obs = self._obs_dict_to_vec(full_obs)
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
            ctrl = np.mean(cr, axis=-1) + ctrl * (cr[:, 1] - cr[:, 0]) / 2.0
        ctrl = self._run_ctrl_stages(ctrl)
        self.data.ctrl[:] = ctrl

    def _generate_qpos(self) -> np.ndarray:
        qpos_rand = self.np_random.uniform(
            low=self.joint_random_range[0],
            high=self.joint_random_range[1],
            size=self._init_qpos.shape,
        )
        qpos_new = self._init_qpos.copy()
        limited = self.model.jnt_limited.astype(bool)
        lim_adr = self.model.jnt_qposadr[limited]
        qpos_new[lim_adr] += qpos_rand[lim_adr]
        qpos_new[lim_adr] = np.clip(
            qpos_new[lim_adr],
            self.model.jnt_range[limited, 0],
            self.model.jnt_range[limited, 1],
        )
        return qpos_new

    def _generate_targets(self) -> None:
        for site_name, span in self.target_reach_range.items():
            sid = self.model.site(site_name).id
            sid_target = self.model.site(site_name + "_target").id
            # A site compiled at its body origin shares the body frame, and
            # mj_kinematics then ignores site_pos. Recompute it from site_pos.
            self.model.site_sameframe[sid_target] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
            self.model.site_pos[sid_target] = self.data.site_xpos[sid].copy()
            self.model.site_pos[sid_target] += self.np_random.uniform(
                low=span[0], high=span[1]
            )
        mujoco.mj_forward(self.model, self.data)

    def _get_obs_dict(self, accessor: CpuEnvAccessor) -> dict[str, np.ndarray]:
        tip_pos = np.concatenate(
            [accessor.site_xpos(sid).ravel() for sid in self.tip_sids]
        )
        target_pos = np.concatenate(
            [accessor.site_xpos(sid).ravel() for sid in self.target_sids]
        )
        obs: dict[str, np.ndarray] = {
            "time": np.array([accessor.time()]),
            "qpos": accessor.joint_pos(),
            "qvel": accessor.joint_vel() * accessor.dt(),
            "tip_pos": tip_pos,
            "target_pos": target_pos,
            "reach_err": target_pos - tip_pos,
        }
        if self.model.na > 0:
            obs["act"] = accessor.muscle_act()
        return obs

    def _obs_dict_to_vec(self, obs_dict: dict[str, np.ndarray]) -> np.ndarray:
        """Flatten only obs_keys from obs dict to match legacy observation vector."""
        return self._obs_keys_to_vec(obs_dict)

    def get_reward_dict(self, obs_dict: dict[str, np.ndarray]) -> dict[str, Any]:
        reach_dist = float(np.linalg.norm(obs_dict["reach_err"]))
        vel_dist = float(np.linalg.norm(obs_dict["qvel"]))
        act_mag = (
            float(np.linalg.norm(obs_dict.get("act", np.zeros(1)))) / self.model.na
            if self.model.na != 0
            else 0.0
        )
        t = float(np.squeeze(obs_dict["time"]))
        far_th = (
            self.far_th * len(self.tip_sids)
            if t > 2.0 * self._ctrl_dt
            else float("inf")
        )
        near_th = len(self.tip_sids) * 0.050
        rwd_dict = collections.OrderedDict(
            (
                ("reach", 10.0 - 1.0 * reach_dist - 10.0 * vel_dist),
                (
                    "bonus",
                    1.0 * (reach_dist < 2 * near_th) + 1.0 * (reach_dist < near_th),
                ),
                ("act_reg", -100.0 * act_mag),
                ("penalty", -1.0 * (reach_dist > far_th)),
                ("sparse", -1.0 * reach_dist),
                ("solved", reach_dist < near_th),
                ("done", reach_dist > far_th),
            )
        )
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

    def reset_task(self, np_random: np.random.Generator) -> dict[str, Any]:
        if np.ptp(self.joint_random_range) > 0:
            self.data.qpos[:] = self._generate_qpos()
        else:
            self.data.qpos[:] = self._init_qpos
        self.data.qvel[:] = self._init_qvel
        # Before the targets: they are placed relative to the reset pose.
        self._project_joint_couplings()
        mujoco.mj_forward(self.model, self.data)
        self._generate_targets()
        return {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self._apply_action(action)
        self._step_physics()
        self._accessor = CpuEnvAccessor(self.model, self.data, self._ctrl_dt)
        obs_dict = self._get_obs_dict(self._accessor)
        rwd_dict = self.get_reward_dict(obs_dict)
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
        mujoco.mj_resetData(self.model, self.data)
        self._task_state = self.reset_task(self.np_random)
        self._refresh_physics_after_reset()
        self._accessor = CpuEnvAccessor(self.model, self.data, self._ctrl_dt)
        obs = self._obs_dict_to_vec(self._get_obs_dict(self._accessor))
        obs = self._ensure_obs_gymnasium_compliant(obs)
        return obs, {}

    @property
    def dt(self) -> float:
        return self._ctrl_dt
