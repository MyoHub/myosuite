# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import collections
from collections.abc import Mapping, Sequence
from typing import Any

import mujoco
import numpy as np

import gymnasium as gym
from gymnasium.utils import EzPickle

from myosuite.core.model_builder import ModelBuilder, build_from_recipe
from myosuite.envs.muscle_stages import CtrlStageHost
from myosuite.envs.gymnasium_env import CpuEnvAccessor, MyoGymnasiumEnv
from myosuite.envs.myo.assets._resolve import warn_torso_pip_calibration_divergence
from myosuite.terms.base_action import (
    sigmoid_muscle_activation,
)


_ONE_DOF_JOINTS = (
    int(mujoco.mjtJoint.mjJNT_HINGE),
    int(mujoco.mjtJoint.mjJNT_SLIDE),
)


def torso_pose_target(
    joint_names: Sequence[str],
    joint_types: Sequence[int],
    target_jnt_range: Mapping[str, tuple[float, float]] | None,
) -> np.ndarray:
    """Target angle of each torso joint: the middle of its range, or 0 (upright).

    Args:
        joint_names: The model's joints in ``qpos`` order. They depend on the body.
        joint_types: Their types. Free joints (the exosuit's) have no target.
        target_jnt_range: ``(low, high)`` of the joints that have one.

    Raises:
        ValueError: If the torso has no joint of a name in *target_jnt_range*.
    """
    names = [n for n, t in zip(joint_names, joint_types) if t in _ONE_DOF_JOINTS]
    ranges = dict(target_jnt_range or {})
    unknown = sorted(set(ranges) - set(names))
    if unknown:
        raise ValueError(f"The torso has no joints {unknown}, only {names}")
    return np.array([np.mean(ranges.get(name, (0.0, 0.0))) for name in names])


class TorsoEnvV0(CtrlStageHost, MyoGymnasiumEnv, EzPickle):
    """Pose-tracking task for the musculoskeletal torso model.

    The environment presents a target angle for every joint of the torso and
    rewards the agent for minimising the angular distance.

    Args:
        model_path: MJCF path, used when no ``model_recipe`` kwarg is given.
        obsd_model_path: Unused (kept for API compatibility).
        seed: Random seed.
        viz_site_targets: Site names for target visualisation.
        target_jnt_range: Dict ``{joint_name: (min, max)}``. The target is the
            middle of the range, and 0 (upright) for the joints without one.
        target_jnt_value: Fixed target joint vector.
        reset_type: One of ``"none"``, ``"init"``, or ``"random"``.
        obs_keys: Observation keys.
        weighted_reward_keys: Dict ``{reward_key: weight}`` for dense reward.
        pose_thd: Threshold (rad) for task success.
        normalize_act: If ``True``, action space is ``[-1, 1]``.
        frame_skip: Number of MuJoCo substeps per :meth:`step` call.
    """

    DEFAULT_OBS_KEYS = ["qpos", "qvel", "pose_err"]
    DEFAULT_RWD_KEYS_AND_WEIGHTS = {
        "pose": 1.0,
        "bonus": 4.0,
        "act_reg": 1.0,
        "penalty": 50,
        "done": 0,
    }

    MYO_CREDIT = """\
    MyoSuite: A contact-rich simulation suite for musculoskeletal motor control
        Vittorio Caggiano, Huawei Wang, Guillaume Durandau, Massimo Sartori, Vikash Kumar
        L4DC-2019 | https://sites.google.com/view/myosuite
    """

    def __init__(
        self,
        model_path: str = "",
        obsd_model_path: str | None = None,
        seed: int | None = None,
        viz_site_targets: tuple | None = None,
        target_jnt_range: dict | None = None,
        target_jnt_value: list | None = None,
        reset_type: str = "init",
        obs_keys: list = DEFAULT_OBS_KEYS,
        weighted_reward_keys: dict[str, float] = DEFAULT_RWD_KEYS_AND_WEIGHTS,
        pose_thd: float = 0.25,
        normalize_act: bool = True,
        frame_skip: int = 10,
        **kwargs: Any,
    ) -> None:
        MyoGymnasiumEnv.__init__(
            self, frame_skip=frame_skip, render_mode=kwargs.get("render_mode")
        )
        # EzPickle must be called AFTER MyoGymnasiumEnv.__init__ to avoid
        # the cooperative super() chain resetting _ezpickle_args to ().
        EzPickle.__init__(
            self,
            model_path,
            obsd_model_path,
            seed,
            viz_site_targets=viz_site_targets,
            target_jnt_range=target_jnt_range,
            target_jnt_value=target_jnt_value,
            reset_type=reset_type,
            obs_keys=obs_keys,
            weighted_reward_keys=weighted_reward_keys,
            pose_thd=pose_thd,
            normalize_act=normalize_act,
            frame_skip=frame_skip,
            **kwargs,
        )

        # ── Load model ─────────────────────────────────────────────────────
        warn_torso_pip_calibration_divergence()
        model_recipe = kwargs.pop("model_recipe", None)
        if model_recipe is not None:
            self.model, self._mj_spec = build_from_recipe(model_recipe)
        else:
            self.model, self._mj_spec = ModelBuilder.from_xml_file(model_path).build()
        self.data = mujoco.MjData(self.model)
        self._ctrl_dt = float(self.model.opt.timestep * frame_skip)

        # ── Muscle actuators (action-pipeline stages come from wrappers)
        self._muscle_act_ind = self.model.actuator_dyntype == mujoco.mjtDyn.mjDYN_MUSCLE

        # ── Target configuration ───────────────────────────────────────────
        self.reset_type = reset_type
        self.pose_thd = pose_thd

        if target_jnt_value is not None and target_jnt_range is None:
            self.target_jnt_value = np.array(target_jnt_value)
        else:
            self.target_jnt_value = torso_pose_target(
                [self.model.joint(i).name for i in range(self.model.njnt)],
                self.model.jnt_type,
                target_jnt_range,
            )
        self._n_pose_jnts = len(self.target_jnt_value)  # they come first in qpos

        # ── Reward / obs config ────────────────────────────────────────────
        self.rwd_keys_wt = weighted_reward_keys
        self.obs_keys = list(obs_keys)
        if self.model.na > 0 and "act" not in self.obs_keys:
            self.obs_keys.append("act")

        # ── Action space ───────────────────────────────────────────────────
        self.normalize_act = normalize_act
        if normalize_act:
            act_low = -np.ones(self.model.nu, dtype=np.float32)
            act_high = np.ones(self.model.nu, dtype=np.float32)
        else:
            act_low = self.model.actuator_ctrlrange[:, 0].astype(np.float32)
            act_high = self.model.actuator_ctrlrange[:, 1].astype(np.float32)
        self.action_space = gym.spaces.Box(act_low, act_high, dtype=np.float32)

        # ── Initial state ──────────────────────────────────────────────────
        mujoco.mj_forward(self.model, self.data)
        init_qpos = self.data.qpos.ravel().copy()
        if normalize_act:
            actuated_jnt_ids = self.model.actuator_trnid[
                self.model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT, 0
            ]
            linear_jnt_mask = np.logical_or(
                self.model.jnt_type == mujoco.mjtJoint.mjJNT_SLIDE,
                self.model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE,
            )
            linear_jnt_ids = np.where(linear_jnt_mask)[0]
            linear_act_jnt_ids = np.intersect1d(actuated_jnt_ids, linear_jnt_ids)
            qpos_ids = self.model.jnt_qposadr[linear_act_jnt_ids]
            init_qpos[qpos_ids] = np.mean(
                self.model.jnt_range[linear_act_jnt_ids], axis=1
            )
        self._init_qpos = init_qpos
        self._init_qvel = self.data.qvel.ravel().copy()

        import gymnasium

        self._input_seed = seed
        gymnasium.Env.reset(self, seed=seed)

        # ── Observation space ──────────────────────────────────────────────
        self._accessor = CpuEnvAccessor(self.model, self.data, self._ctrl_dt)
        obs = self._obs_dict_to_vec(self.get_obs_dict(self._accessor))
        self.observation_space = self._unbounded_obs_space(obs.size)

    # ── Private helpers ────────────────────────────────────────────────────

    def _apply_action(self, action: np.ndarray) -> None:
        """Map action to MuJoCo ctrl and write to data.ctrl.

        Args:
            action: Action vector in the action-space (already clipped).
        """
        ctrl = action.copy()

        if self.model.na > 0 and self.normalize_act:
            ctrl[self._muscle_act_ind] = sigmoid_muscle_activation(
                ctrl[self._muscle_act_ind], np
            )
        elif self.normalize_act:
            ctrl_range = self.model.actuator_ctrlrange
            ctrl = (
                np.mean(ctrl_range, axis=-1)
                + ctrl * (ctrl_range[:, 1] - ctrl_range[:, 0]) / 2.0
            )

        ctrl = self._run_ctrl_stages(ctrl)

        self.data.ctrl[:] = ctrl

    # ── MyoGymnasiumEnv interface ──────────────────────────────────────────

    def _get_obs_dict(self, accessor: CpuEnvAccessor) -> dict[str, np.ndarray]:
        """Compute the observation dictionary.

        Args:
            accessor: CPU environment accessor.

        Returns:
            Filtered dict with obs_keys as keys.
        """
        qpos = accessor.joint_pos()
        obs: dict[str, np.ndarray] = {
            "time": np.array([accessor.time()]),
            "qpos": qpos,
            "qvel": accessor.joint_vel() * accessor.dt(),
            "act": accessor.muscle_act(),
            "pose_err": self.target_jnt_value - qpos[: self._n_pose_jnts],
        }
        return self._select_obs_keys(obs)

    def get_reward_dict(self, obs_dict: dict[str, np.ndarray]) -> dict[str, Any]:
        """Compute the reward dictionary.

        Args:
            obs_dict: Output of :meth:`get_obs_dict`.

        Returns:
            Ordered dict with reward components.
        """
        pose_dist = float(
            np.linalg.norm(obs_dict.get("pose_err", np.zeros(1)), axis=-1)
        )
        act_mag = float(np.linalg.norm(obs_dict.get("act", np.zeros(1)), axis=-1))
        if self.model.na != 0:
            act_mag = act_mag / self.model.na
        far_th = np.pi

        rwd_dict = collections.OrderedDict(
            (
                ("pose", -1.0 * pose_dist),
                (
                    "bonus",
                    1.0 * (pose_dist < self.pose_thd)
                    + 1.0 * (pose_dist < 1.5 * self.pose_thd),
                ),
                ("penalty", -1.0 * (pose_dist > far_th)),
                ("act_reg", -1.0 * act_mag),
                ("sparse", -1.0 * pose_dist),
                ("solved", pose_dist < self.pose_thd),
                ("done", pose_dist > far_th),
            )
        )
        rwd_dict["dense"] = float(
            np.sum([wt * rwd_dict[key] for key, wt in self.rwd_keys_wt.items()])
        )
        return rwd_dict

    def reset_task(self, np_random: np.random.Generator) -> dict[str, Any]:
        """Target is fixed (set at init); no per-episode sampling needed.

        Args:
            np_random: Unused.

        Returns:
            Empty task state dict.
        """
        return {}

    # ── Gymnasium step / reset ─────────────────────────────────────────────

    def step(self, action: np.ndarray, **kwargs: Any):
        """Advance the simulation by one control step.

        Args:
            action: Control command in the action space.
            **kwargs: Ignored compatibility kwargs (e.g. update_exteroception).

        Returns:
            Tuple ``(obs, reward, terminated, truncated, info)``.
        """
        action = np.clip(action, self.action_space.low, self.action_space.high)
        self._apply_action(action)
        self._step_physics()

        self._accessor = CpuEnvAccessor(self.model, self.data, self._ctrl_dt)
        obs_dict = self.get_obs_dict(self._accessor)
        rwd_dict = self.get_reward_dict(obs_dict)
        return self._finalize_step(obs_dict, rwd_dict)

    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
        **kwargs: Any,
    ):
        """Reset the environment to a new episode.

        Args:
            seed: Random seed for this episode.
            options: Unused.

        Returns:
            Tuple ``(obs, info)``.
        """
        import gymnasium

        gymnasium.Env.reset(self, seed=seed)

        self._run_reset_stages()

        if self.reset_type is None or self.reset_type == "none":
            # No physics reset; return current obs
            self._accessor = CpuEnvAccessor(self.model, self.data, self._ctrl_dt)
            obs = self._obs_dict_to_vec(self.get_obs_dict(self._accessor))
            obs = self._ensure_obs_gymnasium_compliant(obs)
            return obs, {}

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self._init_qpos
        self.data.qvel[:] = self._init_qvel

        if self.reset_type == "random":
            jnt_init = self.np_random.uniform(
                high=self.model.jnt_range[:, 1],
                low=self.model.jnt_range[:, 0],
            )
            self.data.qpos[:] = jnt_init

        mujoco.mj_forward(self.model, self.data)
        self._accessor = CpuEnvAccessor(self.model, self.data, self._ctrl_dt)
        obs = self._obs_dict_to_vec(self.get_obs_dict(self._accessor))
        obs = self._ensure_obs_gymnasium_compliant(obs)
        return obs, {}

    # ── Compatibility helpers ──────────────────────────────────────────────

    @property
    def dt(self) -> float:
        """Control timestep in seconds."""
        return self._ctrl_dt

    def get_obs(self) -> np.ndarray:
        """Return the current observation vector (legacy compat)."""
        self._accessor = CpuEnvAccessor(self.model, self.data, self._ctrl_dt)
        return self._obs_dict_to_vec(self.get_obs_dict(self._accessor))
