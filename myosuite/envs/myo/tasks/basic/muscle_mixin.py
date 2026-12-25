# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The CPU action mapping of the muscle envs; muscle stages come from wrappers."""

from __future__ import annotations

from typing import Any

import numpy as np

from myosuite.envs.muscle_stages import CtrlStageHost
from myosuite.terms.base_action import (
    apply_action_transform,
    resolve_action_transform,
)


class MuscleActionMixin(CtrlStageHost):
    """Map an action to MuJoCo ``ctrl``; the one place the action transform is applied.

    Noise, fatigue and reafferentation are not part of the env: wrappers install
    them as stages (:mod:`myosuite.envs.muscle_stages`) that run after the map.
    The host env provides ``model``, ``data``, ``normalize_act``, ``np_random``,
    ``action_space`` and ``_muscle_act_ind``. Envs differ only through the
    attributes below and ``motor_action_range``.
    """

    supports_action_transform = True

    clip_action_to_float64: bool = False
    """Clip the action to ``action_space`` and map it in float64. Otherwise the
    action keeps its dtype, so a float32 sigmoid is truncated to float32 as in the
    original ``BaseV0.step()`` (parity)."""

    scale_motors_beside_muscles: bool = False
    """Also scale the non-muscle actuators of a model that has muscles."""

    model: Any
    data: Any
    action_space: Any
    normalize_act: bool
    np_random: np.random.Generator
    _muscle_act_ind: np.ndarray

    def _preprocess_action(self, action: np.ndarray) -> np.ndarray:
        """Return the writable control vector the mapping starts from."""
        if self.clip_action_to_float64:
            low, high = self.action_space.low, self.action_space.high
            return np.clip(action, low, high).astype(np.float64)
        return action.copy()

    def _process_controls(self, action: np.ndarray) -> np.ndarray:
        """Map an action to controls: scaling, action transform, then the stages.

        Args:
            action: Action vector in the action space.

        Returns:
            The control vector of the actuators the action drives.
        """
        ctrl = self._preprocess_action(action)
        if self.normalize_act:
            ranges = self.model.actuator_ctrlrange
            if self.model.na == 0:
                ctrl = self._scale_motor_ctrl(ctrl, ranges)
            else:
                muscles = self._stage_muscle_index()
                if self.scale_motors_beside_muscles:
                    motors = ~muscles
                    ctrl[motors] = self._scale_motor_ctrl(ctrl[motors], ranges[motors])
                if self._action_transform_fn is None:
                    self._action_transform_fn = resolve_action_transform(
                        self.action_transform
                    )
                ctrl[muscles] = apply_action_transform(
                    self._action_transform_fn, ctrl[muscles], np
                )
        return self._run_ctrl_stages(ctrl)

    def _scale_motor_ctrl(self, ctrl: np.ndarray, ranges: np.ndarray) -> np.ndarray:
        """Map motor actions from ``motor_action_range`` onto their control ranges."""
        width = ranges[:, 1] - ranges[:, 0]
        if self.motor_action_range[0] == 0.0:
            return ranges[:, 0] + ctrl * width
        return np.mean(ranges, axis=-1) + ctrl * width / 2.0

    def _apply_action(self, action: np.ndarray) -> None:
        """Write the mapped action to ``data.ctrl``."""
        self.data.ctrl[:] = self._process_controls(action)
