# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Multi-speed walking and running on the myo-sim 0.3 leg body (``myoLegWalkSpeed-v1``)."""

from __future__ import annotations

from typing import Any

import numpy as np

from myosuite.core.model_builder import ModelBuilder
from myosuite.envs.gymnasium_env import CpuEnvAccessor
from myosuite.envs.myo.tasks.basic.leg.walk import LegWalkEnvV0
from myosuite.physics.quat_math import quat2mat

# Forward speeds (m/s) of the command: slow walking to running.
DEFAULT_SPEED_RANGE = (0.5, 3.0)


class LegWalkSpeedEnvV1(LegWalkEnvV0):
    """Walk or run at a forward speed command drawn at every reset.

    The command is drawn uniformly from ``speed_range`` (m/s) with the env's
    ``np_random``. It is observed as ``speed_cmd`` and is the target speed of the
    velocity reward and of the ``on_target`` and ``solved`` flags. The body is
    ``myo_sim.load_spec("myolegs")`` of myo-sim 0.3 in its standing posture. Its
    root has the identity orientation and the body faces -y, so forward is the
    root's local -y axis.
    """

    DEFAULT_OBS_KEYS = [*LegWalkEnvV0.DEFAULT_OBS_KEYS, "speed_cmd"]

    def __init__(
        self,
        model_path: str = "myolegs",
        obsd_model_path: str | None = None,
        seed: int | None = None,
        *,
        speed_range: tuple[float, float] = DEFAULT_SPEED_RANGE,
        **kwargs: Any,
    ) -> None:
        """Build the task.

        Args:
            model_path: ``myo_sim`` model name of the leg body.
            obsd_model_path: Unused; kept for the :class:`LegWalkEnvV0` signature.
            seed: Seed of the first reset.
            speed_range: Lower and upper forward speed of the command (m/s).
            **kwargs: Forwarded to :class:`LegWalkEnvV0`.

        Raises:
            ValueError: If the range is empty or negative, or ``reset_type`` is not
                ``"none"`` (the other reset types use keyframes of the 0.2 model).
        """
        low, high = (float(v) for v in speed_range)
        if not 0.0 <= low <= high:
            raise ValueError(
                f"speed_range must satisfy 0 <= low <= high, got {speed_range}"
            )
        if kwargs.setdefault("reset_type", "none") != "none":
            raise ValueError("myoLegWalkSpeed-v1 resets from its standing posture only")
        self.speed_range = (low, high)
        # Spaces are built in the base constructor; the first reset draws the command.
        self.speed_cmd = low
        kwargs.setdefault("target_y_vel", low)
        super().__init__(
            model_path, obsd_model_path, seed, speed_range=self.speed_range, **kwargs
        )

    def _model_builder(self, model_path: str) -> ModelBuilder:
        import myo_sim  # noqa: PLC0415

        # The standing posture is the model's only keyframe.
        spec = myo_sim.load_spec(model_path, build_kwargs={"postures": True})
        return ModelBuilder.from_spec(spec)

    def _get_rot_condition(self) -> int:
        forward = quat2mat(self.data.qpos[3:7].copy()) @ np.array([0.0, -1.0, 0.0])
        return 1 if np.abs(forward[0]) > self.max_rot else 0

    def reset_task(self, np_random: np.random.Generator) -> dict[str, Any]:
        self.speed_cmd = float(np_random.uniform(*self.speed_range))
        # The base reward and success flags track (target_x_vel, target_y_vel) in
        # the frame of _get_com_velocity, whose +y is forward.
        self.target_x_vel = 0.0
        self.target_y_vel = self.speed_cmd
        return {"speed_cmd": self.speed_cmd}

    def _get_obs_dict(self, accessor: CpuEnvAccessor) -> dict[str, np.ndarray]:
        obs = super()._get_obs_dict(accessor)
        obs["speed_cmd"] = np.array([self.speed_cmd])
        return obs
