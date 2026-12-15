# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Joint-pose target command (CPU ``PoseEnvV0`` target sampling)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from myosuite.envs.backends.mjlab.tasks.mdp.commands import (
    UniformVectorCommand,
    UniformVectorCommandCfg,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class JointPoseCommandCfg(UniformVectorCommandCfg):
    """Joint targets in positional or named hand coordinates."""

    hand_targets: bool = False

    def build(self, env: ManagerBasedRlEnv) -> JointPoseCommand:
        return JointPoseCommand(self, env)


class JointPoseCommand(UniformVectorCommand):
    """Joint-space target; logs the distance to it."""

    def __init__(self, cfg: JointPoseCommandCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        self.qpos_ids = None
        self.postures = None
        if cfg.hand_targets:
            from myosuite.envs.tasks.hand.targets import hand_postures

            poses, ids = hand_postures(env.sim.mj_model, cfg.low, cfg.high)
            self.qpos_ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
            self.postures = torch.as_tensor(
                poses, dtype=torch.float32, device=self.device
            )
        self.metrics["pose_error"] = torch.zeros(self.num_envs, device=self.device)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        if self.postures is None:
            super()._resample_command(env_ids)
            return
        indices = torch.randint(len(self.postures), (len(env_ids),), device=self.device)
        self._target[env_ids] = self.postures[indices][:, self.qpos_ids]

    def _update_metrics(self) -> None:
        from myosuite.core.terms.base_obs import pose_error_obs

        error = pose_error_obs(self._accessor, self._target, qpos_ids=self.qpos_ids)
        self.metrics["pose_error"][:] = torch.linalg.norm(error, dim=-1)


from myosuite.envs.backends.mjlab.bootstrap import (  # noqa: E402
    finish_deferred_mjlab_bootstrap as _finish_deferred_mjlab_bootstrap,
)

_finish_deferred_mjlab_bootstrap(__name__)
del _finish_deferred_mjlab_bootstrap
