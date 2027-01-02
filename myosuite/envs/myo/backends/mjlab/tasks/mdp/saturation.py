# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""``muscle_saturation`` metric of the mjlab tasks (MyoHub/myosuite#566).

Muscle action terms report ``(actions, lo, hi)`` through ``muscle_action_bounds()``.
A command is saturated when ``actions <= lo`` or ``actions >= hi``
(:func:`~myosuite.biomechanics.effort.muscle_saturation_bounds`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.metrics_manager import MetricsTermCfg

from myosuite.biomechanics.effort import muscle_saturated

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg

SATURATION_TERM = "muscle_saturation"


def saturated_muscle_share(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Share of the muscle commands that are saturated.

    During training the actions include the exploration noise. Tasks that use the
    action as the excitation count every negative action as saturated, so their
    values are not comparable with those of the sigmoid tasks. The SAR tasks count
    the excitations that the synergies give. Muscle conditions (``myoSarc``, ``myoFati``,
    ``myoReaf``) change the command after the action map and are not counted.

    Args:
        env: The environment.

    Returns:
        Saturated fraction over the muscles, shape ``(num_envs,)``; 0 without muscles.
    """
    masks = [torch.zeros((env.num_envs, 0), dtype=torch.bool, device=env.device)]
    for name in env.action_manager.active_terms:
        term = env.action_manager.get_term(name)
        if hasattr(term, "muscle_action_bounds"):
            masks.append(muscle_saturated(*term.muscle_action_bounds()))
    mask = torch.cat(masks, dim=-1)
    return mask.sum(dim=-1) / max(mask.shape[-1], 1)


def add_muscle_saturation_metric(env_cfg: ManagerBasedRlEnvCfg) -> None:
    """Add the metric to *env_cfg* in place."""
    env_cfg.metrics[SATURATION_TERM] = MetricsTermCfg(func=saturated_muscle_share)
