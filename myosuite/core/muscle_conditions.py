# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""
Muscle condition helpers: cumulative fatigue, sarcopenia, reafferentation.

These are pure transform functions that modify MuJoCo MjSpec or MjModel
to represent physiological muscle conditions. They are used by ModelBuilder
as transform callbacks and by term functions via EnvAccessor.

The 3CC-r fatigue model lives in :mod:`myo_sim.physics.fatigue`; its names are
re-exported here so existing imports keep working.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from myo_sim.physics.fatigue import (  # noqa: F401
    _UNIFORM_PARAMS,
    FATIGUE_REST_THRESHOLD,
    MUSCLE_FATIGUE_PARAMS,
    CumulativeFatigue,
    TorchFatigueState,
    _muscle_group,
    _per_muscle_params,
    three_cc_r_step,
    torch_three_cc_r_step,
)
from myo_sim.physics.muscle_strength import (  # noqa: F401
    peak_force,
    scale_muscle_strength,
    scale_muscle_strength_spec,
)

if TYPE_CHECKING:
    import mujoco


# ---------------------------------------------------------------------------
# Sarcopenia helpers
# ---------------------------------------------------------------------------


def apply_sarcopenia_to_spec(
    spec: mujoco.MjSpec, force_scale: float = 0.5
) -> mujoco.MjSpec:
    """Scale muscle peak forces to simulate sarcopenia (age-related muscle loss).

    Spec-level equivalent of :func:`apply_sarcopenia_to_model`. The scaled peak
    forces are written explicitly, including those of muscles declared with
    ``force="-1"``.

    Args:
        spec: MuJoCo model spec to modify in-place.
        force_scale: Factor on the active and passive peak force; positive.

    Returns:
        The modified spec (same object, modified in-place).

    Raises:
        ValueError: If *force_scale* is not positive and finite.

    Example:
        >>> import mujoco
        >>> spec = mujoco.MjSpec.from_file("elbow.xml")
        >>> apply_sarcopenia_to_spec(spec, force_scale=0.5)
    """
    return scale_muscle_strength_spec(spec, force_scale)


def apply_sarcopenia_to_model(model: mujoco.MjModel, force_scale: float = 0.5) -> None:
    """Scale muscle peak forces on a compiled MjModel in-place.

    A smaller muscle loses active and passive force alike, so the factor applies
    to both. Muscles declared with ``force="-1"`` are first resolved to their
    peak force ``scale / acc0``.

    Args:
        model: Compiled MuJoCo model to modify.
        force_scale: Factor on the active and passive peak force; positive.

    Raises:
        ValueError: If *force_scale* is not positive and finite.
    """
    scale_muscle_strength(model, force_scale)
