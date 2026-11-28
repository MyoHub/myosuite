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

import numpy as np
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

if TYPE_CHECKING:
    import mujoco


# ---------------------------------------------------------------------------
# Sarcopenia helpers
# ---------------------------------------------------------------------------


def _muscle_mask(model: mujoco.MjModel) -> np.ndarray:
    """Boolean mask of muscle actuators; defaults to all rows on mock models."""
    import mujoco as _mujoco  # noqa: PLC0415

    gaintype = getattr(model, "actuator_gaintype", None)
    if isinstance(gaintype, np.ndarray):
        return gaintype == _mujoco.mjtGain.mjGAIN_MUSCLE
    return np.ones(len(model.actuator_gainprm), dtype=bool)


def _peak_force(model: mujoco.MjModel) -> np.ndarray:
    """Per-actuator peak force ``gainprm[:, 2]`` as MuJoCo applies it.

    A negative muscle peak force (``force="-1"``) means automatic: MuJoCo
    uses ``gainprm[3] / acc0`` at runtime, so scaling the stored value would
    leave the force unchanged.
    """
    import mujoco as _mujoco  # noqa: PLC0415

    force = np.array(model.actuator_gainprm[:, 2], dtype=np.float64)
    auto = (force < 0) & _muscle_mask(model)
    if np.any(auto):
        force[auto] = model.actuator_gainprm[auto, 3] / np.maximum(
            model.actuator_acc0[auto], _mujoco.mjMINVAL
        )
    return force


def _passive_peak_force(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    """Rows with a muscle bias and their passive peak force ``biasprm[:, 2]``.

    MuJoCo's passive muscle force is this peak force times the passive force-length
    curve. Only a muscle bias holds a peak force; an automatic one (``force="-1"``)
    is resolved to ``biasprm[3] / acc0``, as for the gain.
    """
    import mujoco as _mujoco  # noqa: PLC0415

    biastype = getattr(model, "actuator_biastype", None)
    if not isinstance(biastype, np.ndarray):
        n = len(model.actuator_gainprm)
        return np.zeros(n, dtype=bool), np.zeros(n, dtype=np.float64)
    passive = biastype == _mujoco.mjtBias.mjBIAS_MUSCLE
    force = np.array(model.actuator_biasprm[:, 2], dtype=np.float64)
    auto = passive & (force < 0)
    if np.any(auto):
        force[auto] = model.actuator_biasprm[auto, 3] / np.maximum(
            model.actuator_acc0[auto], _mujoco.mjMINVAL
        )
    return passive, force


def apply_sarcopenia_to_spec(
    spec: mujoco.MjSpec, force_scale: float = 0.5
) -> mujoco.MjSpec:
    """Scale muscle peak forces to simulate sarcopenia (age-related muscle loss).

    Spec-level equivalent of :func:`apply_sarcopenia_to_model`: scales the
    *compiled* peak force ``gainprm[2]`` of every muscle actuator, and the
    passive peak force ``biasprm[2]`` of every muscle bias. Muscles declared
    with ``force="-1"`` keep ``-1`` after compilation and get their peak force
    ``scale / acc0`` from the compiled model, so the spec is compiled once to
    resolve the peak forces, which are then written back explicitly (scaled).

    Args:
        spec: MuJoCo model spec to modify in-place.
        force_scale: Fraction of original peak force to retain (0–1).

    Returns:
        The modified spec (same object, modified in-place).

    Example:
        >>> import mujoco
        >>> spec = mujoco.MjSpec.from_file("elbow.xml")
        >>> apply_sarcopenia_to_spec(spec, force_scale=0.5)
    """
    compiled = spec.compile()
    peak_force = _peak_force(compiled)
    is_muscle = _muscle_mask(compiled)
    passive, passive_force = _passive_peak_force(compiled)
    for idx, (actuator, force, muscle, has_passive, p_force) in enumerate(
        zip(spec.actuators, peak_force, is_muscle, passive, passive_force, strict=True)
    ):
        if muscle:
            actuator.gainprm[2] = float(force) * force_scale
        if has_passive:
            actuator.biasprm[2] = float(p_force) * force_scale
        if (
            compiled.nuser_actuator >= 2
            and len(actuator.userdata) >= 2
            and float(compiled.actuator_user[idx, 0]) in (1.0, 2.0)
        ):
            ud = np.array(actuator.userdata, dtype=np.float64, copy=True)
            ud[1] *= force_scale
            actuator.userdata = ud
    return spec


def apply_sarcopenia_to_model(model: mujoco.MjModel, force_scale: float = 0.5) -> None:
    """Scale muscle peak forces on a compiled MjModel in-place.

    Multiplies ``actuator_gainprm[:, 2]`` (the maximum isometric force Fmax)
    by *force_scale* for every muscle actuator, and the passive peak force
    ``actuator_biasprm[:, 2]`` of every muscle bias, which 2.x left at full
    strength: a smaller muscle loses active and passive force alike. Muscles
    declared with ``force="-1"`` are first resolved to their peak force
    ``scale / acc0``.

    Args:
        model: Compiled MuJoCo model to modify.
        force_scale: Fraction of original peak force to retain (0–1).
    """
    mask = _muscle_mask(model)
    passive, passive_force = _passive_peak_force(model)
    model.actuator_gainprm[mask, 2] = _peak_force(model)[mask] * force_scale
    if np.any(passive):
        model.actuator_biasprm[passive, 2] = passive_force[passive] * force_scale
    if model.nuser_actuator >= 2:
        dgf = np.isin(model.actuator_user[:, 0], (1.0, 2.0))
        if np.any(dgf):
            model.actuator_user[dgf, 1] *= force_scale
