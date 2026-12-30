# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Subject scaling with the rules of ``myo_sim.scaling``.

``scale_body_mass`` and ``shift_body_com`` of :mod:`myo_sim.physics.body_mass`, which
edit the masses of a compiled subject, are re-exported here.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

import mujoco
import numpy as np
from myo_sim import scaling
from myo_sim.physics.body_mass import scale_body_mass, shift_body_com  # noqa: F401

Scales = Mapping[str, Any] | str | os.PathLike[str]


def scale_spec(
    spec: mujoco.MjSpec,
    scales: Scales | None = None,
    *,
    total_mass: float | None = None,
) -> mujoco.MjSpec:
    """Return a scaled copy, preserving the source spec and element order.

    Args:
        spec: Nominal source model.
        scales: Body factors, point correspondences, or an OpenSim scale file.
        total_mass: Optional target mass of the selected subject trees, in kg.

    Returns:
        The independent specification returned by ``myo_sim.scale_spec``.
    """
    return scaling.scale_spec(
        spec, {} if scales is None else scales, total_mass=total_mass
    )


def scale_model(
    spec: mujoco.MjSpec,
    scales: Scales | None = None,
    *,
    total_mass: float | None = None,
) -> mujoco.MjModel:
    """Compile a scaled copy using myo_sim's scaling rules.

    Args:
        spec: Nominal source model, which remains unchanged.
        scales: Body factors, point correspondences, or an OpenSim scale file.
        total_mass: Optional target subject mass in kg.

    Returns:
        The compiled scaled model.
    """
    return scale_spec(spec, scales, total_mass=total_mass).compile()


def inherited_scales(spec: mujoco.MjSpec, scales: Mapping[str, Any]) -> dict[str, Any]:
    """Propagate listed ancestor factors down the subject body trees via ``myo_sim``."""
    return scaling.inherited_scales(spec, scales)


def _plain_scales(scales: Scales) -> dict[str, Any] | str:
    if isinstance(scales, (str, os.PathLike)):
        return os.fspath(scales)
    return {
        body: [np.asarray(v, dtype=float).tolist() for v in value]
        if isinstance(value, (tuple, list))
        and len(value) == 2
        and np.ndim(value[0]) == 2
        else np.asarray(value, dtype=float).tolist()
        for body, value in scales.items()
    }


__all__ = ["inherited_scales", "scale_model", "scale_spec"]
