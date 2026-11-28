# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""Functional muscle groups and bilateral synergy maps backed by :mod:`myo_sim.physics.muscle_groups`."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import myo_sim.physics.muscle_groups as _mg
from myo_sim.physics.muscle_groups import (  # noqa: F401
    FUNCTIONAL_MUSCLE_GROUPS,
    MUSCLE_FMG,
)


def split_muscle_name(name: str) -> tuple[str, str]:
    """Split actuator *name* into ``(base, side)`` using ``myo_sim`` when available."""
    lib_split = getattr(_mg, "split_muscle_name", None)
    if callable(lib_split):
        return lib_split(name)
    for suffix, side in (("_right", "r"), ("_left", "l"), ("_r", "r"), ("_l", "l")):
        if name.endswith(suffix):
            return name[: -len(suffix)], side
    return name, ""


@dataclass(frozen=True)
class AnatomicalSynergyMap:
    """Bilateral functional muscle-group projection ``(n_groups, nu)`` for a compiled ``MjModel``.

    Attributes:
        group_names: Ordered synergy group names, shape ``(n_groups,)``.
        expand_matrix: Binary group-membership projection ``(n_groups, nu)`` mapping
            group drives to per-actuator logits.
        tonic_excitation: Baseline low-tonus excitation ``u0`` in ``(0, 1)``, shape ``(nu,)``.
    """

    group_names: tuple[str, ...]
    expand_matrix: np.ndarray
    tonic_excitation: np.ndarray


def _classify_muscle(name: str) -> str:
    base, side = split_muscle_name(name)
    fmg = MUSCLE_FMG.get(f"{base}_{side}" if side else base) or MUSCLE_FMG.get(base)
    if fmg is None:
        return f"act_{name}"
    if fmg == "Trunk":
        try:
            from myo_sim.physics.muscle_strength import (  # type: ignore[import-not-found]
                WHOLE_BODY_MUSCLE_GROUPS,
            )

            if base in WHOLE_BODY_MUSCLE_GROUPS.get("trunk_extensors", ()):
                fmg = "Trunk-Extensor"
            elif base in WHOLE_BODY_MUSCLE_GROUPS.get("trunk_flexors_obliques", ()):
                fmg = "Trunk-Flexor"
        except ImportError:
            pass
    return f"{fmg}_{side}" if side else fmg


def build_anatomical_synergy_map(
    model: mujoco.MjModel,
    *,
    default_tonus: float = 0.16,
    distal_tonus: float = 0.06,
) -> AnatomicalSynergyMap:
    """Build a bilateral synergy map from *model*'s actuators via ``myo_sim.physics.muscle_groups``.

    Args:
        model: Compiled MuJoCo model.
        default_tonus: Resting muscle excitation ``u0`` for proximal/limb groups.
        distal_tonus: Lower resting excitation ``u0`` for hand, toe, and neck groups.

    Returns:
        An :class:`AnatomicalSynergyMap` covering all ``model.nu`` actuators.
    """
    nu = int(model.nu)
    grp_list: list[str] = []
    grp_to_idx: dict[str, int] = {}
    act_grp: list[int] = []
    tonus = np.full(nu, float(default_tonus), dtype=np.float32)

    for i in range(nu):
        nm = (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f"a{i}"
        ).split("/")[-1]
        is_muscle = int(model.actuator_dyntype[i]) == int(mujoco.mjtDyn.mjDYN_MUSCLE)
        if not is_muscle and model.nuser_actuator >= 2:
            is_muscle = float(model.actuator_user[i, 0]) in (1.0, 2.0)
        gn = _classify_muscle(nm) if is_muscle else f"act_{nm}"
        if gn not in grp_to_idx:
            grp_to_idx[gn] = len(grp_list)
            grp_list.append(gn)
        act_grp.append(grp_to_idx[gn])
        if gn.startswith(("Hand-", "Finger", "Toe-", "Neck-", "Oculomotor")):
            tonus[i] = float(distal_tonus)

    mat = np.zeros((len(grp_list), nu), dtype=np.float32)
    for i, gi in enumerate(act_grp):
        mat[gi, i] = 1.0
    return AnatomicalSynergyMap(
        group_names=tuple(grp_list),
        expand_matrix=mat,
        tonic_excitation=tonus,
    )


__all__ = [
    "AnatomicalSynergyMap",
    "FUNCTIONAL_MUSCLE_GROUPS",
    "MUSCLE_FMG",
    "build_anatomical_synergy_map",
    "split_muscle_name",
]
