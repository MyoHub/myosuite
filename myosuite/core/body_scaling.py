# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Compatibility facade for myo_sim's copied-spec subject scaling and subject profiles."""

from __future__ import annotations

import importlib
import os
from collections.abc import Mapping
from types import ModuleType
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from myosuite.integrations.marker_retarget import retarget

Scales = Mapping[str, Any] | str | os.PathLike[str]


def _library(module: str = "scaling") -> ModuleType:
    try:
        return importlib.import_module(f"myo_sim.{module}")
    except ModuleNotFoundError as exc:
        if exc.name != f"myo_sim.{module}":
            raise
        raise ImportError(
            "Subject scaling requires myo_sim's scaling API (myo_sim PR #149). "
            "Install a myo_sim build containing that API; published 0.2.5 lacks it."
        ) from exc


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
    return _library().scale_spec(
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
    return _library().inherited_scales(spec, scales)


def _subject_body_ids(spec: mujoco.MjSpec, model: mujoco.MjModel) -> list[int]:
    """Identify body IDs belonging strictly to the musculoskeletal actor subtree."""
    scaling = _library("scaling")
    groups = scaling.default_scale_groups(spec)
    group_names = {n for grp in groups for n in grp}
    seed_ids = [b for b in range(1, model.nbody) if model.body(b).name in group_names]
    if seed_ids:
        roots = {
            int(model.body_rootid[b]) for b in seed_ids if model.body_rootid[b] > 0
        }
        if roots:
            return [
                b for b in range(1, model.nbody) if int(model.body_rootid[b]) in roots
            ]
    return [
        b
        for b in range(1, model.nbody)
        if model.body(b).name not in {"terrain", "ground", "floor"}
    ]


def apply_subject_profile_to_spec(
    spec: mujoco.MjSpec,
    subject_profile: Any,
    *,
    scale_geometry: bool = True,
) -> mujoco.MjSpec:
    """Scale subject geometry/mass and apply a ``myo_sim`` subject profile onto a copy of *spec*.

    Delegates anthropometric scaling to :func:`myo_sim.scaling.scale_spec` and tissue
    parameterization to :func:`myo_sim.physics.body_profiles.apply_subject_profile`,
    restricting body/joint/tendon edits to the anatomical subject subtree so attached
    scene props remain untouched. If ``myo_sim.physics.body_profiles`` exposes a direct
    ``apply_subject_profile_spec`` helper, delegates to it directly.

    Args:
        spec: Uncompiled model or scene specification (not modified).
        subject_profile: Preset name or ``SubjectProfile`` accepted by ``myo_sim``.
        scale_geometry: Scale segment dimensions and body mass to match the profile.

    Returns:
        New ``MjSpec`` carrying the scaled geometry, mass, and profile parameters.
    """
    try:
        bp = importlib.import_module("myo_sim.physics.body_profiles")
    except ModuleNotFoundError as exc:
        raise ImportError(
            "subject_profile requires myo_sim >= 0.3.0 (myo_sim.physics.body_profiles)."
        ) from exc

    from myosuite.physics.compliant_plant import prepare_spec_for_plant

    direct_fn = getattr(bp, "apply_subject_profile_spec", None)
    if callable(direct_fn):
        return prepare_spec_for_plant(
            direct_fn(spec, subject_profile, scale_geometry=scale_geometry)
        )

    prof = bp.resolve_subject_profile(subject_profile)
    stature_ratio = float(prof.height_m / bp.REFERENCE_HEIGHT_M)
    mass_ratio = float(prof.mass_kg / bp.REFERENCE_MASS_KG)
    ref_tmp = spec.copy().compile()
    subj_ids = _subject_body_ids(spec, ref_tmp)
    subj_set = set(subj_ids)

    needs_geom_scale = scale_geometry and (
        abs(stature_ratio - 1.0) > 1e-6
        or abs(mass_ratio - 1.0) > 1e-6
        or bool(prof.segment_scales)
    )
    if needs_geom_scale and subj_ids:
        body_scales: dict[str, Any] = {}
        for b in subj_ids:
            bname = ref_tmp.body(b).name
            if not bname:
                continue
            if bname in prof.segment_scales:
                body_scales[bname] = prof.segment_scales[bname]
            elif abs(stature_ratio - 1.0) > 1e-6:
                body_scales[bname] = stature_ratio
        ref_subject_mass = float(ref_tmp.body_mass[subj_ids].sum())
        target_mass = ref_subject_mass * mass_ratio if ref_subject_mass > 0.0 else None
        out = scale_spec(spec, body_scales, total_mass=target_mass)
    else:
        out = spec.copy()

    tmp = prepare_spec_for_plant(out.copy()).compile()
    bp.apply_subject_profile(tmp, prof, geometry_scaled=scale_geometry)

    for i, act in enumerate(out.actuators):
        act.dynprm = tmp.actuator_dynprm[i].copy()
        act.gainprm = tmp.actuator_gainprm[i].copy()
        act.biasprm = tmp.actuator_biasprm[i].copy()
        if tmp.nuser_actuator > 0 and len(act.userdata) > 0:
            act.userdata = tmp.actuator_user[i, : len(act.userdata)].copy()

    has_jnt_poly = hasattr(tmp, "jnt_stiffnesspoly")
    for j_idx in range(tmp.njnt):
        if int(tmp.jnt_bodyid[j_idx]) not in subj_set or int(
            tmp.jnt_type[j_idx]
        ) == int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        sj = out.joints[j_idx]
        if has_jnt_poly and np.ndim(sj.stiffness) > 0:
            sj.stiffness = [
                float(tmp.jnt_stiffness[j_idx]),
                float(tmp.jnt_stiffnesspoly[j_idx, 0]),
                float(tmp.jnt_stiffnesspoly[j_idx, 1]),
            ]
        else:
            sj.stiffness = float(tmp.jnt_stiffness[j_idx])  # type: ignore[assignment]

    has_ten_poly = hasattr(tmp, "tendon_stiffnesspoly")
    for t_idx, st in enumerate(out.tendons):
        adr = int(tmp.tendon_adr[t_idx])
        wtype = int(tmp.wrap_type[adr])
        objid = int(tmp.wrap_objid[adr])
        in_subj = (
            wtype == int(mujoco.mjtWrap.mjWRAP_JOINT)
            and int(tmp.jnt_bodyid[objid]) in subj_set
        ) or (
            wtype == int(mujoco.mjtWrap.mjWRAP_SITE)
            and int(tmp.site_bodyid[objid]) in subj_set
        )
        if not in_subj:
            continue
        if has_ten_poly and np.ndim(st.stiffness) > 0:
            st.stiffness = [
                float(tmp.tendon_stiffness[t_idx]),
                float(tmp.tendon_stiffnesspoly[t_idx, 0]),
                float(tmp.tendon_stiffnesspoly[t_idx, 1]),
            ]
        else:
            st.stiffness = float(tmp.tendon_stiffness[t_idx])  # type: ignore[assignment]

    return prepare_spec_for_plant(out)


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


def _model_digest(model: mujoco.MjModel) -> str:
    return _library().model_digest(model)


def _factors(scale: float | ArrayLike) -> np.ndarray:
    return _library()._factors(scale)


def __getattr__(name: str) -> Any:
    if name == "_scale_spec":
        return scale_spec
    if name == "retarget":
        return importlib.import_module("myosuite.integrations.marker_retarget").retarget
    raise AttributeError(name)


__all__ = [
    "apply_subject_profile_to_spec",
    "inherited_scales",
    "retarget",
    "scale_model",
    "scale_spec",
]
