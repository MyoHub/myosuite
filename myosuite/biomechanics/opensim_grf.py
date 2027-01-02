# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""OpenSim 4 state-path normalization and force-plate ``ExternalLoads`` conversion."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Mapping
from pathlib import Path

import mujoco
import numpy as np

from myosuite.biomechanics.opensim_motion import (
    GAIT2392_SIGNS,
    OpenSimMotion,
    _level_ground,
)


def normalize_opensim_motion(
    motion: OpenSimMotion,
) -> tuple[OpenSimMotion, Mapping[str, float]]:
    """Strip OpenSim 4 state paths and infer knee-flexion sign conventions.

    Args:
        motion: Parsed OpenSim storage columns.

    Returns:
        ``(cleaned_motion, signs)`` with coordinate names stripped of
        ``/jointset/.../value`` paths, ``/speed`` columns removed, other columns kept as they are, and
        knee-flexion sign map empty for Rajagopal ``walker_knee`` paths or
        :data:`GAIT2392_SIGNS` otherwise. Plain labels do not show which knee was used:
        for a Rajagopal file with plain labels, or a motion that was normalized before,
        use ``signs={}`` instead of the returned map. The arms of a Rajagopal file also
        need :data:`~myosuite.biomechanics.opensim_motion.RAJAGOPAL2016_OFFSETS`.
    """
    keep_cols: list[int] = []
    clean_labels: list[str] = []
    seen: set[str] = set()
    has_walker_knee = False

    for idx, raw_label in enumerate(motion.labels):
        label = raw_label.strip()
        if label.endswith("/speed"):
            continue
        if "/walker_knee_" in label:
            has_walker_knee = True
        if label.startswith("/jointset/") and label.endswith("/value"):
            label = label.split("/")[-2]
        if label not in seen:
            seen.add(label)
            keep_cols.append(idx)
            clean_labels.append(label)

    signs: Mapping[str, float] = {} if has_walker_knee else GAIT2392_SIGNS
    return (
        OpenSimMotion(
            time=motion.time.copy(),
            labels=tuple(clean_labels),
            values=motion.values[:, keep_cols].copy(),
            in_degrees=motion.in_degrees,
        ),
        signs,
    )


def _xyz_columns(motion: OpenSimMotion, force: ET.Element, tag: str) -> np.ndarray:
    prefix = (force.findtext(tag) or "").strip()
    cols = [f"{prefix}{axis}" for axis in "xyz"]
    missing = [c for c in cols if c not in motion.labels]
    if missing:
        raise ValueError(
            f"ExternalForce {force.attrib.get('name', '')!r} declares {tag} {prefix!r}, "
            f"but the motion lacks some of its x, y, z columns: {missing}"
        )
    return np.stack([motion.column(c) for c in cols], axis=1)


def _declares(force: ET.Element, tag: str) -> bool:
    return bool((force.findtext(tag) or "").strip())


def _is_disabled(force: ET.Element) -> bool:
    applies = (force.findtext("appliesForce") or "true").strip().lower()
    disabled = (force.findtext("isDisabled") or "false").strip().lower()  # OpenSim 3
    return applies == "false" or disabled == "true"


def opensim_grf_to_qfrc(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    time: np.ndarray,
    grf_motion: OpenSimMotion,
    external_loads_xml: str | Path,
    *,
    root_body: str = "pelvis",
    ground_quat: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Map OpenSim force-plate ``ExternalLoads`` onto ``(T, nv)`` generalized forces.

    Args:
        model: Compiled MuJoCo model.
        qpos: ``(T, nq)`` generalized positions aligned with *time*: ``qpos`` of
            :func:`~myosuite.biomechanics.opensim_motion.opensim_motion_to_qpos` for the
            same *root_body* and *ground_quat*, or of a clip that
            :func:`~myosuite.core.retargeting.retarget` fitted in the lab frame that
            *ground_quat* describes. The points of application do not follow a later
            shift of the root. Add the shift, in the axes of OpenSim's ground, to the
            point columns of *grf_motion* as well.
        time: ``(T,)`` sample timestamps [s].
        grf_motion: Parsed OpenSim GRF ``.mot`` / ``.sto`` columns: force of the ground on
            the body [N], centre of pressure [m] and free moment [N·m].
        external_loads_xml: Path to an OpenSim ``ExternalLoads`` XML file or inline XML string.
        root_body: Root body used to orient OpenSim's Y-up ground when *ground_quat* is ``None``.
        ground_quat: Optional ``(w, x, y, z)`` quaternion placing OpenSim ground in world frame.

    Returns:
        ``(T, nv)`` generalized forces matching the external wrenches.

    Raises:
        ValueError: If *qpos* has the wrong shape, *time* leaves the recorded range,
            an ``ExternalForce`` uses a non-ground frame or a body the model does not
            have, no force is left to apply, a declared force or torque lacks a column
            or has nonfinite samples, or a loaded sample
            (force norm above 1e-6 N) has a nonfinite application point or lacks a
            column of its declared ``point_identifier``. A missing point is
            ignored at zero force.

    As in OpenSim, a force without a ``point_identifier`` acts at the origin of its
    body, and disabled forces are skipped.
    """
    qpos = np.asarray(qpos, dtype=np.float64)
    time = np.asarray(time, dtype=np.float64)
    if qpos.shape != (len(time), model.nq):
        raise ValueError(
            f"qpos must have shape ({len(time)}, {model.nq}), got {qpos.shape}"
        )

    xml_str = str(external_loads_xml)
    root = (
        ET.fromstring(xml_str)
        if xml_str.lstrip().startswith("<")
        else ET.parse(Path(external_loads_xml)).getroot()
    )

    if ground_quat is None:
        g_quat = _level_ground(model, model.body(root_body).id)
    else:
        g_quat = np.asarray(ground_quat, dtype=np.float64)
        g_quat = g_quat / np.linalg.norm(g_quat)
    rot_mat = np.zeros(9)
    mujoco.mju_quat2Mat(rot_mat, g_quat)
    r_ground = rot_mat.reshape(3, 3)

    body_names = {model.body(b).name: b for b in range(model.nbody)}
    loads: list[tuple[int, np.ndarray, np.ndarray, bool]] = []
    t_src = grf_motion.time
    if len(time) and (time.min() < t_src[0] - 1e-6 or time.max() > t_src[-1] + 1e-6):
        raise ValueError(
            f"time runs from {time.min()} to {time.max()} s, but the forces were "
            f"recorded from {t_src[0]} to {t_src[-1]} s"
        )

    for ef in root.findall(".//ExternalForce"):
        body_name = (ef.findtext("applied_to_body") or "").strip()
        if _is_disabled(ef):
            continue
        if not body_name or body_name not in body_names:
            raise ValueError(
                f"ExternalForce {ef.attrib.get('name', '')!r} is applied to body "
                f"{body_name!r}, which the model does not have"
            )
        f_expr = (ef.findtext("force_expressed_in_body") or "ground").strip()
        p_expr = (ef.findtext("point_expressed_in_body") or "ground").strip()
        if f_expr != "ground" or p_expr != "ground":
            raise ValueError(
                f"ExternalForce {ef.attrib.get('name', body_name)!r} uses non-ground frame "
                f"({f_expr!r}, {p_expr!r}); only ground-expressed forces are supported"
            )
        has_force = _declares(ef, "force_identifier")
        has_torque = _declares(ef, "torque_identifier")
        if not has_force and not has_torque:
            continue
        zeros = np.zeros((len(t_src), 3))
        f_raw = _xyz_columns(grf_motion, ef, "force_identifier") if has_force else zeros
        tau_raw = (
            _xyz_columns(grf_motion, ef, "torque_identifier") if has_torque else zeros
        )
        if not (np.isfinite(f_raw).all() and np.isfinite(tau_raw).all()):
            raise ValueError(
                f"ExternalForce {ef.attrib.get('name', body_name)!r} has nonfinite "
                "force or torque samples"
            )
        active = np.linalg.norm(f_raw, axis=1, keepdims=True) > 1e-6
        has_point = _declares(ef, "point_identifier") and np.any(active)
        p_raw = _xyz_columns(grf_motion, ef, "point_identifier") if has_point else None
        if p_raw is not None:
            if np.any(active[:, 0] & ~np.isfinite(p_raw).all(axis=1)):
                raise ValueError(
                    f"ExternalForce {ef.attrib.get('name', body_name)!r} has a "
                    "nonfinite application point while the force is nonzero"
                )
            p_safe = np.where(active, p_raw, 0.0)
            tau0_raw = tau_raw + np.cross(p_safe, f_raw)
        else:
            tau0_raw = tau_raw

        f_world_src = f_raw @ r_ground.T
        tau0_world_src = tau0_raw @ r_ground.T
        f_interp = np.column_stack(
            [np.interp(time, t_src, f_world_src[:, k]) for k in range(3)]
        )
        tau0_interp = np.column_stack(
            [np.interp(time, t_src, tau0_world_src[:, k]) for k in range(3)]
        )
        loads.append((body_names[body_name], f_interp, tau0_interp, p_raw is None))

    if not loads:
        raise ValueError("the file has no enabled ExternalForce with a force or torque")

    data = mujoco.MjData(model)
    origin = np.zeros(3)
    out = np.zeros((len(time), model.nv), dtype=np.float64)
    for t in range(len(time)):
        data.qpos[:] = qpos[t]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        qfrc = out[t]
        for body_id, f_arr, tau0_arr, at_body_origin in loads:
            if np.any(f_arr[t]) or np.any(tau0_arr[t]):
                point = data.xpos[body_id] if at_body_origin else origin
                mujoco.mj_applyFT(
                    model, data, f_arr[t], tau0_arr[t], point, body_id, qfrc
                )
    return out


__all__ = [
    "normalize_opensim_motion",
    "opensim_grf_to_qfrc",
]
