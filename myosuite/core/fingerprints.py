# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""File and model fingerprints for provenance records (clips, checkpoints, deployments).

Moved from :mod:`myosuite.biomechanics.retarget`, which still re-exports both functions.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's bytes."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def kinematic_fingerprint(
    m: mujoco.MjModel,
    landmark_bodies: Sequence[str],
    feet: Sequence[Sequence[str]],
) -> str:
    """Hash of everything that makes a refitted clip valid for a compiled body.

    A clip stores qpos fitted to the body's geometry, so the hash covers:

    * joints, in qpos order: name, type, ``jnt_qposadr``, body, anchor (``jnt_pos``),
      axis, limited flag and range; and ``qpos0``;
    * the body tree: name, parent and ``pos``/``quat`` offset of every body;
    * the coupling equalities: every active ``mjEQ_JOINT`` with its two joint names and
      polynomial coefficients;
    * the landmark bodies (the retargeting targets' carriers): world position and
      orientation in the default pose;
    * the foot collision geoms (the soles the ground height is fitted to): name, body,
      type, size, pos and quat.

    Dynamics that leave a clip's meaning alone (masses, inertia, muscles, tendons,
    actuators, contact solver parameters, colours) are left out, as are the source's
    inputs (recorded separately, e.g. ``smplh_map_version``). Floats are rounded to
    1e-6 (integers of micro-units), so MuJoCo versions and platforms agree.

    Args:
        m: The compiled body.
        landmark_bodies: Bodies carrying the landmark and orientation targets.
        feet: Body groups whose collision geoms are the soles.

    Returns:
        The first 16 hex digits of the SHA-256 of a sorted-key JSON serialisation.
    """

    def r(x: Any) -> list[int]:
        return (
            np.rint(np.asarray(x, np.float64) * 1e6).astype(np.int64).ravel().tolist()
        )

    def name(obj: mujoco.mjtObj, i: int) -> str | None:
        return mujoco.mj_id2name(m, obj, int(i)) if i >= 0 else None

    J, B = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_BODY
    joints = sorted(range(m.njnt), key=lambda j: int(m.jnt_qposadr[j]))
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    foot_ids = {m.body(b).id for side in feet for b in side}
    doc = {
        "joints": [
            [name(J, j), int(m.jnt_type[j]), int(m.jnt_qposadr[j]),
             name(B, m.jnt_bodyid[j]), r(m.jnt_pos[j]), r(m.jnt_axis[j]),
             int(m.jnt_limited[j]), r(m.jnt_range[j])]
            for j in joints
        ],
        "qpos0": r(m.qpos0),
        "bodies": [
            [name(B, b), int(m.body_parentid[b]), r(m.body_pos[b]), r(m.body_quat[b])]
            for b in range(m.nbody)
        ],
        "couplings": [
            [name(J, m.eq_obj1id[e]), name(J, m.eq_obj2id[e]), r(m.eq_data[e, :5])]
            for e in range(m.neq)
            if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and m.eq_active0[e]
        ],
        "landmarks": [
            [b, r(d.xpos[m.body(b).id]), r(d.xquat[m.body(b).id])]
            for b in sorted(set(landmark_bodies))
        ],
        "feet": [
            [m.geom(g).name, name(B, m.geom_bodyid[g]), int(m.geom_type[g]),
             r(m.geom_size[g]), r(m.geom_pos[g]), r(m.geom_quat[g])]
            for g in range(m.ngeom)
            if m.geom_bodyid[g] in foot_ids
            and (m.geom_contype[g] or m.geom_conaffinity[g])
        ],
    }  # fmt: skip
    blob = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]
