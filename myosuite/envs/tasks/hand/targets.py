# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Kinematic hand targets for the composed hand with tendon nodes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import mujoco
import numpy as np

from myosuite.core.reach_workspace import site_positions
from myosuite.physics.joint_coupling import JointCouplings, project_joint_couplings


def manipulation_start(
    model: mujoco.MjModel, *, palm_up: bool = True
) -> tuple[str, np.ndarray]:
    """Return the hand name suffix and neutral pose with the object at its start."""
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pro_sup_r")
    suffix = "_r" if joint >= 0 else ""
    qpos = model.qpos0.copy()
    if palm_up:
        qpos[model.joint(f"pro_sup{suffix}").qposadr[0]] = -1.5
    return suffix, qpos


def ordered_hand_ranges(
    ranges: Mapping[str, tuple[float, float]],
) -> dict[str, tuple[float, float]]:
    """Bind one target range to each scored hand joint in pose vector order."""
    from myosuite.envs.tasks.suites.basic import jnt_namesHand

    names = set(jnt_namesHand)
    if ranges.keys() != names:
        raise ValueError(
            f"Invalid hand target_jnt_range. Missing joints {sorted(names - ranges.keys())}. "
            f"Unknown joints {sorted(ranges.keys() - names)}."
        )
    return {name: ranges[name] for name in jnt_namesHand}


def hand_postures(
    model: mujoco.MjModel, low: Sequence[float], high: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Return feasible full postures and the addresses of the 23 scored joints.

    Fixed poses follow the line from the requested posture towards neutral.
    Random poses use the registered joint ranges. Both preserve joint and tendon
    limits, joint equalities, tendon nodes and hand self-contact constraints.
    """
    from myo_sim.build.hand_data import place_tendon_nodes

    from myosuite.envs.tasks.suites.basic import jnt_namesHand

    by_name = {model.joint(i).name.split("/")[-1]: i for i in range(model.njnt)}
    joints = [by_name[name] for name in jnt_namesHand]
    ids = model.jnt_qposadr[joints]
    lower, upper = model.jnt_range[joints].T
    lo, hi = np.maximum(low, lower), np.minimum(high, upper)
    fixed = np.array_equal(low, high)
    if fixed:
        goal = np.clip(low, lower, upper)
        candidates = np.linspace(goal, model.qpos0[ids], 101)
    else:
        # The table is shared across backends. Episode seeds select its rows.
        candidates = np.random.default_rng(0).uniform(lo, hi, (1024, len(ids)))
    qpos = np.tile(model.qpos0, (len(candidates), 1))
    qpos[:, ids] = candidates
    project_joint_couplings(JointCouplings.from_model(model), qpos)
    data = mujoco.MjData(model)
    limited = np.flatnonzero(model.tendon_limited)
    tendon_lo, tendon_hi = model.tendon_range[limited].T
    valid = []
    for pose in qpos:
        data.qpos[:] = pose
        place_tendon_nodes(model, data)
        mujoco.mj_fwdPosition(model, data)
        lengths = data.ten_length[limited]
        if np.any(lengths < tendon_lo) or np.any(lengths > tendon_hi):
            continue
        # Negative margins permit overlap until the constraint becomes active.
        if np.any(data.contact.dist < np.minimum(data.contact.includemargin, 0.0)):
            continue
        valid.append(data.qpos.copy())
        if fixed:
            break
    if not valid:
        raise ValueError("No feasible hand posture within the requested joint ranges.")
    return np.stack(valid), ids


def random_hand_postures(model: mujoco.MjModel) -> np.ndarray:
    """Sample reset and reach postures independently of fixed pose goals."""
    from myosuite.envs.tasks.suites.basic import Rpos

    ranges = ordered_hand_ranges(Rpos)
    return hand_postures(model, *np.asarray(list(ranges.values())).T)[0]


def hand_workspace(
    model: mujoco.MjModel,
    sites: Sequence[int],
    low: np.ndarray,
    high: np.ndarray,
    far_th: float,
) -> np.ndarray:
    """Return simultaneous fingertip positions from feasible hand postures."""
    poses = random_hand_postures(model)
    positions = site_positions(model, poses, tuple(sites))
    start = site_positions(model, model.qpos0[None], tuple(sites))[0]
    near = np.linalg.norm(positions - start, axis=(1, 2)) < far_th * len(sites)
    positions = positions[near]
    if not len(positions):
        raise ValueError("No feasible hand reach target within the far threshold.")
    if np.array_equal(low, high):
        nearest = np.argmin(np.linalg.norm(positions - low, axis=(1, 2)))
        return positions[nearest : nearest + 1]
    inside = np.all((positions >= low) & (positions <= high), axis=(1, 2))
    if not inside.any():
        raise ValueError("No sampled hand posture reaches all target boxes.")
    return positions[inside]
