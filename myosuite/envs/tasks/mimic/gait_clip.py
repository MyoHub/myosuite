# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""KIT gait references for the full body directional task."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from myosuite.envs.assets._resolve import resolve_arm_xml
from myosuite.motion.io import MotionClip, expand_motion_clip_to_model, load_motion_clip
from myosuite.physics.joint_coupling import JointCouplings, project_joint_couplings

_SCAPULA = (
    "unrotscap_r3",
    "unrotscap_r2",
    "acromioclavicular_r2",
    "acromioclavicular_r3",
    "acromioclavicular_r1",
)
_HUMERUS = ("unrothum_r1", "unrothum_r3", "unrothum_r2")
_SHOULDER = ("elv_angle", "shoulder_elv", "shoulder1_r2", "shoulder_rot")


def _scalar_columns(
    values: np.ndarray, names: list[str] | None, root_width: int
) -> dict[str, np.ndarray]:
    if (
        not names
        or names[0] != "root"
        or len(names) != len(set(names))
        or values.shape[1] != len(names) - 1 + root_width
    ):
        raise ValueError("Expected a named KIT free root followed by scalar joints")
    return dict(zip(names[1:], values[:, root_width:].T, strict=True))


def _convert_gait(clip: MotionClip, model: mujoco.MjModel) -> MotionClip:
    from myo_sim.physics.gh_kinematics import (
        holzbaur_qvel_to_gh_angvel,
        holzbaur_to_gh_quat,
        mirror_gh_angvel,
    )

    pos = _scalar_columns(clip.qpos, clip.qpos_joint_names, 7)
    vel = _scalar_columns(clip.qvel, clip.qvel_joint_names, 6)
    if pos.keys() != vel.keys():
        raise ValueError("KIT joint names differ between qpos and qvel")
    for name in ("Abs_t1", "Abs_t2"):
        if name in pos and (np.any(pos.pop(name)) or np.any(vel.pop(name))):
            raise ValueError(f"Cannot transfer nonzero locked translation {name}")

    tree = ET.parse(resolve_arm_xml("assets/myoarm_body.xml"))
    axes = {
        j.attrib["name"]: np.fromstring(j.attrib["axis"], sep=" ")
        for j in tree.iter("joint")
        if j.get("name") in _SCAPULA + _HUMERUS
    }
    for side in ("r", "l"):
        suffix = "_" + side
        required = {name + suffix for name in _SCAPULA + _HUMERUS + _SHOULDER}
        if missing := required.difference(pos):
            raise ValueError(f"Missing KIT shoulder joints: {sorted(missing)}")
        for name, chain in (("acromioclavicular", _SCAPULA), ("gh_joint", _HUMERUS)):
            target = name + suffix
            joint = model.joint(target)
            if joint.type[0] != mujoco.mjtJoint.mjJNT_BALL:
                raise ValueError(f"Expected a ball joint for {target}")
            # Undo the target body's fixed rotation before composing the source hinges.
            rest = model.body_quat[joint.bodyid[0]]
            rot = Rotation.from_quat(np.roll(rest, -1)).inv()
            omega = np.zeros((clip.num_frames, 3))
            for hinge in chain:
                axis = axes[hinge] / np.linalg.norm(axes[hinge])
                if side == "l":
                    axis = mirror_gh_angvel(axis)
                step = Rotation.from_rotvec(pos.pop(hinge + suffix)[:, None] * axis)
                rot = rot * step
                omega = (
                    step.inv().apply(omega) + vel.pop(hinge + suffix)[:, None] * axis
                )
            if name == "gh_joint":
                # The last two hinges share an axis. Preserve the recorded coupling residual.
                phi, theta, counter, twist = (pos.pop(k + suffix) for k in _SHOULDER)
                dphi, dtheta, dcounter, dtwist = (
                    vel.pop(k + suffix) for k in _SHOULDER
                )
                angles = (phi, theta, counter + twist + phi)
                rates = (dphi, dtheta, dcounter + dtwist + dphi)
                quat = holzbaur_to_gh_quat(*angles, side=side)
                step = Rotation.from_quat(np.roll(quat, -1, axis=1))
                rot = rot * step
                omega = step.inv().apply(omega) + holzbaur_qvel_to_gh_angvel(
                    *angles, *rates, side=side
                )
            pos[target] = np.roll(rot.as_quat(canonical=True), 1, axis=1)
            vel[target] = omega

    names = ["root", *pos]
    mapped = expand_motion_clip_to_model(
        MotionClip(
            qpos=np.column_stack([clip.qpos[:, :7], *pos.values()]),
            qvel=np.column_stack([clip.qvel[:, :6], *(vel[k] for k in pos)]),
            qpos_joint_names=names,
            qvel_joint_names=names,
            site_xpos=None,
            site_names=None,
            frequency_hz=clip.frequency_hz,
            source_path=clip.source_path,
            weights=clip.weights,
            metadata=clip.metadata,
        ),
        model,
    )
    project_joint_couplings(JointCouplings.from_model(model), mapped.qpos, mapped.qvel)
    return mapped


def load_gait_clip(path: Path, model: mujoco.MjModel) -> MotionClip:
    """Load a KIT gait in model order for directional resets and tracking.

    Args:
        path: Motion archive containing joint positions and velocities.
        model: Compiled full body model.

    Returns:
        Model states at the source sample times. Ball joints use wxyz quaternions
        and local angular velocities. New independent joints start at rest.
    """
    clip = load_motion_clip(path, expected_nq=model.nq, expected_nv=model.nv)
    if clip.qvel is None:
        raise ValueError(f"Gait clip requires qvel: {path}")
    if (
        "shoulder_elv_r" in (clip.qpos_joint_names or ())
        and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gh_joint_r") >= 0
    ):
        return _convert_gait(clip, model)
    return expand_motion_clip_to_model(clip, model)
