# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Directional gait conversion against the bundled hinge arm."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from myosuite.core.model_builder import ModelBuilder
from myosuite.core.model_names import default_fullbody_model
from myosuite.envs.assets._resolve import resolve_arm_xml
from myosuite.envs.tasks.mimic.gait_clip import load_gait_clip
from myosuite.integrations.musclemimic.fullbody_model import (
    build_native_mimic_fullbody_spec,
    default_mimic_fullbody_config,
)

pytestmark = pytest.mark.tier2


def _relative_motion(
    data: mujoco.MjData, parent: str, child: str
) -> tuple[np.ndarray, np.ndarray]:
    a, b = data.body(parent), data.body(child)
    rotation = b.xmat.reshape(3, 3)
    omega = rotation.T @ (b.cvel[:3] - a.cvel[:3])
    return a.xmat.reshape(3, 3).T @ rotation, omega


@pytest.mark.skipif(
    default_fullbody_model() != "myofullbody", reason="Requires both arms"
)
def test_gait_preserves_shoulder_kinematics(tmp_path: Path) -> None:
    """Compare both arms with independent MuJoCo forward kinematics."""
    arm, _ = ModelBuilder.from_xml_file(resolve_arm_xml("myoarm.xml")).build()
    model = build_native_mimic_fullbody_spec(default_mimic_fullbody_config()).compile()
    source, target = mujoco.MjData(arm), mujoco.MjData(model)
    count = arm.joint("elbow_flexion").id + 1
    names = [arm.joint(i).name for i in range(count)]
    joints = [name + side for side in ("_r", "_l") for name in names]
    rng = np.random.default_rng(4)
    poses = rng.uniform(-0.3, 0.3, (2, len(joints)))
    rates = rng.normal(size=poses.shape)
    root = np.tile(model.qpos0[:7], (2, 1))
    speed = rng.normal(size=(2, 6))
    path = tmp_path / "gait.npz"
    np.savez(
        path,
        qpos_names=["root", "Abs_t1", *joints],
        qvel_names=["root", "Abs_t1", *reversed(joints)],
        qpos=np.column_stack((root, np.zeros(2), poses)),
        qvel=np.column_stack((speed, np.zeros(2), rates[:, ::-1])),
        frequency=100,
    )
    clip = load_gait_clip(path, model)
    np.testing.assert_array_equal(clip.qpos[:, :7], root)
    np.testing.assert_array_equal(clip.qvel[:, :6], speed)
    assert clip.frequency_hz == 100
    for frame in range(2):
        target.qpos[:] = clip.qpos[frame]
        target.qvel[:] = clip.qvel[frame]
        mujoco.mj_forward(model, target)
        for i, side in enumerate(("_r", "_l")):
            cols = slice(i * count, (i + 1) * count)
            source.qpos[:count] = poses[frame, cols]
            source.qvel[:count] = rates[frame, cols]
            mujoco.mj_forward(arm, source)
            mirror = np.diag([1, 1, -1 if side == "_l" else 1])
            for parent, child in (("clavicle", "scapula"), ("scapula", "humerus")):
                rot, omega = _relative_motion(source, parent, child)
                actual, velocity = _relative_motion(target, parent + side, child + side)
                np.testing.assert_allclose(
                    actual, mirror @ rot @ mirror, atol=1e-12, rtol=0
                )
                # Angular velocity is an axial vector under sagittal reflection.
                np.testing.assert_allclose(
                    velocity, np.linalg.det(mirror) * mirror @ omega, atol=1e-12, rtol=0
                )
