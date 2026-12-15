# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Mixed joint reference clips against native MuJoCo integration."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from myosuite.envs.myo.tasks.mimic.tracking import motion
from myosuite.envs.myo.tasks.mimic.tracking.config import resolve_task
from myosuite.envs.myo.tasks.mimic.tracking.env import observation_dims
from myosuite.envs.myo.tasks.mimic.tracking.models import ModelInfo

pytestmark = pytest.mark.tier1


def _model(fixed: bool) -> mujoco.MjModel:
    root = "" if fixed else '<freejoint name="base"/>'
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <compiler angle="radian"/>
      <worldbody>
        <body name="root">{root}<geom size=".05"/>
          <body name="arm" pos=".1 .2 .3">
            <joint name="shoulder" type="ball" range="0 2"/>
            <geom size=".05"/>
            <body name="hand" pos=".1 .3 .2">
              <joint name="elbow" range="-1 1"/>
              <joint name="slide" type="slide" axis="1 0 0" range="-1 1"/>
              <geom size=".05"/>
            </body>
          </body>
        </body>
      </worldbody>
      <equality><joint joint1="slide" joint2="elbow" polycoef="0 .1 0 0 0"/></equality>
    </mujoco>
    """)


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("fmt", ["native", "inferred", "canonical"])
def test_mixed_joint_motion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fixed: bool, fmt: str
) -> None:
    """Resample a local angular velocity from a rotated pose at three times the rate."""
    m = _model(fixed)
    dt = 0.02
    pos = np.tile(m.qpos0, (10, 1))
    mujoco.mju_euler2Quat(pos[0, -6:-2], np.array([0.3, -0.2, 0.4]), "xyz")
    vel = np.zeros(m.nv)
    vel[-5:] = [1.6, -1.5, 2.7, -0.3, -0.03]
    for i in range(1, len(pos)):
        pos[i] = pos[i - 1]
        mujoco.mj_integratePos(m, pos[i], vel, dt)
    path = tmp_path / "source.npz"
    src = pos[::3].copy()
    src[1, -6:-2] *= -1
    if fmt == "canonical":
        root = {} if fixed else {"root_pos": src[:, :3], "root_quat": src[:, 3:7]}
        np.savez(
            path,
            fps=1 / (3 * dt),
            **root,
            joint_names=["elbow", "shoulder"],
            joint_pos=src[:, [-2, -6, -5, -4, -3]],
        )
    else:
        np.savez(
            path,
            frequency=1 / (3 * dt),
            qpos=src,
            joint_names=[m.joint(i).name for i in range(m.njnt)],
            **({"jnt_type": m.jnt_type} if fmt == "native" else {}),
        )
    args = ([str(path)], m, ["root", "arm", "hand"], dt)
    frames = motion.build_motion_lib(*args, cache_dir=tmp_path).frames
    rates = np.broadcast_to(vel, (len(pos), m.nv))
    np.testing.assert_allclose(frames["joint_pos"], pos[:, -6:], atol=1e-7)
    np.testing.assert_allclose(frames["joint_vel"], rates[:, -5:], atol=1e-6)
    np.testing.assert_allclose(frames["reset_qpos"], pos, atol=1e-7)
    np.testing.assert_allclose(frames["reset_qvel"], rates, atol=1e-6)
    assert frames["root_qvel"].shape == (len(pos), 0 if fixed else 6)
    info = ModelInfo(m)
    assert info.indep_cols == [4]
    dims = observation_dims(resolve_task(), info, num_tracked=3)
    for name in ("joint_pos", "joint_vel"):
        assert dims[name] == frames[name].shape[1]
    monkeypatch.setattr(
        motion, "_process_clip", lambda *a, **kw: pytest.fail("cache miss")
    )
    cached = motion.build_motion_lib(*args, cache_dir=tmp_path).frames
    for name, expected in frames.items():
        np.testing.assert_array_equal(cached[name], expected)


def test_invalid_ball_clip(tmp_path: Path) -> None:
    """Reject incomplete or undefined rotations before computing kinematics."""
    m = _model(fixed=True)
    path = tmp_path / "invalid.npz"
    names = ["shoulder", "elbow"]
    np.savez(
        path, qpos=np.zeros((2, 2)), joint_names=names, jnt_type=[3, 3], frequency=50
    )
    with pytest.raises(ValueError, match="incompatible joint width for shoulder"):
        motion.build_motion_lib([str(path)], m, ["root", "arm"], 0.02)
    np.savez(path, joint_pos=np.zeros((2, 5)), joint_names=names, fps=50)
    with pytest.raises(ValueError, match="invalid quaternion for shoulder"):
        motion.build_motion_lib([str(path)], m, ["root", "arm"], 0.02)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("limited", [True, False])
def test_ball_limit_only_applies_at_reset(
    tmp_path: Path, sign: float, limited: bool
) -> None:
    """Preserve the recorded axis and quaternion sign when limiting reset angles."""
    m = _model(fixed=True)
    m.jnt_limited[0] = limited
    axis = np.array([2.0, -1.0, 2.0]) / 3
    src = np.tile(m.qpos0, (3, 1))
    for q, angle in zip(src, [0.0, 1.25, 2.5], strict=True):
        mujoco.mju_axisAngle2Quat(q[:4], axis, angle)
    expected = src.copy()
    if limited:
        mujoco.mju_axisAngle2Quat(expected[-1, :4], axis, 2.0)
    src[:, :4] *= sign
    expected[:, :4] *= sign
    path = tmp_path / "shoulder.npz"
    np.savez(
        path,
        qpos=src,
        joint_names=["shoulder", "elbow", "slide"],
        jnt_type=m.jnt_type,
        frequency=50,
    )
    frames = motion.build_motion_lib([str(path)], m, ["root", "arm"], 0.02).frames
    np.testing.assert_allclose(frames["joint_pos"], src, atol=1e-7)
    np.testing.assert_allclose(frames["reset_qpos"], expected, atol=1e-7)
    data = mujoco.MjData(m)
    data.qpos[:] = frames["reset_qpos"][-1]
    mujoco.mj_forward(m, data)
    limits = data.efc_type == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
    assert np.all(data.efc_pos[limits] >= 0)
