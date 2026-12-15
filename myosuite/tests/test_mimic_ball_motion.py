# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Check ball joint references, angular limits and cached trajectories."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from myosuite.envs.tasks.mimic.tracking import motion

pytestmark = pytest.mark.tier1


def _model(limited: bool) -> mujoco.MjModel:
    limit = 'range="0 2"' if limited else 'limited="false"'
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <compiler angle="radian"/>
      <worldbody>
        <body name="root"><freejoint name="base"/><geom size=".03"/>
          <body name="arm">
            <joint name="shoulder" type="ball" {limit}/><geom size=".02"/>
            <body name="hand"><joint name="elbow" range="-1 1"/><geom size=".01"/></body>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """)


@pytest.mark.parametrize("format_name", ["canonical", "native", "inferred"])
@pytest.mark.parametrize("limited", [True, False])
def test_ball_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, format_name: str, limited: bool
) -> None:
    """Preserve the source rotation and enforce the angular limit only at reset."""
    model = _model(limited)
    pos = np.tile(model.qpos0, (2, 1))
    angle = np.array([1.5, 2.5])
    pos[:, 7:9] = -np.stack([np.cos(angle / 2), np.sin(angle / 2)], -1)
    pos[:, -1] = 0.25
    path = tmp_path / "motion.npz"
    if format_name == "canonical":
        np.savez(
            path,
            fps=25,
            joint_names=["elbow", "shoulder"],
            joint_pos=pos[:, [-1, 7, 8, 9, 10]],
            root_pos=pos[:, :3],
            root_quat=pos[:, 3:7],
        )
    else:
        types = {"jnt_type": model.jnt_type} if format_name == "native" else {}
        np.savez(
            path,
            frequency=25,
            joint_names=["base", "shoulder", "elbow"],
            qpos=pos,
            **types,
        )
    args = [str(path)], model, ["root", "arm", "hand"], 0.02
    frames = motion.build_motion_lib(*args, cache_dir=tmp_path).frames
    np.testing.assert_allclose(frames["joint_pos"][[0, -1]], pos[:, 7:], atol=1e-7)
    np.testing.assert_allclose(frames["joint_vel"][:, 0], 25.0, atol=1e-5)
    reset = frames["reset_qpos"]
    np.testing.assert_allclose(reset[0], pos[0], atol=1e-7)
    data = mujoco.MjData(model)
    data.qpos[:] = reset[-1]
    mujoco.mj_forward(model, data)
    expected = 2.0 if limited else 2.5
    actual = 2 * np.arctan2(-data.qpos[8], -data.qpos[7])
    np.testing.assert_allclose(actual, expected, atol=5e-7)
    limits = data.efc_type == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
    assert np.all(data.efc_pos[limits] >= 0)
    monkeypatch.setattr(
        motion, "_process_clip", lambda *a, **kw: pytest.fail("cache miss")
    )
    cached = motion.build_motion_lib(*args, cache_dir=tmp_path).frames
    for key, value in frames.items():
        np.testing.assert_array_equal(cached[key], value)


def test_strict_load_rejects_partial_ball_cache(tmp_path: Path) -> None:
    """A cached partial recording cannot satisfy a later strict load."""
    model = _model(limited=False)
    path = tmp_path / "partial.npz"
    np.savez(
        path,
        frequency=25,
        joint_names=["base", "shoulder"],
        qpos=np.tile(model.qpos0[:-1], (2, 1)),
        jnt_type=model.jnt_type[:-1],
    )
    args = [str(path)], model, ["root", "arm", "hand"], 0.02
    motion.build_motion_lib(*args, cache_dir=tmp_path, allow_missing_joints=True)
    with pytest.raises(ValueError, match="missing independent joints.*elbow"):
        motion.build_motion_lib(*args, cache_dir=tmp_path)
