# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Ball joints in the ``myoMimic-v0`` bookkeeping, checked against MuJoCo on a small chain."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

from myosuite.envs.myo.tasks.mimic.tracking.models import ModelInfo
from myosuite.envs.myo.tasks.mimic.tracking.motion import build_motion_lib
from myosuite.terms import mimic_track as mt

pytestmark = pytest.mark.tier1

XML = """
<mujoco>
  <worldbody>
    <body name="root" pos="0 0 1"><freejoint name="root"/><geom size=".1"/>
      <body name="a" pos=".1 0 .2" quat=".9 .1 .3 -.2">
        <joint name="h1" axis="0 1 .2" range="-60 40" limited="true"/>
        <joint name="b1" type="ball" pos=".02 -.01 .03" range="0 80" limited="true"/>
        <geom size=".05"/>
        <body name="b" pos="0 .3 0" quat=".5 .5 .5 .5">
          <joint name="s" type="slide" axis="1 0 0"/>
          <joint name="b2" type="ball"/><geom size=".05" pos=".1 0 0"/>
          <body name="c" pos=".3 0 0"><joint name="h2" range="0 120" limited="true"/>
            <geom size=".05" pos=".2 0 0"/></body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


@pytest.fixture(name="model")
def model_fixture() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(XML)


def _random_q(info: ModelInfo, n: int, rng: np.random.Generator) -> np.ndarray:
    q = rng.uniform(info.q_lo, info.q_hi, (n, len(info.q_lo)))
    for c, cone in zip(info.indep_balls, info.ball_cones):
        axis = rng.standard_normal((n, 3))
        axis *= cone * rng.random((n, 1)) / np.linalg.norm(axis, axis=1, keepdims=True)
        q[:, c : c + 4] = mt.rotvec_to_quat(np, axis)
    return q


def test_columns_and_ranges(model: mujoco.MjModel) -> None:
    info = ModelInfo(model)
    assert info.balls == info.indep_balls == (1, 6)
    assert (len(info.joint_qadr), len(info.joint_dadr)) == (11, 9)
    np.testing.assert_array_equal(info.joint_qadr, np.arange(7, 18))
    np.testing.assert_array_equal(info.joint_dadr, np.arange(6, 15))
    np.testing.assert_allclose(info.ball_cones, [np.radians(80), np.pi])
    assert (info.q_lo[5], info.q_hi[5]) == (-1.0, 1.0)  # the slide has no limits
    q = _random_q(info, 50, np.random.default_rng(0))
    np.testing.assert_allclose(info.clamp(q), q, atol=1e-12)
    out = q.copy()
    out[:, 1:5] = mt.rotvec_to_quat(np, np.tile([0.0, 2.0, 0.0], (50, 1)))
    edge = mt.rotvec_to_quat(np, np.array([0.0, np.radians(80), 0.0]))
    np.testing.assert_allclose(info.clamp(out)[:, 1:5], np.tile(edge, (50, 1)))


@pytest.mark.parametrize("amp", [0.0, 1e-5, 0.3, 2.0])
def test_difference_and_integration_match_mujoco(
    model: mujoco.MjModel, amp: float
) -> None:
    torch = pytest.importorskip("torch")
    info = ModelInfo(model)
    rng = np.random.default_rng(1)
    q0, q1 = _random_q(info, 40, rng), _random_q(info, 40, rng)
    dq = amp * rng.standard_normal((40, len(info.joint_dadr)))
    step = mt.joint_integrate(np, q0, dq, info.balls)
    diff = mt.joint_difference(np, q0, q1, info.balls)
    for k in range(40):
        a, b, v = model.qpos0.copy(), model.qpos0.copy(), np.zeros(model.nv)
        a[7:], b[7:], v[6:] = q0[k], q1[k], dq[k]
        res = np.zeros(model.nv)
        mujoco.mj_differentiatePos(model, res, 1.0, a, b)
        np.testing.assert_allclose(diff[k], res[6:], atol=1e-12)
        mujoco.mj_integratePos(model, a, v, 1.0)
        np.testing.assert_allclose(step[k], a[7:], atol=1e-12)
    feats = mt.joint_features(np, q1, info.balls)
    assert feats.shape[1] == len(info.joint_qadr) + 4
    flip = q1.copy()
    flip[:, 1:5] *= -1  # the same rotation
    np.testing.assert_allclose(
        mt.joint_features(np, flip, info.balls), feats, atol=1e-12
    )
    t = torch.as_tensor
    for fn, x in ((mt.joint_integrate, dq), (mt.joint_difference, q1)):
        np.testing.assert_allclose(
            fn(torch, t(q0), t(x), info.balls).numpy(), fn(np, q0, x, info.balls)
        )
    z = torch.zeros(40, 9, dtype=torch.float64, requires_grad=True)
    q = mt.joint_integrate(torch, t(q0), z, info.balls)
    mt.joint_difference(torch, t(q0), q, info.balls).sum().backward()
    torch.testing.assert_close(z.grad, torch.ones_like(z))


def test_clip_velocities_are_the_ball_angular_velocity(
    model: mujoco.MjModel, tmp_path: Path
) -> None:
    """A clip at constant child-frame velocity: every reference velocity is that velocity."""
    info = ModelInfo(model)
    rng = np.random.default_rng(2)
    qvel = np.concatenate((rng.standard_normal(6), 0.4 * rng.standard_normal(9)))
    qpos = [model.qpos0.copy()]
    for _ in range(60):
        qpos.append(qpos[-1].copy())
        mujoco.mj_integratePos(model, qpos[-1], qvel, 0.01)
    names = np.array([model.joint(j).name for j in range(model.njnt)])
    np.savez(tmp_path / "clip.npz", qpos=np.array(qpos), joint_names=names,
             jnt_type=model.jnt_type, frequency=100.0)  # fmt: skip
    lib = build_motion_lib([str(tmp_path / "clip.npz")], model, ["root", "c"], 0.02)
    fr = lib.frames
    assert fr["joint_pos"].shape[1] == 11 and fr["joint_vel"].shape[1] == 9
    np.testing.assert_allclose(
        fr["joint_vel"][1:-1], np.tile(qvel[6:], (lib.num_frames - 2, 1)), atol=1e-4
    )
    err = mt.joint_difference(
        np, fr["joint_pos"], np.array(qpos)[::2][: lib.num_frames, 7:], info.balls
    )
    assert np.abs(err).max() < 1e-5
