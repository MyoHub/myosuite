# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""MuJoCo references for independent quaternion positions and angular velocities."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mjlab")

pytestmark = pytest.mark.tier1

_XML = """
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body name="root">
      <site name="base" pos="0.1 -0.2 0.3"/>
      <freejoint/>
      <geom size="0.02"/>
      <body name="arm" pos="0.1 0.2 0.3" euler="0.4 0.2 -0.1">
        <joint name="shoulder" type="ball" range="0 3" pos="0.1 0.03 0"/>
        <geom size="0.02"/>
        <body name="forearm" pos="0.05 0.1 0">
          <joint name="elbow" range="-1 1"/>
          <joint name="slide" type="slide" range="-1 1" axis="1 0 0"/>
          <geom size="0.02"/>
          <site name="tip" pos="0 0.15 0.1"/>
        </body>
      </body>
    </body>
  </worldbody>
  <equality><joint joint1="slide" joint2="elbow" polycoef="0 0.1 0 0 0"/></equality>
  <tendon>
    <fixed name="flex"><joint joint="elbow" coef="0.25"/></fixed>
    <spatial name="span"><site site="base"/><site site="tip"/></spatial>
  </tendon>
  <actuator>
    <muscle name="flex" tendon="flex" lengthrange="-0.25 0.25" force="20"/>
    <muscle name="span" tendon="span" lengthrange="0.1 1.1" force="20"/>
  </actuator>
</mujoco>
"""


@pytest.mark.parametrize("unbind", [False, True])
def test_ball_forward_and_tendons(unbind: bool) -> None:
    """Check an offset ball followed by a hinge and a coupled slide."""
    from supermimic.muscle_geometry import MuscleGeometry

    m = mujoco.MjModel.from_xml_string(_XML)
    geo = MuscleGeometry(m, "cpu", dtype=torch.float64)
    kin = geo.kin
    kin.unbind = unbind
    data = mujoco.MjData(m)
    quat = np.empty(4)
    mujoco.mju_euler2Quat(quat, np.array([0.3, -0.2, 0.4]), "xyz")
    data.qpos[7:] = [*quat, 0.2, 0.02]
    data.qvel[6:] = [0.6, -0.5, 0.7, -0.3, -0.03]
    mujoco.mj_forward(m, data)
    q = torch.tensor(data.qpos[None, 7:-1], requires_grad=True)
    qd = torch.tensor(data.qvel[None, 6:-1], requires_grad=True)
    full, rates = kin.full_joint_state(q, qd)
    np.testing.assert_allclose(full.detach()[0], data.qpos[7:], atol=1e-12)
    np.testing.assert_allclose(rates.detach()[0], data.qvel[6:], atol=1e-12)
    z = q.new_zeros(1, 3)
    pos, rot, vel, omega = kin.forward(z, kin.R_off[None], z, z, q, qd, all_bodies=True)
    for name in ("arm", "forearm"):
        i = kin.body_names.index(name)
        body = m.body(name).id
        twist = np.empty(6)
        mujoco.mj_objectVelocity(m, data, mujoco.mjtObj.mjOBJ_XBODY, body, twist, 0)
        np.testing.assert_allclose(pos.detach()[0, i], data.xpos[body], atol=1e-12)
        np.testing.assert_allclose(
            rot.detach()[0, i], data.xmat[body].reshape(3, 3), atol=1e-12
        )
        np.testing.assert_allclose(vel.detach()[0, i], twist[3:], atol=1e-12)
        np.testing.assert_allclose(omega.detach()[0, i], twist[:3], atol=1e-12)
    lengths, speeds = geo.length_velocity(q, qd)
    np.testing.assert_allclose(lengths.detach()[0], data.actuator_length, atol=1e-12)
    np.testing.assert_allclose(speeds.detach()[0], data.actuator_velocity, atol=1e-12)
    assert torch.autograd.gradcheck(geo.length_velocity, (q, qd))


@pytest.mark.parametrize("structured", [False, True])
@pytest.mark.parametrize("fixed_root", [False, True])
def test_ball_dynamics(structured: bool, fixed_root: bool) -> None:
    """Match MuJoCo's local rotation increments and preserve quaternion signs."""
    from supermimic.heads import flatten_body, unflatten_body
    from supermimic.networks import WorldModel

    model = mujoco.MjModel.from_xml_string(_XML)
    data = mujoco.MjData(model)
    mujoco.mju_euler2Quat(data.qpos[7:11], np.array([0.3, -0.2, 0.4]), "xyz")
    data.qvel[6:] = [0.6, -0.5, 0.7, -0.3, -0.03]
    q0 = data.qpos.copy()
    mujoco.mj_integratePos(model, data.qpos, data.qvel, 0.01)
    delta = np.empty(model.nv)
    mujoco.mj_differentiatePos(model, delta, 1.0, q0, data.qpos)
    q = torch.tensor(q0[None, 7:-1])
    q1 = torch.tensor(data.qpos[None, 7:-1])
    v = torch.tensor(data.qvel[None, 6:-1])
    z = q.new_zeros(1, 3)
    R = torch.eye(3, dtype=q.dtype)[None]
    s = (z, R, z, z, q, 0.9 * v)
    s1 = (z, R, z, z, q1, v)
    wm = WorldModel(
        5,
        2,
        1,
        hidden=(16,),
        structured=structured,
        fixed_root=fixed_root,
        ball_cols=((0, 0),),
    ).double()
    torch.testing.assert_close(unflatten_body(flatten_body(s), 5), s)
    inc = wm.increments(s, s1)
    torch.testing.assert_close(inc[0, 12:16], torch.tensor(delta[6:-1]))
    target = wm.targets(s, s1)
    torch.testing.assert_close(wm.integrate(s, target), s1)
    flipped = q1.clone()
    flipped[..., :4].neg_()
    torch.testing.assert_close(wm.targets(s, (*s1[:4], flipped, v)), target)
    act = q.new_zeros(1, 2)
    predicted, _ = wm.step(s, act, act)
    error = wm.state_error(predicted, s1)
    assert error.shape == (1, 20)
    error.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in wm.net.parameters())


def test_tracking_heads_use_mixed_reference(tmp_path: Path) -> None:
    """Read an actual clip and recover zero joint errors at every reference frame."""
    from myosuite.envs.myo.tasks.mimic.tracking.motion import build_motion_lib
    from supermimic.heads import StepCtx, TrackingHeads
    from supermimic.kinematics import SkeletonKinematics
    from supermimic.muscle_geometry import MuscleGeometry

    m = mujoco.MjModel.from_xml_string(_XML)
    pos = np.tile(m.qpos0, (2, 1))
    vel = np.zeros(m.nv)
    vel[6:] = [0.6, -0.5, 0.7, -0.3, -0.03]
    mujoco.mj_integratePos(m, pos[1], vel, 0.04)
    path = tmp_path / "motion.npz"
    np.savez(
        path,
        frequency=25.0,
        qpos=pos,
        joint_names=[m.joint(i).name for i in range(m.njnt)],
        jnt_type=m.jnt_type,
    )
    tracked = ["root", "arm", "forearm"]
    motion = build_motion_lib([str(path)], m, tracked, 0.02).map(torch.as_tensor)
    kin = SkeletonKinematics(tracked, "cpu", m)
    heads = TrackingHeads(kin, motion, MuscleGeometry(m, "cpu"))
    frames = motion.frames
    q = frames["reset_qpos"][:, 7:-1]
    qd = frames["reset_qvel"][:, 6:-1]
    torch.testing.assert_close(heads.q, q)
    zero = q.new_zeros(3, 3)
    state = (zero, heads.root_R, zero, zero, q, qd, q.new_zeros(3, 2), q[:, :0])
    ctx = StepCtx(state, torch.arange(3))
    extras = heads.critic_extras(ctx)
    assert extras.shape == (3, heads.critic_extras_dim()) == (3, 15)
    torch.testing.assert_close(extras[:, 5:], q.new_zeros(3, 10))
    current, _ = heads.track(ctx)
    torch.testing.assert_close(current.body_pos, frames["body_pos"])
    torch.testing.assert_close(current.body_lin_vel, frames["body_lin_vel"])
