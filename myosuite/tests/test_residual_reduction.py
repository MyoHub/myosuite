# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""Residual reduction recovers mass properties from known loads."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics.inverse_dynamics import ClipKinematics
from myosuite.biomechanics.residual_reduction import (
    MAX_COM_SHIFT,
    adjust_mass_properties,
)

pytestmark = pytest.mark.tier1

# A torso with OpenSim's y-up body frame and an unnamed limb; the torso's mass centre
# sits at the box centre. The free box comes first and is no part of the subject.
_TORSO = """
<mujoco>
  <worldbody>
    <body name="box" pos="2 0 1"><freejoint/><geom type="box" size=".1 .1 .1" mass="5"/></body>
    <body name="torso" pos="0 0 1" quat=".7071068 .7071068 0 0"><freejoint/>
      <geom type="box" size=".12 .25 .08" mass="{torso}" pos="{x} 0 {z}"/>
      <site name="a" pos=".12 -.25 0"/>
      <body pos="0 -.25 0"><joint name="hip" axis="0 0 1"/>
        <geom type="capsule" fromto="0 0 0 0 -.4 0" size=".04" mass="{limb}"/>
        <site name="b" pos=".04 -.12 0"/>
      </body>
    </body>
  </worldbody>
  <tendon><spatial name="flexor"><site site="a"/><site site="b"/></spatial></tendon>
  <actuator><motor joint="hip" gear="3"/><muscle name="muscle" tendon="flexor"/></actuator>
</mujoco>"""
_MASS = 13.0
_BOX, _TORSO_ID = 1, 2
_ROOT = slice(6, 12)  # the torso's free joint in qvel, qacc and forces
_POS, _QUAT = slice(7, 10), slice(10, 14)  # and in qpos


def _torso(x: float = 0.0, z: float = 0.0, scale: float = 1.0) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(
        _TORSO.format(torso=10 * scale, limb=3 * scale, x=x, z=z)
    )


def _supported_motion(model: mujoco.MjModel) -> tuple[ClipKinematics, np.ndarray]:
    """2 s of a swinging limb, both roots held near their start by recorded loads."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    start, held = data.qpos.copy(), slice(0, 12)
    mass = np.r_[np.full(3, 5.0), np.full(3, 0.1), np.full(3, _MASS), np.ones(3)]
    rec = {k: [] for k in ("qpos", "qvel", "qacc", "qfrc_applied")}
    for i in range(1001):
        error = np.empty(model.nv)
        mujoco.mj_differentiatePos(model, error, 1.0, data.qpos, start)
        data.qfrc_applied[held] = mass * (400 * error[held] - 20 * data.qvel[held])
        data.qfrc_applied[[2, 8]] += 9.81 * model.body_subtreemass[[_BOX, _TORSO_ID]]
        data.ctrl[0] = np.sin(2 * np.pi * 1.3 * data.time)
        mujoco.mj_forward(model, data)
        if i % 5 == 0:
            for k, values in rec.items():
                values.append(getattr(data, k).copy())
        mujoco.mj_step(model, data)
    qpos, qvel, qacc, loads = (np.array(v) for v in rec.values())
    return ClipKinematics(qpos, qvel, qacc, 0.01), loads


def test_mass_centre_and_mass_are_recovered_from_known_loads() -> None:
    """The motion of a torso with its mass centre 30 mm and -20 mm off along the
    horizontal body axes, analysed with a centred mass and 8 % too light."""
    true, model = _torso(0.03, -0.02), _torso(scale=0.92)
    kinematics, loads = _supported_motion(true)
    assert np.degrees(np.ptp(kinematics.qpos[:, -1])) > 40.0
    res = adjust_mass_properties(model, kinematics, loads, max_shift=0.05)
    np.testing.assert_array_equal(model.body_ipos[_TORSO_ID], 0.0)  # input unchanged
    np.testing.assert_allclose(res.com_offset, [0.03, 0.0, -0.02], atol=5e-4)
    assert abs(res.mass_change - 0.08 * _MASS) < 0.002 * _MASS
    np.testing.assert_allclose(res.model.body_mass, true.body_mass, rtol=0.002)
    np.testing.assert_allclose(res.model.body_inertia, true.body_inertia, rtol=0.002)
    assert res.model.body_mass[_BOX] == 5.0
    assert res.identified and not res.limited
    # 1.04 kg too light, 13 kg times 9.81 m/s^2 times the shift; z is up
    np.testing.assert_allclose(res.residual_before[2], -0.08 * _MASS * 9.81, atol=0.1)
    assert np.linalg.norm(res.residual_before[3:5]) > 3.0
    np.testing.assert_allclose(res.residual_after[2:5], 0.0, atol=1e-6)


@pytest.mark.parametrize("adjust_com", [False, True])
def test_muscle_strength_is_kept(adjust_com: bool) -> None:
    """A muscle whose peak force MuJoCo derives from the inertia keeps that force."""
    model = _torso()
    qpos, zero = np.tile(model.qpos0, (4, 1)), np.zeros((4, model.nv))
    loads = zero.copy()
    loads[:, _ROOT.start + 2] = 1.2 * _MASS * 9.81  # the subject is 20 % heavier
    loads[:, _ROOT.start + 3] = 2.0  # and its mass centre is elsewhere
    kinematics = ClipKinematics(qpos, zero, zero, 0.01)
    res = adjust_mass_properties(model, kinematics, loads, adjust_com=adjust_com)
    assert abs(res.mass_change - 0.2 * _MASS) < 1e-6
    assert res.com_offset.any() == adjust_com
    force = []
    for m in (model, res.model):
        data = mujoco.MjData(m)
        data.act[:] = 1.0
        mujoco.mj_forward(m, data)
        force.append(data.actuator_force[1])
    assert force[0] < -1.0
    np.testing.assert_allclose(force[1], force[0], rtol=1e-9)


def test_mass_centre_shift_is_limited_and_optional() -> None:
    """The default bound keeps the shift's direction and is reported; either adjustment
    can be left out without the other changing."""
    model = _torso()
    args = _supported_motion(_torso(0.03, -0.02))
    free = adjust_mass_properties(model, *args, max_shift=0.05).com_offset
    bound = adjust_mass_properties(model, *args)
    assert bound.limited and bound.identified
    assert abs(np.linalg.norm(bound.com_offset) - MAX_COM_SHIFT) < 1e-9
    np.testing.assert_allclose(
        bound.com_offset, free * MAX_COM_SHIFT / np.linalg.norm(free), atol=2e-4
    )
    mass_only = adjust_mass_properties(model, *args, adjust_com=False)
    assert not mass_only.com_offset.any()
    assert abs(mass_only.mass_change) < 0.002 * _MASS
    light = _torso(scale=0.92)
    com_only = adjust_mass_properties(light, *args, adjust_mass=False, max_shift=0.05)
    # The mass error leaks into the horizontal moments.
    assert abs(com_only.com_offset[0] - 0.03) < 0.01
    np.testing.assert_array_equal(com_only.model.body_mass, light.body_mass)
    neither = adjust_mass_properties(light, *args, adjust_mass=False, adjust_com=False)
    np.testing.assert_array_equal(neither.model.body_ipos, light.body_ipos)
    np.testing.assert_array_equal(neither.residual_after, neither.residual_before)


def test_rejects_what_it_cannot_adjust() -> None:
    model = _torso()
    kinematics, loads = _supported_motion(model)
    with pytest.raises(ValueError, match="does not support the subject's weight"):
        adjust_mass_properties(model, kinematics, -loads)
    with pytest.raises(ValueError, match="external_qfrc must be "):
        adjust_mass_properties(model, kinematics, loads[:-1])
    with pytest.raises(ValueError, match="external_qfrc must be finite"):
        adjust_mass_properties(model, kinematics, np.where(loads > 0, np.nan, loads))
    for bound in (-0.01, np.nan):
        with pytest.raises(ValueError, match="max_shift must not be negative"):
            adjust_mass_properties(model, kinematics, loads, max_shift=bound)
    model.opt.gravity[:] = 0.0
    with pytest.raises(ValueError, match="needs gravity"):
        adjust_mass_properties(model, kinematics, loads)
    fixed = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body name='torso'><joint name='j'/>"
        "<geom size='.1' mass='1'/></body></worldbody></mujoco>"
    )
    with pytest.raises(ValueError, match="no free joint above body 'torso'"):
        adjust_mass_properties(fixed, kinematics, loads)
