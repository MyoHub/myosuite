# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""Residual reduction recovers mass properties and removes injected errors."""

from __future__ import annotations

import copy

import mujoco
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

from myosuite import make_env
from myosuite.biomechanics.inverse_dynamics import ClipKinematics, inverse_dynamics
from myosuite.biomechanics.residual_reduction import (
    MAX_COM_SHIFT,
    ResidualReductionConfig,
    adjust_mass_properties,
    foot_slip,
    residual_reduction,
)
from myosuite.biomechanics.static_optimization import (
    StaticOptimizationConfig,
    StaticOptimizationError,
)
from myosuite.physics.joint_coupling import JointCouplings, project_joint_couplings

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


def test_root_change_and_fixed_load_points() -> None:
    """Inconsistent loads move and turn the root. The change is reported in the world
    frame, and the loads keep acting at their points in the world."""
    model = _torso()
    kin, loads = _supported_motion(model)
    loads[:, _ROOT] += [5.0, -3.0, 4.0, 0.3, -0.2, 0.25]
    config = ResidualReductionConfig(
        adjust_mass=False, adjust_com=False, residual_fraction=0.3, root_kp=400.0
    )
    res = residual_reduction(model, kin, external_qfrc=loads, config=config)
    moved = res.kinematics
    start, end = (
        Rotation.from_quat(np.roll(k.qpos[:, _QUAT], -1, axis=1)) for k in (kin, moved)
    )
    shift, turn = res.root_change[:, :3], res.root_change[:, 3:]
    assert np.abs(shift).max() > 0.002 and np.abs(turn).max() > 0.01
    np.testing.assert_allclose(shift, (moved.qpos - kin.qpos)[:, _POS], atol=1e-12)
    np.testing.assert_allclose(turn, (end * start.inv()).as_rotvec(), atol=1e-7)

    data = mujoco.MjData(model)
    tau = inverse_dynamics(model, moved.qpos, moved.qvel, moved.qacc)
    for t in range(0, len(tau), 40):
        data.qpos[:] = moved.qpos[t]
        mujoco.mj_fwdPosition(model, data)
        load, applied = loads[t, _ROOT], np.zeros(model.nv)
        moment = start[t].apply(load[3:])
        point = kin.qpos[t, _POS]
        mujoco.mj_applyFT(model, data, load[:3], moment, point, _TORSO_ID, applied)
        r = (tau[t] - applied)[_ROOT]
        expected = np.r_[r[:3], end[t].apply(r[3:])]
        np.testing.assert_allclose(res.residual_after[t], expected, atol=1e-6)


def test_foot_slip() -> None:
    """A foot that drifts 4 cm during a stance phase of the input slides by 4 cm, a
    constant offset does not count as slip."""
    model = _torso()
    before = np.tile(model.qpos0, (30, 1))
    moved = before.copy()
    moved[:, _POS.start] += 0.01
    moved[10:20, _POS.start + 1] += np.linspace(0, 0.04, 10)
    stance = np.zeros(30, int)
    stance[5:25] = 1
    shift, slip = foot_slip(model, before, moved, "torso", stance=stance)
    assert len(shift) == 20 and abs(shift.max() - np.hypot(0.01, 0.04)) < 1e-9
    np.testing.assert_allclose(slip, [0.04], atol=1e-9)
    with pytest.raises(ValueError, match="stance must be"):
        foot_slip(model, before, moved, "torso", stance=np.arange(5, 25))


def _bump(
    time: float | np.ndarray, start: float, width: float
) -> tuple[np.ndarray, ...]:
    """A 20 mm bump on the root height with its first two derivatives, all continuous."""
    w, phase = np.pi / width, np.pi * np.clip((time - start) / width, 0.0, 1.0)
    sin, cos = np.sin(phase), np.cos(phase)
    rate = 0.08 * w * sin**3 * cos
    return 0.02 * sin**4, rate, 0.08 * (w * sin) ** 2 * (3 * cos**2 - sin**2)


def _with_bump(
    kinematics: ClipKinematics, start: float, width: float
) -> ClipKinematics:
    k = copy.deepcopy(kinematics)
    value, rate, acceleration = _bump(np.arange(len(k.qpos)) * 0.01, start, width)
    k.qpos[:, _POS.start + 2] += value
    k.qvel[:, _ROOT.start + 2] += rate
    k.qacc[:, _ROOT.start + 2] += acceleration
    return k


def _falling_motion() -> tuple[mujoco.MjModel, ClipKinematics]:
    """1 s of a falling torso that swings its limb: no external load acts."""
    model = _torso()
    data = mujoco.MjData(model)
    rec = {k: [] for k in ("qpos", "qvel", "qacc")}
    for i in range(501):
        data.ctrl[0] = np.sin(2 * np.pi * 1.3 * data.time)
        mujoco.mj_forward(model, data)
        if i % 5 == 0:
            for k, values in rec.items():
                values.append(getattr(data, k).copy())
        mujoco.mj_step(model, data)
    return model, ClipKinematics(*(np.array(v) for v in rec.values()), 0.01)


@pytest.mark.parametrize(
    ("fraction", "root_kp", "ratio"), [((0.1, 1.0), 100.0, 0.5), (0.05, 25.0, 0.1)]
)
def test_residuals_fall_on_an_injected_height_error(
    fraction: float | tuple[float, float], root_kp: float, ratio: float
) -> None:
    """Without contacts the bump needs a residual force; the simulated root departs
    from it, all else stays. A falling body reveals no mass properties."""
    model, falling = _falling_motion()
    kin = _with_bump(falling, 0.2, 0.5)
    config = ResidualReductionConfig(
        adjust_mass=True, adjust_com=True, residual_fraction=fraction, root_kp=root_kp
    )
    res = residual_reduction(model, kin, config=config)
    s = res.summary()
    assert s["force_before_N_max"] > 15.0
    assert 5.0 < s["root_mm_max"] < 20.0  # departs from the bump, never beyond it
    assert s["force_after_N_rms"] < ratio * s["force_before_N_rms"]
    others = np.r_[: _POS.start, _QUAT.stop : model.nq]
    np.testing.assert_array_equal(res.kinematics.qpos[:, others], kin.qpos[:, others])
    assert not res.adjustment.identified
    assert not res.adjustment.com_offset.any() and res.adjustment.mass_change == 0.0


@pytest.mark.parametrize("fraction", [0.1, 1.0])
def test_root_follows_its_equation_of_motion(fraction: float) -> None:
    """The loads hold the motion without the bump, so the added height ``y`` obeys
    ``y'' = fraction (b'' + kp (b - y) + 2 sqrt(kp) (b' - y'))`` with the bump ``b``."""
    model = _torso()
    motion, loads = _supported_motion(model)
    kin = _with_bump(motion, 0.4, 0.5)
    config = ResidualReductionConfig(
        adjust_mass=False, adjust_com=False, residual_fraction=(fraction, 1.0)
    )
    res = residual_reduction(model, kin, external_qfrc=loads, config=config)

    def slope(time: float, y: np.ndarray) -> list[float]:
        value, rate, acceleration = _bump(time, 0.4, 0.5)
        pull = config.root_kp * (value - y[0])
        damping = 2 * np.sqrt(config.root_kp) * (rate - y[1])
        return [y[1], fraction * (acceleration + pull + damping)]

    time = np.arange(len(kin.qpos)) * 0.01
    exact = solve_ivp(slope, time[[0, -1]], [0, 0], t_eval=time, max_step=0.01).y[0]
    height = (res.kinematics.qpos - motion.qpos)[:, _POS.start + 2]
    np.testing.assert_allclose(height, exact, atol=5e-5)  # [m]
    if fraction == 1.0:  # nothing is removed, so nothing changes
        np.testing.assert_allclose(res.kinematics.qpos, kin.qpos, atol=1e-12)


def test_measured_loads_correct_the_motion_and_not_the_model() -> None:
    """The loads belong to the motion without the bump: the root returns towards it.
    The model is right, so its mass and mass centre barely change."""
    model = _torso()
    motion, loads = _supported_motion(model)
    kin = _with_bump(motion, 0.4, 0.5)
    config = ResidualReductionConfig(residual_fraction=(0.05, 1.0), root_kp=25.0)
    res = residual_reduction(model, kin, external_qfrc=loads, config=config)
    s = res.summary()
    assert s["force_after_N_rms"] < 0.1 * s["force_before_N_rms"]
    assert 18.0 < s["root_mm_max"] < 22.0
    assert 0.0 < abs(res.adjustment.mass_change) < 0.002 * _MASS
    assert 0.0 < s["com_shift_mm"] < 1.0
    # Loads next to estimated contacts are no measured ground reactions.
    contacts = StaticOptimizationConfig(contact_forces=True)
    config = ResidualReductionConfig(contacts=contacts)
    res = residual_reduction(model, kin, external_qfrc=loads, config=config)
    assert res.adjustment.mass_change == 0.0 and not res.adjustment.com_offset.any()


@pytest.mark.parametrize("fraction", [0.3, (0.3, 1.0), (1.0, 0.3)])
def test_fraction_scales_the_force_and_the_moment_about_the_mass_centre(
    fraction: float | tuple[float, float],
) -> None:
    """Frame 0 has no tracking error, so its residuals shrink by the fractions."""
    model = _torso()
    kin, loads = _supported_motion(model)
    loads[:, _ROOT] += [5.0, -3.0, 4.0, 0.7, -0.5, 0.6]  # an inconsistent load
    config = ResidualReductionConfig(
        adjust_mass=False, adjust_com=False, residual_fraction=fraction
    )
    res = residual_reduction(model, kin, external_qfrc=loads, config=config)
    data = mujoco.MjData(model)
    data.qpos[:] = kin.qpos[0]
    mujoco.mj_fwdPosition(model, data)
    arm = data.subtree_com[_TORSO_ID] - data.xpos[_TORSO_ID]
    before, after = res.residual_before[0], res.residual_after[0]
    np.testing.assert_allclose(before[:3], [-5.0, 3.0, -4.0], atol=1e-6)
    of_force, of_moment = np.broadcast_to(fraction, 2)
    np.testing.assert_allclose(after[:3], of_force * before[:3], atol=1e-9)
    moments = [w[3:] - np.cross(arm, w[:3]) for w in (before, after)]
    np.testing.assert_allclose(moments[1], of_moment * moments[0], atol=1e-9)
    assert np.linalg.norm(moments[0]) > 0.5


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


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ({"residual_fraction": 1.2}, "residual_fraction"),
        ({"residual_fraction": (0.1, 0.2, 0.3)}, "residual_fraction"),
        ({"root_kp": -1.0}, "root_kp"),
        ({"contacts": StaticOptimizationConfig()}, "contact_forces=True"),
    ],
)
def test_rejects_invalid_settings(setting: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ResidualReductionConfig(**setting)


def test_reports_unusable_loads() -> None:
    model = _torso()
    kinematics, loads = _supported_motion(model)
    with pytest.raises(ValueError, match="external_qfrc must be"):
        residual_reduction(model, kinematics, external_qfrc=loads[:-1])
    loads[:, _ROOT] += [20.0, -10.0, 15.0, 3.0, -2.0, 2.5]
    config = ResidualReductionConfig(
        adjust_mass=False, adjust_com=False, residual_fraction=0.1
    )
    with pytest.raises(RuntimeError, match="root left the input motion at frame"):
        residual_reduction(model, kinematics, external_qfrc=loads, config=config)


def test_feet_return_to_the_floor() -> None:
    """A standing MyoLeg whose reference lifts the root 20 mm, feet off the floor:
    the simulated root stays on the estimated ground reactions."""
    env = make_env("myoLegWalk-v0")
    model = copy.deepcopy(env.unwrapped.model)
    env.close()
    stand = model.key_qpos[0].copy()
    stand[2] -= 0.005
    project_joint_couplings(JointCouplings.from_model(model), stand)
    time = np.arange(101) * 0.01
    qpos, qvel, qacc = np.tile(stand, (101, 1)), *np.zeros((2, 101, model.nv))
    for x, bump in zip((qpos, qvel, qacc), _bump(time, 0.2, 0.6), strict=True):
        x[:, 2] += bump
    config = ResidualReductionConfig(body="pelvis", feet=("calcn_r",))
    res = residual_reduction(
        model, ClipKinematics(qpos, qvel, qacc, 0.01), config=config
    )
    s = res.summary()
    weight = model.body_mass.sum() * 9.81
    assert s["force_before_N_max"] > 0.8 * weight
    assert s["force_after_N_rms"] < 0.2 * s["force_before_N_rms"]
    assert res.kinematics.qpos[:, 2].max() - stand[2] < 0.015
    assert s["calcn_r_slip_mm_max"] < 5.0
    # A frame without a solution must not pass its error on to the later frames.
    contacts = StaticOptimizationConfig(contact_forces=True, max_iter=1)
    config = ResidualReductionConfig(body="pelvis", contacts=contacts)
    with pytest.raises(StaticOptimizationError, match="frame 0: .*iterations"):
        residual_reduction(model, ClipKinematics(qpos, qvel, qacc, 0.01), config=config)
    # Estimated contacts: the mass and the mass centre are kept.
    assert res.adjustment.mass_change == 0.0 and not res.adjustment.com_offset.any()
