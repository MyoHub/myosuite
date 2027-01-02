# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""clean_foot_contact: stance feet stand still on the floor and the rest is kept."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics.foot_contact import (
    FootContactConfig,
    SoleModel,
    clean_foot_contact,
)
from myosuite.biomechanics.inverse_kinematics import solve_ik
from myosuite.utils.reach_workspace import _site_positions

pytestmark = pytest.mark.tier1

DT = 0.01
FEET = [["foot_l"], ["foot_r"]]


def _leg(side: str, y: float) -> str:
    return f"""<body name="thigh_{side}" pos="0 {y} 0">
  <joint name="hip_flex_{side}" axis="0 1 0" range="-1.5 1.5"/>
  <joint name="hip_add_{side}" axis="1 0 0" range="-1 1"/>
  <joint name="hip_rot_{side}" axis="0 0 1" range="-1 1"/>
  <geom type="capsule" fromto="0 0 0 0 0 -.4" size=".04"/>
  <body name="shank_{side}" pos="0 0 -.4">
    <joint name="knee_{side}" axis="0 1 0" range="0 2.5"/>
    <joint name="knee_slide_{side}" type="slide" axis="1 0 0" range="-.1 .1"/>
    <geom type="capsule" fromto="0 0 0 0 0 -.4" size=".035"/>
    <body name="foot_{side}" pos="0 0 -.4">
      <joint name="ankle_{side}" axis="0 1 0" range="-1 1"/>
      <joint name="subtalar_{side}" axis="1 0 0" range="-1 1"/>
      <geom type="capsule" fromto="-.05 .03 -.04 .15 .03 -.04" size=".02"/>
      <geom type="capsule" fromto="-.05 -.03 -.04 .15 -.03 -.04" size=".02"/>
    </body>
  </body>
</body>"""


# Two legs on a free pelvis, an arm that no foot moves, and a nonlinear knee coupling.
BIPED = f"""<mujoco><compiler angle="radian"/><worldbody>
<body name="pelvis" pos="0 0 .82"><freejoint name="root"/><geom type="sphere" size=".1"/>
  <body name="arm" pos="0 0 .3"><joint name="shoulder" axis="0 1 0" range="-.4 .4"/>
    <geom type="capsule" fromto="0 0 0 0 0 -.3" size=".03"/></body>
  {_leg("l", 0.1)}{_leg("r", -0.1)}
</body></worldbody><equality>
  <joint joint1="knee_slide_l" joint2="knee_l" polycoef="0 .01 .005 0 0"/>
  <joint joint1="knee_slide_r" joint2="knee_r" polycoef="0 .01 .005 0 0"/>
</equality></mujoco>"""


def _smoothstep(s: np.ndarray) -> np.ndarray:
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


@pytest.fixture(scope="module")
def soles() -> SoleModel:
    return SoleModel.from_spec(mujoco.MjSpec.from_string(BIPED), FEET)


@pytest.fixture(scope="module")
def clip(soles: SoleModel) -> tuple[np.ndarray, np.ndarray]:
    """A right step past the left foot; both feet slide 4 cm, and the right one hovers
    2 cm in stance but swings 5 mm above the floor. Returns ``(qpos, contact)``."""
    model = soles.model
    t = np.arange(100) * DT
    swing = (t - 0.35) / 0.3
    slide = 0.04 * t / t[-1]
    dip = _smoothstep(5 * swing) * _smoothstep(5 * (1 - swing))
    # Origins of the two feet; a flat foot stands on the floor at a height of 6 cm.
    left = np.stack([0.1 + slide, 0 * t + 0.1, 0 * t + 0.06], axis=1)
    right = np.stack(
        [slide + 0.3 * _smoothstep(swing), 0 * t - 0.1, 0.08 - 0.015 * dip], axis=1
    )
    names = [name for foot in soles.sites for name in foot]
    local = np.stack([model.site(name).pos for name in names])
    goals = np.repeat(np.stack([left, right], axis=1), 4, axis=1) + local
    legs = [model.joint(j).name for j in range(2, model.njnt)]  # not root, shoulder
    qpos = np.zeros((len(t), model.nq))
    pose = model.qpos0.copy()
    pose[[model.joint(f"knee_{side}").qposadr[0] for side in "lr"]] = 0.4
    for k, goal in enumerate(goals):
        pose[0] = 0.05 + 0.2 * t[k]
        pose = solve_ik(model, dict(zip(names, goal)), joints=legs, qpos=pose, tol=1e-6)
        qpos[k] = pose
    qpos[:, model.joint("shoulder").qposadr[0]] = 0.5 * np.sin(2 * np.pi * t)
    return qpos, np.stack([np.ones(len(t), bool), (swing < 0) | (swing > 1)], axis=1)


@pytest.fixture(scope="module")
def clean(soles: SoleModel, clip: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    qpos, contact = clip
    return clean_foot_contact(soles, qpos, DT, contact)


def _sole(soles: SoleModel, qpos: np.ndarray, foot: int) -> np.ndarray:
    """Lowest points ``(T, S, 3)`` of the sole geoms of *foot*."""
    ids = tuple(soles.model.site(name).id for name in soles.sites[foot])
    points = _site_positions(soles.model, qpos, ids)
    points[..., 2] -= soles.radius[foot]
    return points


def _assert_knees_coupled(model: mujoco.MjModel, qpos: np.ndarray) -> None:
    for side in "lr":
        knee = qpos[:, model.joint(f"knee_{side}").qposadr[0]]
        slide = qpos[:, model.joint(f"knee_slide_{side}").qposadr[0]]
        np.testing.assert_allclose(slide, 0.01 * knee + 0.005 * knee**2, atol=1e-12)


def test_stance_feet_stand_still_on_the_floor(soles, clip, clean) -> None:
    # The average over 2 x 5 frames relaxes the feet near touchdown and lift-off.
    for foot, stance in ((0, slice(10, 90)), (1, slice(10, 25)), (1, slice(75, 90))):
        before, after = (_sole(soles, q, foot)[stance] for q in (clip[0], clean))
        assert np.ptp(before[..., 0], axis=0).min() > 5e-3
        assert np.ptp(after[..., :2], axis=0).max() < 1e-3
        assert np.abs(after[..., 2]).max() < 1e-3
        np.testing.assert_allclose(after.mean(0)[:, 0], before.mean(0)[:, 0], atol=2e-3)


def test_feet_stay_out_of_the_floor_without_spikes(soles, clean) -> None:
    lowest = min(_sole(soles, clean, foot)[..., 2].min() for foot in (0, 1))
    assert lowest > -1e-3  # also in the swing, 1.5 cm below the height of the stance
    acceleration = np.abs(np.diff(clean[:, 7:], 2, axis=0)) / DT**2
    assert acceleration.max() < 200


def test_only_the_legs_change(soles, clip, clean) -> None:
    model = soles.model
    # The clip moves the shoulder past its range; this too is kept.
    kept = [*range(7), model.joint("shoulder").qposadr[0]]
    np.testing.assert_array_equal(clean[:, kept], clip[0][:, kept])
    _assert_knees_coupled(model, clean)


def test_joints_stay_in_range_when_the_floor_is_out_of_reach(soles, clip) -> None:
    qpos, contact = clip
    raised = qpos.copy()
    raised[:, 2] += 0.05
    model = soles.model
    config = FootContactConfig(max_hover=0.1)
    clean = clean_foot_contact(soles, raised, DT, contact, config)
    legs = np.arange(2, model.njnt)
    low, high = model.jnt_range[legs].T
    angles = clean[:, model.jnt_qposadr[legs]]
    assert (angles >= low).all() and (angles <= high).all()
    assert (angles == low).any()  # a straight knee
    _assert_knees_coupled(model, clean)


def test_stance_is_contact_near_the_floor(soles, clip) -> None:
    qpos, contact = clip
    same = clean_foot_contact(soles, qpos, DT, np.zeros_like(contact))
    np.testing.assert_allclose(same, qpos, atol=1e-6)
    # The right foot hovers 2 cm above the floor in contact. Above max_hover it is in
    # the air and keeps its motion, like a raised foot that the source marks.
    config = FootContactConfig(max_hover=0.01)
    clean = clean_foot_contact(soles, qpos, DT, contact, config)
    before, after = (_sole(soles, q, 1) for q in (qpos, clean))
    np.testing.assert_allclose(after, before, atol=1e-5)


@pytest.fixture(scope="module")
def roller() -> SoleModel:
    """A capsule across the walking direction: slides along x and z, and a pitch."""
    spec = mujoco.MjSpec.from_string("""<mujoco><worldbody>
      <body name="foot" pos="0 0 .05">
        <joint name="x" type="slide" axis="1 0 0"/>
        <joint name="z" type="slide" axis="0 0 1"/><joint name="pitch" axis="0 1 0"/>
        <geom type="capsule" fromto="0 -.1 0 0 .1 0" size=".05"/>
      </body></worldbody></mujoco>""")
    return SoleModel.from_spec(spec, [["foot"]])


def test_a_foot_may_roll_but_not_spin(roller) -> None:
    pitch = np.linspace(0, 1, 60)
    rolling = np.stack([0.05 * pitch, 0 * pitch, pitch], axis=1)
    contact = np.ones((60, 1), bool)
    clean = clean_foot_contact(roller, rolling, DT, contact)
    np.testing.assert_allclose(clean, rolling, atol=1e-5)
    spinning = rolling * [0, 1, 1]
    clean = clean_foot_contact(roller, spinning, DT, contact)
    travel = np.diff(clean[5:-5, 0])
    np.testing.assert_allclose(travel, np.diff(rolling[5:-5, 0]), atol=1e-5)


def test_shift_is_interpolated_across_a_swing(roller) -> None:
    t = np.arange(60)
    contact = (t < 20) | (t >= 40)
    clip = np.zeros((60, 3))
    clip[:, 0] = 0.001 * t  # 19 mm in each stance
    clean = clean_foot_contact(roller, clip, DT, contact[:, None])
    expected = np.interp(t, [19, 40], [-0.0095, 0.0095])[25:35]
    np.testing.assert_allclose((clean - clip)[25:35, 0], expected, atol=1e-5)


def test_height_of_a_foot(roller) -> None:
    t = np.arange(90)
    clip = np.zeros((90, 3))
    clip[:, 1] = 0.02
    clip[20, 1] = 0.0  # a stance foot that touches the floor once
    clip[70:75, 1] = -0.01  # a swing foot in the floor
    clean = clean_foot_contact(roller, clip, DT, (t < 45)[:, None])[:, 1]
    assert clean.min() > -1e-5
    np.testing.assert_allclose(clean[[0, 9, 31, 44]], 0.0, atol=1e-5)
    np.testing.assert_allclose(clean[[57, 85, 89]], 0.02, atol=1e-5)
    # At 20 Hz, blend_time is one frame on each side.
    clean = clean_foot_contact(roller, clip, 0.05, (t < 45)[:, None])[:, 1]
    np.testing.assert_allclose(clean[[17, 23]], 0.0, atol=1e-5)


def test_every_collision_geom_counts_for_the_height() -> None:
    spec = mujoco.MjSpec.from_string("""<mujoco><worldbody><body name="foot" pos="0 0 .1">
      <joint name="z" type="slide" axis="0 0 1"/>
      <geom type="capsule" fromto="-.05 0 0 .1 0 0" size=".02"/>
      <geom type="ellipsoid" pos="-.05 0 -.02" size=".02 .02 .01"/>
      <geom type="sphere" pos="0 0 -.05" size=".02" contype="0" conaffinity="0"/>
    </body></worldbody></mujoco>""")
    soles = SoleModel.from_spec(spec, [["foot"]])
    config = FootContactConfig(max_hover=0.1)
    contact = np.ones((20, 1), bool)
    clean = clean_foot_contact(soles, np.zeros((20, 1)), DT, contact, config)
    np.testing.assert_allclose(clean, -0.07, atol=1e-5)  # the pad on the floor


def test_sole_sites_come_from_the_collision_geoms() -> None:
    spec = mujoco.MjSpec.from_string("""<mujoco><worldbody>
      <body name="heel"><freejoint/>
        <geom type="capsule" fromto="-.05 0 0 .15 0 0" size=".02"/>
        <geom type="capsule" fromto="0 0 0 0 0 1" size=".1" contype="0" conaffinity="0"/>
        <body name="toes" pos=".2 0 0">
          <geom type="sphere" size=".01 .1"/><geom type="ellipsoid" size=".1 .1 .1"/>
        </body>
      </body>
      <body name="block"><geom type="box" size=".1 .1 .1"/></body>
    </worldbody></mujoco>""")
    soles = SoleModel.from_spec(spec, [["heel", "toes"]])
    assert spec.compile().nsite == 0  # the spec is not modified
    data = mujoco.MjData(soles.model)
    mujoco.mj_kinematics(soles.model, data)
    x = [data.site(name).xpos[0] for name in soles.sites[0]]
    np.testing.assert_allclose(sorted(x), [-0.05, 0.15, 0.2], atol=1e-12)
    assert sorted(soles.radius[0]) == [0.01, 0.02, 0.02]
    with pytest.raises(ValueError, match="No collision sphere or capsule"):
        SoleModel.from_spec(spec, [["block"]])


def test_contact_needs_a_value_per_frame_and_foot(soles, clip) -> None:
    qpos, contact = clip
    for wrong in (contact[:, :1], contact[1:]):
        with pytest.raises(ValueError, match="contact must have shape"):
            clean_foot_contact(soles, qpos, DT, wrong)
