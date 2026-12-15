# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Hand pose and reach contracts across hand generations."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from myosuite import make_env
from myosuite.envs.tasks.suites.basic import Rpos, jnt_namesHand
from myosuite.physics.compliant_plant import has_dgf_actuators

pytestmark = pytest.mark.tier1


@pytest.mark.parametrize("env_id", ["myoHandPoseFixed-v0", "myoHandReachFixed-v0"])
def test_hand_contact_defaults(env_id: str) -> None:
    """Pose and reach use the provider's default contacts on the standalone hand."""
    env = make_env(env_id)
    try:
        model = env.unwrapped.model
        assert model.body("myoarm_r_root").parentid[0] == 0
        if has_dgf_actuators(model):
            from myo_sim.contacts import DEFAULT_CONTACTS, contacts_mode

            assert contacts_mode(model) == DEFAULT_CONTACTS
        else:
            assert model.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
            assert model.opt.impratio == 1.0
    finally:
        env.close()


@pytest.mark.parametrize(
    "suffix", ["Random", "Fixed", *(f"{i}Fixed" for i in range(10))]
)
def test_hand_pose_targets(suffix: str) -> None:
    """Pose error follows the registered joint names, including interleaved nodes."""
    env = make_env(f"myoHandPose{suffix}-v0")
    try:
        obs, _ = env.reset(seed=42)
        u = env.unwrapped
        model = u.model
        ids = [model.joint(name).qposadr[0] for name in jnt_namesHand]
        assert len(ids) == len(u.target_jnt_value) == 23
        np.testing.assert_allclose(
            u.get_obs_dict(u._accessor)["pose_err"],
            u.target_jnt_value - u.data.qpos[ids],
        )
        np.testing.assert_array_equal(env.reset(seed=42)[0], obs)
        assert np.isfinite(env.step(np.zeros(env.action_space.shape))[0]).all()
        if has_dgf_actuators(model):
            assert np.any(np.all(u._hand_poses[:, ids] == u.target_jnt_value, axis=1))
            data = mujoco.MjData(model)
            limited = np.flatnonzero(model.tendon_limited)
            low, high = model.tendon_range[limited].T
            for pose in u._hand_poses:
                data.qpos[:] = pose
                mujoco.mj_fwdPosition(model, data)
                assert np.all(data.contact.dist >= 0)
                assert np.all(data.ten_length[limited] >= low)
                assert np.all(data.ten_length[limited] <= high)
                eq = data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY
                np.testing.assert_allclose(data.efc_pos[eq], 0, atol=1e-7)
    finally:
        env.close()


@pytest.mark.parametrize("suffix", ["Random", "Fixed"])
def test_hand_reach_targets(suffix: str) -> None:
    """One posture must reproduce all five composed hand target positions."""
    env = make_env(f"myoHandReach{suffix}-v0")
    try:
        obs, _ = env.reset(seed=42)
        u = env.unwrapped
        np.testing.assert_array_equal(env.reset(seed=42)[0], obs)
        if has_dgf_actuators(u.model):
            from myosuite.envs.tasks.hand.targets import hand_postures

            poses, _ = hand_postures(u.model, *np.asarray(list(Rpos.values())).T)
            targets = u.data.site_xpos[u.target_sids]
            data = mujoco.MjData(u.model)
            for pose in poses:
                data.qpos[:] = pose
                mujoco.mj_kinematics(u.model, data)
                if np.allclose(data.site_xpos[u.tip_sids], targets, rtol=0, atol=1e-7):
                    break
            else:
                pytest.fail("No common hand posture reaches all five fingertip targets")
        assert np.isfinite(env.step(np.zeros(env.action_space.shape))[0]).all()
    finally:
        env.close()


def test_inactive_contacts_preserve_hand_target() -> None:
    """A feasible posture must survive a wider contact detection gap."""
    with make_env("myoHandPoseRandom-v0") as env:
        task = env.unwrapped
        model = task.model
        if not has_dgf_actuators(model):
            pytest.skip("Requires the composed hand")
        from myosuite.envs.tasks.hand.targets import hand_postures

        np.maximum(model.pair_gap, -model.pair_margin, out=model.pair_gap)
        data = mujoco.MjData(model)
        data.qpos[:] = task._hand_poses[0]
        mujoco.mj_fwdPosition(model, data)
        assert np.any((data.contact.dist < 0) & (data.contact.efc_address < 0))
        goal = task._hand_poses[0, task._target_qpos_ids]
        poses, _ = hand_postures(model, goal, goal)
        np.testing.assert_array_equal(poses[0], task._hand_poses[0])


def test_composed_hand_custom_reach_box() -> None:
    """Filter all five tips together even for narrow user supplied bounds."""
    env = make_env("myoHandReachRandom-v0")
    try:
        if not has_dgf_actuators(env.unwrapped.model):
            pytest.skip("Requires the composed hand")
        env.reset(seed=42)
        task = env.unwrapped
        points = task.data.site_xpos[task.target_sids].copy()
        bounds = {
            name: (point - 1e-6, point + 1e-6)
            for name, point in zip(task.target_reach_range, points, strict=True)
        }
    finally:
        env.close()
    with make_env("myoHandReachRandom-v0", target_reach_range=bounds) as bounded:
        bounded.reset(seed=43)
        task = bounded.unwrapped
        np.testing.assert_allclose(
            task.data.site_xpos[task.target_sids], points, rtol=0, atol=1e-6
        )


def test_composed_hand_random_reset_is_independent_of_fixed_goal() -> None:
    """A fixed pose command must allow different initial postures."""
    with make_env("myoHandPoseFixed-v0", reset_type="random") as env:
        task = env.unwrapped
        if not has_dgf_actuators(task.model):
            pytest.skip("Requires the composed hand")
        env.reset(seed=0)
        start = task.data.qpos.copy()
        goal = task.target_jnt_value.copy()
        env.reset(seed=1)
        assert not np.array_equal(task.data.qpos, start)
        np.testing.assert_array_equal(task.target_jnt_value, goal)


def test_composed_hand_fixed_range_uses_midpoint() -> None:
    """A fixed command uses the projection of the registered midpoint."""
    with make_env("myoHandPoseRandom-v0", target_type="fixed") as env:
        task = env.unwrapped
        if not has_dgf_actuators(task.model):
            pytest.skip("Requires the composed hand")
        from myosuite.envs.tasks.hand.targets import hand_postures

        midpoint = np.mean(list(Rpos.values()), axis=1)
        projected, ids = hand_postures(task.model, midpoint, midpoint)
        np.testing.assert_array_equal(task.target_jnt_value, projected[0, ids])


def test_composed_hand_reset_is_independent_of_target_ranges() -> None:
    """A narrow target distribution must not constrain the starting pose."""
    with make_env("myoHandPoseRandom-v0") as env:
        if not has_dgf_actuators(env.unwrapped.model):
            pytest.skip("Requires the composed hand")
        env.reset(seed=0)
        goal = env.unwrapped.target_jnt_value
        bounds = {
            name: (value - 1e-6, value + 1e-6)
            for name, value in zip(jnt_namesHand, goal, strict=True)
        }
        env.reset(seed=42)
        start = env.unwrapped.data.qpos.copy()
    with make_env("myoHandPoseRandom-v0", target_jnt_range=bounds) as env:
        env.reset(seed=42)
        np.testing.assert_array_equal(env.unwrapped.data.qpos, start)


@pytest.mark.parametrize("target_type", ["generate", "fixed"])
def test_hand_range_order(target_type: str) -> None:
    """Named bounds define the same poses in any insertion order."""
    env_id = "myoHandPoseRandom-v0"
    with make_env(env_id, target_type=target_type) as reference:
        reference.reset(seed=42)
        target = reference.unwrapped.target_jnt_value.copy()
        poses = reference.unwrapped._hand_poses

    bounds = dict(reversed(list(Rpos.items())))
    with make_env(env_id, target_type=target_type, target_jnt_range=bounds) as env:
        env.reset(seed=42)
        np.testing.assert_array_equal(env.unwrapped.target_jnt_value, target)
        if poses is not None:
            np.testing.assert_array_equal(env.unwrapped._hand_poses, poses)


def test_hand_range_requires_all_scored_joints() -> None:
    """A single named range must never broadcast to all hand joints."""
    with pytest.raises(ValueError, match="target_jnt_range"):
        make_env("myoHandPoseRandom-v0", target_jnt_range={"pro_sup_r": (0.0, 0.0)})
