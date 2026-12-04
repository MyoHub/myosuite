# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Targets of the pose envs: one target is observed and rewarded, and the torso's is by name."""

from __future__ import annotations

from collections.abc import Callable

import mujoco
import numpy as np
import pytest

import myosuite  # noqa: F401
from myosuite import make_env
from myosuite.envs.myo.tasks.basic.torso.pose import torso_pose_target

pytestmark = pytest.mark.tier1


def _update_target(env) -> None:
    with pytest.warns(DeprecationWarning):
        env.update_target()


def _assign_target(env) -> None:
    env.target_jnt_value = env.target_jnt_value + 0.5


@pytest.mark.parametrize(
    "change_target",
    [_update_target, lambda env: env._update_target(restore_sim=True), _assign_target],
    ids=["update_target", "_update_target", "assign"],
)
def test_reward_scores_the_observed_target(change_target: Callable) -> None:
    env = make_env("myoElbowPose1D6MRandom-v0")
    u = env.unwrapped
    env.reset(seed=0)
    old_target = u.target_jnt_value.copy()
    change_target(u)
    assert not np.allclose(u.target_jnt_value, old_target)
    _, _, _, _, info = env.step(np.zeros(env.action_space.shape, np.float32))
    pose_err = info["obs_dict"]["pose_err"]
    np.testing.assert_allclose(pose_err, u.target_jnt_value - u.data.qpos[:1])
    # pose = -|target - qpos| of the target the policy observes.
    np.testing.assert_allclose(info["rwd_dict"]["pose"], -np.linalg.norm(pose_err))


@pytest.mark.parametrize("env_id", ["myoTorsoPoseFixed-v0", "myoTorsoExoPoseFixed-v0"])
def test_torso_pose_covers_the_joints_of_the_body(env_id: str) -> None:
    """Every spine joint has a target, the free bodies of the exosuit have none."""
    env = make_env(env_id).unwrapped
    env.reset(seed=0)
    spine = env.model.jnt_type != mujoco.mjtJoint.mjJNT_FREE
    np.testing.assert_array_equal(env.model.jnt_qposadr[spine], np.arange(spine.sum()))
    np.testing.assert_array_equal(env.target_jnt_value, np.zeros(spine.sum()))
    _, _, _, _, info = env.step(np.zeros(env.action_space.shape, np.float32))
    np.testing.assert_allclose(
        info["obs_dict"]["pose_err"], -env.data.qpos[: spine.sum()]
    )


def test_torso_target_goes_by_joint_name() -> None:
    """The joints of the spine differ between bodies, the task names only some of them."""
    hinge, free = int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_FREE)
    names, types = ["L5_S1_FE", "lat_bending", "exo"], [hinge, hinge, free]
    target = torso_pose_target(names, types, {"lat_bending": (0.0, 0.2)})
    np.testing.assert_allclose(target, [0.0, 0.1])
    with pytest.raises(ValueError, match="Abs_t1"):
        torso_pose_target(names, types, {"Abs_t1": (0.0, 0.0)})
