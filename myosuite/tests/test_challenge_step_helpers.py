# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""The per-step helpers of the challenge envs, against one-by-one reads."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np
import pytest

from myosuite import make_env
from myosuite.envs.myo.tasks.challenge import bimanual, tabletennis
from myosuite.physics.quat_math import quat2euler

pytestmark = pytest.mark.tier1


def _partners(env: Any, body: int) -> list[tuple[int, int]]:
    """``(geom, body)`` of whatever touches *body*, contact by contact."""
    model, data, partners = env.model, env.data, []
    for i in range(data.ncon):
        geoms = [int(g) for g in data.contact[i].geom]
        bodies = [int(model.geom_bodyid[g]) for g in geoms]
        if body in bodies:
            other = 1 - bodies.index(body)
            partners.append((geoms[other], bodies[other]))
    return partners


def test_ball_contact_labels_name_every_contact_of_the_ball() -> None:
    env = make_env("myoChallengeTableTennisP1-v0")
    env.reset(seed=0)
    u, ids = env.unwrapped, env.unwrapped.id_info
    label = tabletennis.PingpongContactLabels
    expected = {
        ids.paddle_gid: label.PADDLE,
        ids.own_half_gid: label.OWN,
        ids.opponent_half_gid: label.OPPONENT,
        ids.net_gid: label.NET,
        ids.ground_gid: label.GROUND,
    }
    seen = set()
    for geom in expected:
        start = u.data.geom_xpos[geom].copy()
        for offset in np.linspace(-0.05, 0.05, 11):
            u.data.qpos[u.ball_posadr : u.ball_posadr + 3] = start + [0, 0, offset]
            mujoco.mj_forward(u.model, u.data)
            labels = list(tabletennis.get_ball_contact_labels(u.model, u.data, ids))
            partners = _partners(u, ids.ball_bid)
            assert labels == [expected.get(g, label.ENV) for g, _ in partners]
            seen.update(labels)
    env.close()
    assert set(expected.values()) <= seen


def test_object_contact_labels_name_every_contact_of_the_object() -> None:
    env = make_env("myoChallengeBimanual-v0")
    env.reset(seed=0)
    u, ids = env.unwrapped, env.unwrapped.id_info
    adr = int(u.model.jnt_qposadr[u.model.body_jntadr[u.obj_bid]])
    places = u.data.xpos[1:].copy()
    rng, seen = np.random.default_rng(0), set()
    for place in np.repeat(places, 3, axis=0):
        u.data.qpos[adr : adr + 3] = place + rng.normal(0, 0.03, 3)
        mujoco.mj_forward(u.model, u.data)
        labels = list(bimanual.get_touching_objects(u.model, u.data, ids))
        partners = _partners(u, ids.manip_body_id)
        assert labels == [bimanual.body_id_to_label(b, ids) for _, b in partners]
        seen.update(labels)
    env.close()
    label = bimanual.ObjLabels
    assert {label.MYO, label.PROSTH, label.START, label.GOAL} <= seen


@pytest.mark.parametrize(
    "env_id", ["myoChallengeTableTennisP1-v0", "myoChallengeBimanual-v0"]
)
def test_actions_map_to_the_control_range(env_id: str) -> None:
    env = make_env(env_id)
    u = env.unwrapped
    muscle = u.model.actuator_dyntype == mujoco.mjtDyn.mjDYN_MUSCLE
    assert muscle.any() and not muscle.all()
    low, high = u.model.actuator_ctrlrange[~muscle].T
    for action, expected in ((-1.0, low), (0.0, (low + high) / 2), (1.0, high)):
        ctrl = u._process_controls(np.full(u.model.nu, action, dtype=np.float32))
        np.testing.assert_allclose(ctrl[~muscle], expected, atol=1e-12)
        np.testing.assert_allclose(ctrl[muscle], 1 / (1 + np.exp(-5 * (action - 0.5))))
    env.close()


def test_opponent_poses_and_soccer_joints_match_named_reads() -> None:
    chase, soccer = (
        make_env("myoChallengeChaseTagP2-v0"),
        make_env("myoChallengeSoccerP2-v0"),
    )
    for env in (chase, soccer):
        env.reset(seed=3)
        for _ in range(5):
            env.step(env.action_space.sample())
    u = soccer.unwrapped
    for data, pose in (
        (chase.unwrapped.data, chase.unwrapped.opponent.get_opponent_pose()),
        (u.data, u.goalkeeper.get_goalkeeper_pose()),
    ):
        yaw = quat2euler(data.mocap_quat[0])[2]
        np.testing.assert_array_equal(pose, [*data.mocap_pos[0, :2], yaw])
    qpos = [u.data.joint(j).qpos[0] for j in u.MYO_JOINTS]
    qvel = [u.data.joint(j).qvel[0] for j in u.MYO_JOINTS]
    np.testing.assert_array_equal(u._get_joint_qpos(), qpos)
    np.testing.assert_array_equal(u._get_joint_qvel(), qvel)
    chase.close()
    soccer.close()
