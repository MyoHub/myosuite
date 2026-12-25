# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""Relocate reset must not hang under P2eval randomization."""

from __future__ import annotations

import time

import pytest
from myosuite import make_env

pytestmark = pytest.mark.tier1


def test_relocate_p2eval_reset_bounded() -> None:
    """P2eval used an unbounded ``while ncon > 0`` loop that hung SB3."""
    import myosuite  # noqa: F401

    env = make_env("myoChallengeRelocateP2eval-v0")
    try:
        t0 = time.perf_counter()
        for seed in range(8):
            env.reset(seed=seed)
        elapsed = time.perf_counter() - t0
        assert elapsed < 5.0, f"reset hung or too slow: {elapsed:.2f}s for 8 seeds"
    finally:
        env.close()


def test_relocate_reset_ignores_arm_contacts() -> None:
    """A contact that never involves the object, table or bin must not force resampling.

    Some arm models keep permanent contacts (e.g. the shoulder resting on the
    torso). Counting them made every reset exhaust all retries.
    """
    import mujoco

    env = make_env("myoChallengeRelocateP1-v0")
    try:
        u = env.unwrapped
        env.reset(seed=0)
        # Fixed sphere inside the upper-arm collider: a contact at every reset.
        pos = u.data.geom_xpos[u.model.geom("humerus_coll_r").id].copy()
        u._mj_spec.worldbody.add_geom(
            name="test_shoulder_rest",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.03, 0.0, 0.0],
            pos=pos,
            contype=1,
            conaffinity=1,
        )
        u.model = u._mj_spec.compile()
        u.data = mujoco.MjData(u.model)

        draws = 0
        reset_task = u.reset_task

        def counting_reset_task(np_random):
            nonlocal draws
            draws += 1
            return reset_task(np_random)

        u.reset_task = counting_reset_task
        env.reset(seed=1)
        assert u.data.ncon > 0, "test setup: the arm contact is missing"
        assert draws == 1, f"reset resampled {draws - 1} times for an arm contact"
    finally:
        env.close()
