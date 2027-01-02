# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Tracked kinematics on independent and coupled joints."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("supermimic")

pytestmark = pytest.mark.tier1


@pytest.mark.parametrize("unbind", [False, True])
def test_hinge_rotations_match_mujoco(body: Any, unbind: bool) -> None:
    from supermimic.kinematics import SkeletonKinematics

    from myosuite.envs.myo.tasks.mimic.tracking.models import model_cfg
    from myosuite.physics.joint_coupling import project_joint_couplings

    tracked = model_cfg("myofullbody").tracked_bodies
    kin = SkeletonKinematics(tracked, "cpu", body, dtype=torch.float64)
    kin.unbind = unbind
    info = kin.info
    q = body.qpos0[info.indep_qadr] + np.random.default_rng(42).normal(
        0, 0.15, (4, kin.num_q)
    )
    x = torch.tensor(q, requires_grad=True)
    zeros = torch.zeros(4, 3, dtype=x.dtype)
    p, r, _, _ = kin.forward(
        zeros, kin.R_off.expand(4, -1, -1), zeros, zeros, x, torch.zeros_like(x)
    )
    data = mujoco.MjData(body)
    ids = [body.body(name).id for name in tracked]
    for i, row in enumerate(q):
        data.qpos[info.root_qadr : info.root_qadr + 7] = [0, 0, 0, 1, 0, 0, 0]
        data.qpos[info.indep_qadr] = row
        project_joint_couplings(info.couplings, data.qpos, data.qvel)
        mujoco.mj_kinematics(body, data)
        np.testing.assert_allclose(p[i].detach().numpy(), data.xpos[ids], atol=1e-10)
        np.testing.assert_allclose(
            r[i].detach().numpy(), data.xmat[ids].reshape(-1, 3, 3), atol=1e-10
        )
    p.square().sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().max() > 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_muscles_match_mujoco(body: Any, dtype: torch.dtype) -> None:
    """Muscle length, velocity and force equal CPU MuJoCo's on random states."""
    from supermimic.muscle_geometry import MuscleGeometry

    from myosuite.physics.joint_coupling import project_joint_couplings

    geo = MuscleGeometry(body, "cpu", dtype=dtype)
    info = geo.kin.info
    rng = np.random.default_rng(0)
    q = rng.uniform(info.q_lo, info.q_hi, (100, geo.kin.num_q))
    qd = rng.normal(0, 5, q.shape)
    act = rng.uniform(0, 1, (len(q), body.nu))
    tq, tqd, tact = (torch.tensor(x, dtype=dtype) for x in (q, qd, act))
    length, velocity = geo.length_velocity(tq.requires_grad_(), tqd)
    assert torch.isfinite(torch.autograd.grad(length.sum(), tq)[0]).all()
    length, velocity = length.detach(), velocity.detach()
    force = geo.force(length, velocity, tact)
    data = mujoco.MjData(body)
    for i in range(len(q)):
        data.qpos[info.root_qadr : info.root_qadr + 7] = [0, 0, 0, 1, 0, 0, 0]
        data.qvel[:] = 0
        data.qpos[info.indep_qadr] = q[i]
        data.qvel[body.jnt_dofadr[info.indep_ids]] = qd[i]
        project_joint_couplings(info.couplings, data.qpos, data.qvel)
        data.act[body.actuator_actadr] = act[i]
        mujoco.mj_forward(body, data)
        np.testing.assert_allclose(length[i], data.actuator_length, 0, 2e-5)  # m
        np.testing.assert_allclose(velocity[i], data.actuator_velocity, 0, 1e-4)  # m/s
        np.testing.assert_allclose(force[i], data.actuator_force, 0, 0.05)  # N
