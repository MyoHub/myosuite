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
