# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Ball joints (myo_sim 1.0's shoulders) in the kinematics, the world model's integration and the mirror, against
MuJoCo. The bodies need myo_sim 1.0 on the path; skipped otherwise."""

from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mjlab")

pytestmark = pytest.mark.tier1

BODIES = ("myofullbody_locomotion", "myofullbody")


@pytest.fixture(scope="module", name="body", params=BODIES)
def body_fixture(request: Any) -> tuple[str, Any]:
    from myosuite.envs.myo.tasks.mimic.tracking.models import ModelInfo, compiled_body

    try:
        m = compiled_body(request.param)
        info = ModelInfo(m)
    except Exception as e:  # noqa: BLE001  (a pre-1.0 myo_sim)
        pytest.skip(f"{request.param} does not build with this myo_sim: {e}")
    if not info.balls:
        pytest.skip("myo_sim without the v0.3 shoulders")
    return request.param, m


def _kin(name: str, m: Any, dtype: Any) -> Any:
    from myosuite.envs.myo.tasks.mimic.tracking.models import model_cfg
    from supermimic.kinematics import SkeletonKinematics

    return SkeletonKinematics(model_cfg(name).tracked_bodies, "cpu", m, dtype=dtype)


def _random_state(info: Any, n: int, dtype: Any) -> tuple:
    """Root state and joints over their full ranges."""
    from myosuite.terms import mimic_track as mt
    from supermimic.rotations import quat_to_mat

    gen = torch.Generator().manual_seed(0)
    rn = lambda *s: torch.randn(*s, generator=gen, dtype=dtype)  # noqa: E731
    lo, hi = (torch.tensor(x, dtype=dtype) for x in (info.q_lo, info.q_hi))
    q = lo + torch.rand(n, len(lo), generator=gen, dtype=dtype) * (hi - lo)
    for c, cone in zip(info.indep_balls, info.ball_cones):
        axis = rn(n, 3)
        axis = axis / axis.norm(dim=-1, keepdim=True)
        angle = float(cone) * torch.rand(n, 1, generator=gen, dtype=dtype)
        q[:, c : c + 4] = mt.rotvec_to_quat(torch, angle * axis)
    R = quat_to_mat(rn(n, 4))
    return rn(n, 3), R, rn(n, 3), rn(n, 3), q, rn(n, len(info.indep_dadr))


def test_kinematics_match_mujoco(body: tuple[str, Any]) -> None:
    import mujoco
    import numpy as np

    from myosuite.physics.joint_coupling import project_joint_couplings

    name, m = body
    kin = _kin(name, m, torch.float64)
    info = kin.info
    p, R, v, w, q, qd = S = _random_state(info, 200, torch.float64)
    P, Rb, V, W = kin.forward(*S, all_bodies=True)
    fq, fqd = kin.full_joint_state(q, qd)
    root = (R @ kin.R_off.T).numpy()
    d = mujoco.MjData(m)
    ids = [m.body(b).id for b in kin.body_names]
    for k in range(200):
        d.qpos[:], d.qvel[:] = m.qpos0, 0.0
        d.qpos[:3] = p[k]
        mujoco.mju_mat2Quat(d.qpos[3:7], root[k].ravel())
        d.qvel[:3], d.qvel[3:6] = v[k], root[k].T @ w[k].numpy()
        d.qpos[info.indep_qadr], d.qvel[info.indep_dadr] = q[k], qd[k]
        project_joint_couplings(info.couplings, d.qpos, d.qvel)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_comVel(m, d)
        np.testing.assert_allclose(P[k], d.xpos[ids], atol=1e-10)
        np.testing.assert_allclose(Rb[k], d.xmat[ids].reshape(-1, 3, 3), atol=1e-10)
        vel = np.empty(6)
        for i, b in enumerate(ids):
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, b, vel, 0)
            np.testing.assert_allclose(W[k, i], vel[:3], atol=1e-9)
            np.testing.assert_allclose(V[k, i], vel[3:], atol=1e-9)
        np.testing.assert_allclose(fq[k], d.qpos[info.joint_qadr], atol=1e-12)
        np.testing.assert_allclose(fqd[k], d.qvel[info.joint_dadr], atol=1e-12)


def test_world_model_steps_like_mujoco(body: tuple[str, Any]) -> None:
    """Zero network output drifts like the physics substeps at constant velocity; integrate inverts targets."""
    import mujoco

    from myosuite.terms import mimic_track as mt
    from supermimic.networks import WorldModel

    _, m = body
    from myosuite.envs.myo.tasks.mimic.tracking.models import ModelInfo

    info = ModelInfo(m)
    S = _random_state(info, 20, torch.float64)
    wm = WorldModel(
        S[4].shape[1],
        m.nu,
        4,
        hidden=(8,),
        structured=True,
        dt=0.02,
        substeps=10,
        balls=info.indep_balls,
    ).double()
    assert wm.inputs(S, *torch.zeros(2, 20, m.nu).double()).shape[-1] == wm.in_dim
    out = wm.integrate(S, torch.zeros(20, wm.out_dim, dtype=torch.float64))
    for k in range(20):
        qpos, qvel = m.qpos0.copy(), torch.zeros(m.nv, dtype=torch.float64).numpy()
        qpos[info.indep_qadr], qvel[info.indep_dadr] = S[4][k], S[5][k]
        for _ in range(10):
            mujoco.mj_integratePos(m, qpos, qvel, 0.002)
        torch.testing.assert_close(
            out[4][k], torch.as_tensor(qpos[info.indep_qadr]), atol=1e-9, rtol=0
        )
    S1 = tuple(x.roll(1, 0) for x in S)
    hat = wm.integrate(S, wm.targets(S, S1))
    assert (
        float(mt.joint_difference(torch, hat[4], S1[4], info.indep_balls).abs().max())
        < 1e-9
    )
    torch.testing.assert_close(hat[5], S1[5])


def test_mirror(body: tuple[str, Any]) -> None:
    """The maps hold on random poses (validated at construction, 1 cm / 0.02), are involutions and swap the sides."""
    from myosuite.envs.myo.tasks.mimic.tracking.models import model_cfg
    from supermimic.mirror import Mirror, partner_name

    name, m = body
    kin = _kin(name, m, torch.float32)
    mr = Mirror(kin, None, model_cfg(name).foot_bodies, "cpu")
    info = kin.info
    assert mr.residuals["positions"] < 3e-3, mr.residuals
    first = {m.joint(j).name: info.indep_first[j] for j in info.indep_ids}
    for joint, (c, v) in first.items():
        c1, v1 = first[partner_name(joint)]
        assert (int(mr.j_src[c]), int(mr.v_src[v])) == (c1, v1), joint
    S = _random_state(info, 8, torch.float32)
    for a, b in zip(mr.body(mr.body(S)), S, strict=True):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
    q = torch.tensor(m.qpos0[info.indep_qadr], dtype=torch.float32)
    torch.testing.assert_close(mr.joints(q), q)
    x = torch.randn(8, info.num_muscles)
    torch.testing.assert_close(mr.muscles(mr.muscles(x)), x, atol=0, rtol=0)
