# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Unit tests for dexterous hand frame calibration, presets, and SLSQP retargeting."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics.hand_retarget import (
    TIP_MANO_INDICES,
    DexHandRetargeter,
    hand_frame_from_sites,
    mano_to_wrist_rot,
    preset_for_model,
)
from myosuite.core.model_builder import ModelBuilder
from myosuite.physics.joint_coupling import JointCouplings, project_joint_couplings

pytestmark = pytest.mark.tier1


def _synthetic_mano_keypoints_from_hand(
    model: mujoco.MjModel, qpos: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    preset = preset_for_model(model)
    d = mujoco.MjData(model)
    d.qpos[:] = qpos
    project_joint_couplings(JointCouplings.from_model(model), d.qpos)
    mujoco.mj_kinematics(model, d)

    wid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, preset.wrist_body)
    p_w = d.xpos[wid].copy()
    r_w = d.xmat[wid].reshape(3, 3).copy()
    r_m2w = mano_to_wrist_rot(preset.wrist_up, preset.wrist_front, side=preset.side)

    kp = np.zeros((21, 3), dtype=np.float64)
    tips_world = np.stack(
        [
            d.site_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s)]
            for s in preset.tip_sites
        ],
        axis=0,
    )
    rel_robot_local = (tips_world - p_w[None, :]) @ r_w
    rel_mano_local = rel_robot_local @ r_m2w
    for k_idx, vec in zip(TIP_MANO_INDICES, rel_mano_local, strict=True):
        kp[k_idx] = vec
    return kp, tips_world


def test_frame_calibration_and_presets_on_hand_and_arm() -> None:
    hand_model, _ = ModelBuilder().attach_fragment("hand").build()
    arm_model, _ = ModelBuilder().attach_fragment("arm").build()

    p_hand = preset_for_model(hand_model)
    p_arm = preset_for_model(arm_model)
    assert p_hand.wrist_body == "lunate_r"
    assert p_arm.wrist_body == "lunate"

    up_h, front_h = hand_frame_from_sites(
        hand_model, "lunate_r", "MFtip_r", "THtip_r", "LFtip_r"
    )
    assert up_h[1] < -0.85
    assert front_h[2] < -0.85

    r_mat = mano_to_wrist_rot((0.0, -1.0, 0.0), (0.0, 0.0, -1.0), side="right")
    np.testing.assert_allclose(r_mat @ r_mat.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(r_mat) == pytest.approx(1.0)
    np.testing.assert_allclose(
        r_mat @ np.array([-1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]), atol=1e-12
    )
    np.testing.assert_allclose(
        r_mat @ np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0]), atol=1e-12
    )


@pytest.mark.parametrize("fragment", ["hand", "arm"])
@pytest.mark.parametrize("mode", ["position", "vector", "dexpilot"])
def test_dex_hand_retargeter_recovers_flexed_grasp(mode: str, fragment: str) -> None:
    model, _ = ModelBuilder().attach_fragment(fragment).build()
    joints = preset_for_model(model).finger_joints
    q_goal = model.qpos0.copy()
    for prefix, val in (
        ("cmc_flexion", 0.35),
        ("mp_flexion", 0.30),
        ("mcp2_flexion", 0.75),
        ("pm2_flexion", 0.70),
        ("mcp3_flexion", 0.65),
        ("pm3_flexion", 0.60),
    ):
        joint = next(name for name in joints if name.startswith(prefix))
        q_goal[model.joint(joint).qposadr] = val

    kp, tips_goal = _synthetic_mano_keypoints_from_hand(model, q_goal)
    _, tips_init = _synthetic_mano_keypoints_from_hand(model, model.qpos0)
    err_before = float(np.mean(np.linalg.norm(tips_init - tips_goal, axis=-1)))

    retargeter = DexHandRetargeter(model, mode=mode, norm_delta=1e-5, maxiter=50)
    q_sol = retargeter.retarget_keypoints(kp, wrist_rot=np.eye(3))
    _, tips_after = _synthetic_mano_keypoints_from_hand(model, q_sol)
    err_after = float(np.mean(np.linalg.norm(tips_after - tips_goal, axis=-1)))

    assert err_after < err_before * 0.25
    for qadr, (lo, hi) in zip(retargeter.qpos_adrs, retargeter.bounds, strict=True):
        assert lo - 1e-6 <= q_sol[qadr] <= hi + 1e-6


def test_jacobian_passes_through_chained_couplings() -> None:
    _, spec = ModelBuilder().attach_fragment("hand").build()
    # The middle finger flexes as one: md3 follows pm3, which follows mcp3.
    for dependent, master in (("md3", "pm3"), ("pm3", "mcp3")):
        coupling = spec.add_equality(
            type=mujoco.mjtEq.mjEQ_JOINT,
            objtype=mujoco.mjtObj.mjOBJ_JOINT,
            name1=f"{dependent}_flexion_r",
            name2=f"{master}_flexion_r",
        )
        # The length of `data` depends on the MuJoCo version.
        coupling.data[:5] = [0.1, 0.8, 0.2, 0.05, 0.02]
    ret = DexHandRetargeter(spec.compile(), mode="position", include_wrist=True)
    assert len(ret.couplings.dep_qpos) == 2
    base, x, h = ret.model.qpos0, ret._last_x + 0.3, 1e-6
    _, jac = ret._anchors_and_jacs(x, base)
    for k, step in enumerate(h * np.eye(len(x))):
        ahead, _ = ret._anchors_and_jacs(x + step, base)
        behind, _ = ret._anchors_and_jacs(x - step, base)
        np.testing.assert_allclose(jac[:, :, k], (ahead - behind) / (2 * h), atol=1e-8)


def test_dexpilot_pinch_hysteresis_and_reset() -> None:
    model, _ = ModelBuilder().attach_fragment("hand").build()
    ret = DexHandRetargeter(
        model, mode="dexpilot", project_dist=0.04, escape_dist=0.06, maxiter=15
    )
    kp_pinch = np.zeros((21, 3), dtype=np.float64)
    kp_pinch[4] = [-0.08, 0.0, 0.02]
    kp_pinch[8] = [-0.08, 0.0, 0.03]  # 1 cm from thumb (< project_dist)
    kp_pinch[12] = [-0.10, 0.0, 0.0]
    kp_pinch[16] = [-0.095, 0.0, -0.02]
    kp_pinch[20] = [-0.085, 0.0, -0.04]
    ret.retarget_keypoints(kp_pinch)
    assert bool(ret._projected.any())
    ret.reset()
    assert not bool(ret._projected.any())
