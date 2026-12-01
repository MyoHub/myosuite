# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""CPU-only validation of the walk_env_reward reference reward.

This test checks that the backend-agnostic reference implementation in
``myosuite.terms.base_reward.walk_env_reward`` matches ``LegWalkEnvV0``
(``myoLegWalk-v0``) when ``task_state`` is built from the same ``obs_dict`` and
``qpos`` the env passes into the term.
"""

from __future__ import annotations

import numpy as np
import pytest
from myosuite import make_env


pytestmark = pytest.mark.tier2


@pytest.mark.parametrize("steps", [5])
def test_walk_reference_reward_matches_cpu(steps: int) -> None:
    """Compare LegWalkEnvV0 reward vs walk_env_reward on CPU."""

    import myosuite  # noqa: F401

    from myosuite.envs.tasks.leg.walk.env import LegWalkEnvV0
    from myosuite.terms.base_reward import walk_env_reward
    from myosuite.envs.gymnasium_env import CpuEnvAccessor

    seed = 0
    rng = np.random.default_rng(seed)

    env = make_env("myoLegWalk-v0", reset_type="init")
    obs, info = env.reset(seed=seed)
    del obs, info

    impl: LegWalkEnvV0 = env.unwrapped  # type: ignore[assignment]
    model = impl.model
    data = impl.data

    def _qadr(name: str) -> int:
        jnt_id = model.joint(name).id
        return int(model.jnt_qposadr[jnt_id])

    hip_angle_indices = (
        _qadr("hip_adduction_l"),
        _qadr("hip_adduction_r"),
        _qadr("hip_rotation_l"),
        _qadr("hip_rotation_r"),
    )

    hip_flex_indices = (
        _qadr("hip_flexion_l"),
        _qadr("hip_flexion_r"),
    )

    # Same default as LegWalkEnvV0.get_reward_dict (keyframe 0 root orientation).
    target_rot = (
        impl.target_rot.copy()
        if impl.target_rot is not None
        else model.key_qpos[0][3:7].copy()
    )

    act_dim = env.action_space.shape[0]

    for _ in range(steps):
        action = rng.uniform(low=-1.0, high=1.0, size=(act_dim,)).astype(np.float32)
        obs, rwd, terminated, truncated, info = env.step(action)
        del obs, rwd, terminated, truncated

        rwd_cpu = info["rwd_dict"]
        obs_dict = info["obs_dict"]

        accessor = CpuEnvAccessor(model, data, ctrl_dt=impl.dt)
        task_state = {
            "qpos": data.qpos.copy(),
            "height": float(np.asarray(obs_dict["height"][0]).item()),
            "com_vel": np.asarray(obs_dict["com_vel"][0]),
            "phase_var": obs_dict["phase_var"],
            "feet_rel_positions": obs_dict["feet_rel_positions"],
            "act": obs_dict["act"],
            "joint_limits": impl._indep_joint_limits,
        }

        ref = walk_env_reward(
            accessor,
            task_state,
            hip_flex_indices=hip_flex_indices,
            hip_angle_indices=hip_angle_indices,
            target_rot=target_rot,
            target_vel=(impl.target_x_vel, impl.target_y_vel),
            min_height=impl.min_height,
            max_rot=impl.max_rot,
            subtalar_indices=impl._subtalar_indices,
            ankle_indices=impl._ankle_indices,
            mtp_indices=impl._mtp_indices,
        )

        atol_per_key = {
            "vel_reward": 1e-7,
            "done": 1e-7,
            "ref_rot": 1e-7,
            "joint_angle_rew": 1e-7,
            "cyclic_hip": 1e-7,
            "joint_discomfort": 1e-7,
            "posture_discomfort": 1e-7,
            "gait_asymmetry": 1e-7,
            "muscle_effort": 1e-7,
            "act_mag": 1e-7,
            "dense": 1e-7,
        }

        for key in (
            "vel_reward",
            "done",
            "ref_rot",
            "joint_angle_rew",
            "cyclic_hip",
            "joint_discomfort",
            "posture_discomfort",
            "gait_asymmetry",
            "muscle_effort",
            "act_mag",
        ):
            cpu_val = float(rwd_cpu[key])
            ref_val = float(ref[key])
            assert np.allclose(
                ref_val,
                cpu_val,
                atol=atol_per_key[key],
            ), f"{key} mismatch: cpu={cpu_val}, ref={ref_val}"

        dense_cpu = float(rwd_cpu["dense"])
        dense_ref = float(ref["dense"])
        assert np.allclose(
            dense_ref,
            dense_cpu,
            atol=atol_per_key["dense"],
        ), f"dense mismatch: cpu={dense_cpu}, ref={dense_ref}"

    env.close()


@pytest.mark.tier1
def test_reusable_locomotion_discomfort_and_symmetry_terms() -> None:
    """Verify standalone locomotion discomfort, symmetry, and scooter-rejection behavior."""
    import mujoco
    from myosuite.envs.tasks.leg.walk.env import LegWalkEnvV0
    from myosuite.terms.base_reward import (
        WALK_MAX_SOLVED_DISCOMFORT,
        bilateral_stride_asymmetry,
        joint_limit_discomfort,
        locomotion_posture_discomfort,
        muscle_effort,
    )

    # 1. Stance knee extension at 0 deg (whether lower stop [0, 2.0] or upper stop [-2.5, 0])
    #    is pain-free; hyperextension past 0 hurts.
    lo = np.array([0.0, -0.5])
    hi = np.array([2.0, 2.0])
    lim = np.array([True, True])
    qpos_stance = np.array([0.0, 0.2])
    assert float(joint_limit_discomfort(np, qpos_stance, lo, hi, lim)) == pytest.approx(
        0.0, abs=1e-9
    )
    assert float(
        joint_limit_discomfort(
            np, np.array([0.0]), np.array([-2.531]), np.array([0.0]), np.array([True])
        )
    ) == pytest.approx(0.0, abs=1e-9)
    qpos_hyper = np.array([-0.15, 0.2])
    assert float(joint_limit_discomfort(np, qpos_hyper, lo, hi, lim)) > 1.5
    assert (
        float(
            joint_limit_discomfort(
                np,
                np.array([0.15]),
                np.array([-2.531]),
                np.array([0.0]),
                np.array([True]),
            )
        )
        > 2.0
    )

    # 2. Posture discomfort captures frontal/transverse rotation, equinus, and positive MTP toe curl,
    #    while normal push-off MTP dorsiflexion (negative qpos) is not penalized.
    qpos_foot_curl = np.array([0.0, -0.65, -0.75, 0.35, 0.50])
    p_cost = float(
        locomotion_posture_discomfort(
            np,
            qpos_foot_curl,
            posture_indices=(0, 1, 3),
            ankle_indices=(2,),
            mtp_indices=(4,),
        )
    )
    assert p_cost > 0.45
    qpos_pushoff = np.array([0.0, 0.0, 0.0, 0.0, -0.40])
    assert float(
        locomotion_posture_discomfort(np, qpos_pushoff, mtp_indices=(4,))
    ) == pytest.approx(0.0, abs=1e-9)
    assert (
        float(
            locomotion_posture_discomfort(
                np, qpos_pushoff, mtp_indices=(4,), mtp_curl_sign=-1.0
            )
        )
        > 0.09
    )

    # 3. Bilateral stride asymmetry uses cos(2*pi*(phase - phase_lag)) and supports -y / +x axes.
    feet_scooter_neg_y = np.array(
        [[0.0, 0.35, 0.0], [0.0, -0.20, 0.0]]
    )  # R always ahead (-y)
    assert (
        float(
            bilateral_stride_asymmetry(
                np,
                feet_scooter_neg_y,
                np.array([0.50]),
                forward_axis=1,
                forward_sign=-1.0,
            )
        )
        > 0.3
    )
    feet_alt_pos_x = np.array([[0.25, 0.0, 0.0], [-0.15, 0.0, 0.0]])  # L ahead along +x
    assert float(
        bilateral_stride_asymmetry(
            np, feet_alt_pos_x, np.array([0.50]), forward_axis=0, forward_sign=1.0
        )
    ) == pytest.approx(0.0, abs=1e-9)
    # Multi-dim batch shape (4, 1, 6) with matching (4, 1) phase preserves (4, 1) shape.
    batched_asym = bilateral_stride_asymmetry(
        np, np.zeros((4, 1, 6)), np.full((4, 1), 0.5)
    )
    assert batched_asym.shape == (4, 1)

    # 4. Muscle effort is actuator-count-invariant mean(act^2) and preserves batch shape on na=0.
    assert float(muscle_effort(np, np.full((80,), 0.5))) == pytest.approx(0.25)
    assert float(muscle_effort(np, np.full((354,), 0.5))) == pytest.approx(0.25)
    zero_act_effort = muscle_effort(np, np.zeros((3, 0)))
    assert zero_act_effort.shape == (3,) and np.all(zero_act_effort == 0.0)

    # 5. Pathological trailing-leg equinovarus + curled-toe scooter pose at 1.2 m/s is net-negative and not on_target,
    #    full-body upper-limb DOFs are excluded from the leg discomfort mask (no dilution),
    #    +z MTP axis sign and zero/non-forward target_vel are respected in walk_env_reward.
    from myosuite.envs.gymnasium_env import CpuEnvAccessor
    from myosuite.envs.tasks.leg.walk.env import (
        mask_discomfort_limits,
        sagittal_flexion_sign,
    )
    from myosuite.terms.base_reward import walk_env_reward

    assert sagittal_flexion_sign(-0.814) == 1.0  # myolegs -z MTP axis
    assert sagittal_flexion_sign(1.0) == -1.0  # +z MTP/ankle axis

    fullbody_lim = np.ones(100, dtype=bool)
    _, _, masked_fb = mask_discomfort_limits(
        np.zeros(100), np.ones(100), fullbody_lim, tuple(range(7, 21))
    )
    assert fullbody_lim.all()  # input mask is not mutated
    assert int(np.sum(masked_fb)) == 14

    env = make_env("myoLegWalk-v0", reset_type="init")
    env.reset(seed=0)
    impl: LegWalkEnvV0 = env.unwrapped  # type: ignore[assignment]
    m, d = impl.model, impl.data
    assert int(np.sum(impl._indep_joint_limits[2])) == 14  # coupled knee DOFs excluded

    def _set_deg(jname: str, deg: float) -> None:
        d.qpos[m.jnt_qposadr[m.joint(jname).id]] = np.deg2rad(deg)

    _set_deg("hip_flexion_l", -30.3)
    _set_deg("hip_rotation_l", -37.2)
    _set_deg("ankle_angle_l", -43.7)
    _set_deg("subtalar_angle_l", 23.9)
    _set_deg("mtp_angle_l", 32.0)
    _set_deg("hip_flexion_r", 25.0)
    d.qvel[:] = 0.0
    d.qvel[1] = -1.2  # 1.2 m/s forward along -y
    impl.steps = int(0.625 * impl.hip_period)  # phase=0.625 peaks left-foot-lead gate
    impl._project_joint_couplings()
    mujoco.mj_forward(m, d)
    obs_dict = impl._get_obs_dict(impl._accessor)
    rwd_dict = impl.get_reward_dict(obs_dict)
    assert rwd_dict["joint_discomfort"] > WALK_MAX_SOLVED_DISCOMFORT
    assert rwd_dict["posture_discomfort"] > 0.25
    assert rwd_dict["gait_asymmetry"] > 0.20
    assert rwd_dict["dense"] < 0.0
    assert rwd_dict["on_target"] is False

    # Verify +z MTP sign & target_vel=(0, 0) zero stride penalty at walk_env_reward level.
    q_plus_z = m.key_qpos[0].copy()
    q_plus_z[list(impl._hip_angle_indices)] = 0.0
    mtp_l_adr, mtp_r_adr = impl._mtp_indices
    q_plus_z[mtp_l_adr] = 0.50  # push-off dorsiflexion under +z MTP axis
    q_plus_z[mtp_r_adr] = 0.50
    acc_cpu = CpuEnvAccessor(m, d, ctrl_dt=impl.dt)
    r_pushoff = walk_env_reward(
        acc_cpu,
        {
            "qpos": q_plus_z,
            "height": 1.0,
            "com_vel": np.zeros(2),
            "phase_var": np.array([0.125]),
            "feet_rel_positions": np.zeros((2, 3)),
            "joint_limits": (np.zeros(m.nq), np.ones(m.nq), np.zeros(m.nq, dtype=bool)),
        },
        hip_flex_indices=impl._hip_flex_indices,
        hip_angle_indices=impl._hip_angle_indices,
        target_rot=m.key_qpos[0][3:7],
        target_vel=(0.0, 0.0),
        mtp_indices=impl._mtp_indices,
        mtp_curl_sign=(-1.0, -1.0),
    )
    assert float(r_pushoff["posture_discomfort"]) == pytest.approx(0.0, abs=1e-7)
    assert float(r_pushoff["gait_asymmetry"]) == pytest.approx(0.0, abs=1e-7)
    q_plus_z[mtp_l_adr] = -0.50  # curled toes under +z MTP axis
    r_curled = walk_env_reward(
        acc_cpu,
        {
            "qpos": q_plus_z,
            "height": 1.0,
            "com_vel": np.zeros(2),
            "phase_var": np.array([0.125]),
            "feet_rel_positions": np.zeros((2, 3)),
            "joint_limits": (np.zeros(m.nq), np.ones(m.nq), np.zeros(m.nq, dtype=bool)),
        },
        hip_flex_indices=impl._hip_flex_indices,
        hip_angle_indices=impl._hip_angle_indices,
        target_rot=m.key_qpos[0][3:7],
        target_vel=(0.0, 0.0),
        mtp_indices=impl._mtp_indices,
        mtp_curl_sign=(-1.0, -1.0),
    )
    assert float(r_curled["posture_discomfort"]) > 0.08
    env.close()

    # 6. Torch backend edge cases: device tensors, scalar float phase, and (B, 0) act.
    try:
        import torch
    except ImportError:
        return
    t_qpos = torch.tensor([[0.0, -0.15]], dtype=torch.float32)
    t_disc = joint_limit_discomfort(
        torch,
        t_qpos,
        torch.tensor([0.0, 0.0]),
        torch.tensor([2.0, 2.0]),
        torch.tensor([True, True]),
    )
    assert t_disc.shape == (1,) and float(t_disc[0]) > 1.5
    t_asym = bilateral_stride_asymmetry(
        torch, torch.zeros((2, 1, 6)), 0.5, forward_axis=1, forward_sign=-1.0
    )
    assert t_asym.shape == (2, 1)
    t_eff = muscle_effort(torch, torch.zeros((2, 0)))
    assert t_eff.shape == (2,) and float(t_eff.sum()) == 0.0
