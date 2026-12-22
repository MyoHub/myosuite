# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache License, Version 2.0 found in the
# LICENSE file in the root directory of this source tree.
"""Unit tests for metadata-driven untracked-joint masking and relaxed hand resets."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics.retarget import (
    REFIT_META_KEY,
    Landmark,
    LandmarkMap,
    hand_subtree_joint_ids,
    untracked_hand_joints,
)
from myosuite.envs.myo.tasks.mimic.tracking.models import (
    ModelInfo,
    passive_hand_rest_angles,
)
from myosuite.envs.myo.tasks.mimic.tracking.motion import build_motion_lib
from myosuite.terms import mimic_track as mt

pytestmark = pytest.mark.tier1

_MINI_XML = """
<mujoco model="mini_hand_mimic">
  <compiler angle="radian"/>
  <option timestep="0.002"/>
  <worldbody>
    <body name="root" pos="0 0 1">
      <freejoint name="root"/>
      <geom type="sphere" size="0.05" mass="5.0"/>
      <body name="pelvis" pos="0 0 0">
        <geom type="sphere" size="0.03" mass="1.0"/>
        <body name="thigh_r" pos="0 -0.1 -0.1">
          <joint name="hip_flexion_r" type="hinge" axis="0 1 0" range="-1.5 1.5" damping="0.1"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.03" mass="1.0"/>
        </body>
        <body name="forearm_r" pos="0 0.2 0.1">
          <joint name="elbow_flexion_r" type="hinge" axis="0 1 0" range="0 2.2" damping="0.1"/>
          <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.025" mass="0.8"/>
          <body name="lunate_r" pos="0.2 0 0">
            <joint name="flexion_r" type="hinge" axis="0 1 0" range="-1.2 1.2" damping="0.1"/>
            <geom type="sphere" size="0.015" mass="0.05"/>
            <body name="proxph2_r" pos="0.04 0 0">
              <joint name="digit_alpha_r" type="hinge" axis="0 1 0" range="-0.5 1.5"
                     stiffness="2.0" springref="0.40" damping="0.3"/>
              <geom type="capsule" fromto="0 0 0 0.04 0 0" size="0.008" mass="0.03"/>
              <body name="midph2_r" pos="0.04 0 0">
                <joint name="digit_beta_r" type="hinge" axis="0 1 0" range="0 1.6"
                       stiffness="2.0" springref="0.30" damping="0.3"/>
                <geom type="capsule" fromto="0 0 0 0.03 0 0" size="0.007" mass="0.02"/>
              </body>
            </body>
            <body name="thumb_prox_r" pos="0.02 0.03 0">
              <joint name="digit_thumb_r" type="hinge" axis="0 1 0" range="-0.8 0.4"
                     stiffness="2.0" springref="-0.20" damping="0.3"/>
              <geom type="capsule" fromto="0 0 0 0.03 0 0" size="0.009" mass="0.02"/>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <tendon>
    <fixed name="t_hip"><joint joint="hip_flexion_r" coef="1"/></fixed>
  </tendon>
  <actuator>
    <muscle name="m_hip" tendon="t_hip" force="100"/>
  </actuator>
</mujoco>
"""


def _write_clip(
    path: Path,
    m: mujoco.MjModel,
    *,
    animate_hands: bool,
    untracked_joints: list[str] | None = None,
) -> None:
    fps = 50.0
    t = np.arange(26) / fps
    qpos = np.tile(m.qpos0, (len(t), 1))
    qpos[:, 0] = 0.5 * t
    info = ModelInfo(m)
    hand_jids = set(hand_subtree_joint_ids(m))
    for j in info.indep_ids:
        adr = m.jnt_qposadr[j]
        if j in hand_jids:
            if animate_hands:
                qpos[:, adr] = 0.25 * np.sin(2 * np.pi * t) + 0.15
            else:
                qpos[:, adr] = 0.0
        else:
            qpos[:, adr] = 0.4 * np.sin(2 * np.pi * t) + 0.3
    names = np.array([m.joint(j).name for j in range(m.njnt)])
    meta: dict[str, object] = {"source": "unit_test"}
    if untracked_joints is not None:
        meta["untracked_joints"] = untracked_joints
    np.savez(
        path,
        qpos=qpos,
        joint_names=names,
        jnt_type=m.jnt_type,
        frequency=fps,
        **{REFIT_META_KEY: np.array(json.dumps(meta))},
    )


def _state_from_ref(
    ref: mt.TrackRef, untrack_vcols: tuple[int, ...] | None
) -> mt.TrackState:
    return mt.TrackState(
        root_pos=ref.root_pos.copy(),
        root_quat=mt.mat_to_quat(np, ref.root_rot),
        root_qvel=ref.root_qvel.copy(),
        joint_pos=ref.joint_pos.copy(),
        joint_vel=ref.joint_vel.copy(),
        body_pos=np.zeros((2, 3), dtype=np.float32),
        body_rot=np.broadcast_to(np.eye(3, dtype=np.float32), (2, 3, 3)).copy(),
        body_lin_vel=np.zeros((2, 3), dtype=np.float32),
        body_ang_vel=np.zeros((2, 3), dtype=np.float32),
        act=np.zeros((1,), dtype=np.float32),
        excitation=np.zeros((1,), dtype=np.float32),
        touch=np.zeros((4,), dtype=np.float32),
        untrack_vcols=untrack_vcols,
    )


def test_body_tree_hand_discovery_without_name_prefixes() -> None:
    """Hand joints come from the compiled lunate/hand body subtree, not name prefixes."""
    m = mujoco.MjModel.from_xml_string(_MINI_XML)
    discovered = [m.joint(j).name for j in hand_subtree_joint_ids(m)]
    assert discovered == ["digit_alpha_r", "digit_beta_r", "digit_thumb_r"]
    assert "flexion_r" not in discovered
    assert "elbow_flexion_r" not in discovered

    body_only_map = LandmarkMap(
        name="body_only",
        version="1",
        landmarks=(
            Landmark(source="pelvis", body="pelvis", pos=(0.0, 0.0, 0.0)),
            Landmark(source="wrist_r", body="lunate_r", pos=(0.0, 0.0, 0.0)),
        ),
    )
    assert untracked_hand_joints(m, body_only_map) == discovered

    with_hand_map = LandmarkMap(
        name="with_hand",
        version="1",
        landmarks=(
            *body_only_map.landmarks,
            Landmark(source="finger_r", body="proxph2_r", pos=(0.0, 0.0, 0.0)),
        ),
    )
    assert untracked_hand_joints(m, with_hand_map) == []


def test_legacy_clip_without_untracked_metadata_is_bit_identical(
    tmp_path: Path,
) -> None:
    """Clips without refit_meta['untracked_joints'] are never masked, even if fingers are still."""
    m = mujoco.MjModel.from_xml_string(_MINI_XML)
    info = ModelInfo(m)
    clip = tmp_path / "still_fingers_legacy.npz"
    _write_clip(clip, m, animate_hands=False, untracked_joints=None)

    lib = build_motion_lib(
        [str(clip)], m, ("pelvis", "forearm_r"), dt=0.02, workers=1, cache_dir=""
    )

    assert lib.untrack_vcols == ()
    for col in info.hand_vcols:
        qadr = info.joint_qadr[col]
        np.testing.assert_array_equal(lib.frames["reset_qpos"][:, qadr], 0.0)

    ref = lib.ref(5)
    s = _state_from_ref(ref, None)
    s.joint_pos[info.hand_vcols[0]] += 0.6
    assert mt.reward(np, s, mt.features(np, s), ref, "qpos", 5.0) < 0.9


def test_explicit_untracked_hand_metadata_masked_and_relaxed_reset(
    tmp_path: Path,
) -> None:
    """Declared refit_meta['untracked_joints'] masks reward, relaxes hand reset, and caches."""
    m = mujoco.MjModel.from_xml_string(_MINI_XML)
    info = ModelInfo(m)
    hand_names = [m.joint(j).name for j in hand_subtree_joint_ids(m)]
    clip = tmp_path / "body_only.npz"
    _write_clip(clip, m, animate_hands=False, untracked_joints=hand_names)

    cache_dir = tmp_path / "cache"
    lib = build_motion_lib(
        [str(clip)], m, ("pelvis", "forearm_r"), dt=0.02, workers=1, cache_dir=cache_dir
    )
    assert lib.untrack_vcols == info.hand_vcols
    assert len(info.hand_vcols) == 3

    # Verify disk cache round-trip preserves untrack_vcols and relaxed reset_qpos.
    lib_cached = build_motion_lib(
        [str(clip)], m, ("pelvis", "forearm_r"), dt=0.02, workers=1, cache_dir=cache_dir
    )
    assert lib_cached.untrack_vcols == lib.untrack_vcols

    rest = passive_hand_rest_angles(m)
    assert rest["digit_alpha_r"] > 0.25
    assert rest["digit_beta_r"] > 0.15
    assert rest["digit_thumb_r"] < -0.10

    for col in info.hand_vcols:
        name = info.joint_names[col]
        qadr, dadr = info.joint_qadr[col], info.joint_dadr[col]
        np.testing.assert_allclose(
            lib.frames["reset_qpos"][:, qadr], rest[name], atol=1e-5
        )
        np.testing.assert_allclose(lib.frames["reset_qvel"][:, dadr], 0.0, atol=1e-6)
        np.testing.assert_array_equal(
            lib_cached.frames["reset_qpos"][:, qadr], lib.frames["reset_qpos"][:, qadr]
        )

    ref = lib.ref(5)
    s_clean = _state_from_ref(ref, lib.untrack_vcols)
    s_hand_perturbed = _state_from_ref(ref, lib.untrack_vcols)
    for col in info.hand_vcols:
        s_hand_perturbed.joint_pos[col] += 0.7
        s_hand_perturbed.joint_vel[col] -= 2.5

    f_clean = mt.features(np, s_clean)
    f_hand = mt.features(np, s_hand_perturbed)
    assert mt.reward(np, s_clean, f_clean, ref, "qpos", 5.0) == pytest.approx(1.0)
    assert mt.reward(np, s_hand_perturbed, f_hand, ref, "qpos", 5.0) == pytest.approx(1.0)
    assert mt.reward(np, s_hand_perturbed, f_hand, ref, "qvel", 0.5) == pytest.approx(1.0)

    s_hip_perturbed = _state_from_ref(ref, lib.untrack_vcols)
    hip_col = info.joint_names.index("hip_flexion_r")
    s_hip_perturbed.joint_pos[hip_col] += 0.5
    assert (
        mt.reward(np, s_hip_perturbed, mt.features(np, s_hip_perturbed), ref, "qpos", 5.0)
        < 0.9
    )


def test_explicit_non_hand_untracked_joint_does_not_alter_hand_reset(
    tmp_path: Path,
) -> None:
    """Non-hand untracked joints mask reward without triggering hand passive reset."""
    m = mujoco.MjModel.from_xml_string(_MINI_XML)
    info = ModelInfo(m)
    clip = tmp_path / "explicit_meta.npz"
    _write_clip(clip, m, animate_hands=True, untracked_joints=["elbow_flexion_r"])

    lib = build_motion_lib(
        [str(clip)], m, ("pelvis", "forearm_r"), dt=0.02, workers=1, cache_dir=""
    )

    elbow_col = info.joint_names.index("elbow_flexion_r")
    assert lib.untrack_vcols == (elbow_col,)
    hand_col = info.hand_vcols[0]
    np.testing.assert_allclose(
        lib.frames["reset_qpos"][:, info.joint_qadr[hand_col]],
        lib.frames["joint_pos"][:, hand_col],
        atol=1e-5,
    )


def test_untrack_vcols_torch_differentiable(tmp_path: Path) -> None:
    """qpos and qvel rewards with untrack_vcols have finite torch gradients."""
    torch = pytest.importorskip("torch")
    m = mujoco.MjModel.from_xml_string(_MINI_XML)
    hand_names = [m.joint(j).name for j in hand_subtree_joint_ids(m)]
    clip = tmp_path / "body_only.npz"
    _write_clip(clip, m, animate_hands=False, untracked_joints=hand_names)
    lib = build_motion_lib(
        [str(clip)], m, ("pelvis", "forearm_r"), dt=0.02, workers=1, cache_dir=""
    )
    ref_np = lib.ref(5)
    s_np = _state_from_ref(ref_np, lib.untrack_vcols)
    s_t = mt.TrackState(
        root_pos=torch.tensor(s_np.root_pos, dtype=torch.float64, requires_grad=True),
        root_quat=torch.tensor(s_np.root_quat, dtype=torch.float64, requires_grad=True),
        root_qvel=torch.tensor(s_np.root_qvel, dtype=torch.float64, requires_grad=True),
        joint_pos=torch.tensor(s_np.joint_pos, dtype=torch.float64, requires_grad=True),
        joint_vel=torch.tensor(s_np.joint_vel, dtype=torch.float64, requires_grad=True),
        body_pos=torch.tensor(s_np.body_pos, dtype=torch.float64),
        body_rot=torch.tensor(s_np.body_rot, dtype=torch.float64),
        body_lin_vel=torch.tensor(s_np.body_lin_vel, dtype=torch.float64),
        body_ang_vel=torch.tensor(s_np.body_ang_vel, dtype=torch.float64),
        act=torch.tensor(s_np.act, dtype=torch.float64),
        excitation=torch.tensor(s_np.excitation, dtype=torch.float64),
        touch=torch.tensor(s_np.touch, dtype=torch.float64),
        untrack_vcols=lib.untrack_vcols,
    )
    ref_t = mt.TrackRef(
        **{k: torch.tensor(v, dtype=torch.float64) for k, v in vars(ref_np).items()}
    )
    feats_t = mt.features(torch, s_t)
    loss = mt.reward(torch, s_t, feats_t, ref_t, "qpos", 5.0) + mt.reward(
        torch, s_t, feats_t, ref_t, "qvel", 0.5
    )
    loss.backward()
    assert torch.isfinite(s_t.joint_pos.grad).all()
    assert torch.isfinite(s_t.joint_vel.grad).all()
    for col in lib.untrack_vcols:
        assert float(s_t.joint_pos.grad[col]) == 0.0
        assert float(s_t.joint_vel.grad[col]) == 0.0
