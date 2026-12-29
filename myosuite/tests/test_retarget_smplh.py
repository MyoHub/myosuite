# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""AMASS SMPL+H clips onto myofullbody, from file to validated fit (``retarget_smplh``).

The SMPL+H body models and AMASS clips are licensed and not in the repo. A stick figure
with round-number bone lengths in the ``model.npz`` layout walks instead.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from myosuite.biomechanics import retarget as rt
from myosuite.biomechanics import retarget_smplh as rs
from myosuite.biomechanics.smplh import SMPLH_JOINTS, SMPLH_VERTICES
from myosuite.envs.myo.tasks.mimic.tracking.models import compiled_body

pytestmark = pytest.mark.tier2

Fit = Callable[..., tuple[np.ndarray, dict]]

PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
LEFT = {"Hip": (0.07, -0.09, 0.0), "Knee": (0.10, -0.47, 0.0), "Ankle": (0.09, -0.87, -0.03),
        "Foot": (0.11, -0.93, 0.09), "Collar": (0.08, 0.41, -0.02),
        "Shoulder": (0.18, 0.44, -0.03), "Elbow": (0.44, 0.43, -0.05),
        "Wrist": (0.69, 0.44, -0.05)}  # fmt: skip
MID = {"Pelvis": (0, 0, 0), "Spine1": (0, 0.11, -0.02), "Spine2": (0, 0.24, 0),
       "Spine3": (0, 0.29, 0.02), "Neck": (0, 0.5, -0.03), "Head": (0, 0.57, 0.03)}  # fmt: skip
SIZE = 0.85  # a short subject, so that a missing scale factor shows
FPS = 100.0
SOLE = {"Heel": (0.09, -0.95, -0.08), "BigToe": (0.09, -0.95, 0.17), "SmallToe": (0.16, -0.95, 0.13)}  # fmt: skip


def _side(table: dict[str, tuple[float, ...]], name: str) -> np.ndarray:
    side, part = name.split("_")
    return np.array(table[part]) * (1 if side == "L" else -1, 1, 1)


@pytest.fixture(scope="module")
def body_models(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A stick figure (y up, facing +z) whose vertex ``j`` is joint ``j``."""
    V, J = max(SMPLH_VERTICES.values()) + 1, len(SMPLH_JOINTS)
    verts, weights = np.zeros((V, 3), np.float32), np.zeros((V, J), np.float32)
    for j, n in enumerate(SMPLH_JOINTS):
        verts[j] = MID[n] if n in MID else _side(LEFT, n)
    for n, v in SMPLH_VERTICES.items():
        verts[v] = _side(SOLE, n)
        weights[
            v, SMPLH_JOINTS.index(f"{n[0]}_{'Ankle' if 'Heel' in n else 'Foot'}")
        ] = 1
    verts *= SIZE
    root = tmp_path_factory.mktemp("smplh")
    (root / "neutral").mkdir()
    np.savez_compressed(
        root / "neutral" / "model.npz", v_template=verts, weights=weights,
        shapedirs=np.zeros((V, 3, 16), np.float16),
        posedirs=np.zeros((V, 3, 9 * (J - 1)), np.float16),
        J_regressor=np.eye(J, V, dtype=np.float32),
        kintree_table=np.stack([np.array(PARENTS) % 2**32, np.arange(J)]),
    )  # fmt: skip
    return root


def _walk(path: Path, frames: int = 40, yaw: float = 0.0, lean: float = 0.0,
          shift: tuple[float, float, float] = (0, 0, 0), keep: slice = slice(None)) -> Path:  # fmt: skip
    """A walk at SIZE m/s with a 1 s stride, tilted by *lean*, turned by *yaw*, moved by *shift*."""
    t = np.arange(frames) / FPS
    pose = np.zeros((frames, len(SMPLH_JOINTS), 3))
    swing = np.sin(2 * np.pi * t)
    for side, s in (("L", 1), ("R", -1)):
        j = {
            k: SMPLH_JOINTS.index(f"{side}_{k}")
            for k in ("Hip", "Knee", "Shoulder", "Elbow")
        }
        pose[:, j["Hip"], 0] = -0.1 - 0.35 * s * swing
        pose[:, j["Knee"], 0] = 0.3 + 0.25 * s * np.cos(2 * np.pi * t)
        pose[:, j["Shoulder"], 2] = -1.2 * s
        pose[:, j["Elbow"], 1] = -0.4 * s
    turn = Rotation.from_euler("z", yaw)
    pose[:, 0] = (turn * Rotation.from_euler("x", np.pi / 2 + lean)).as_rotvec()
    trans = SIZE * np.stack([0 * t, -t, 0 * t + 0.92], 1)
    np.savez(path, poses=pose.reshape(frames, -1)[keep], betas=np.zeros(16),
             trans=(turn.apply(trans) + shift)[keep], gender="neutral", mocap_framerate=FPS)  # fmt: skip
    return path


def _bend(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    u, v = b - a, c - b
    return float(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v)))


@pytest.fixture(scope="module")
def fit(body_models: Path) -> Fit:
    model = compiled_body("myofullbody")
    ready = {}

    def run(path: Path, trim: tuple[int, int] = (0, 0)) -> tuple[np.ndarray, dict]:
        if trim not in ready:
            src, lmap = rs.smplh_source(model, body_models, trim=trim)
            ready[trim] = src, lmap, rt.LandmarkIK(model, lmap)
        src, lmap, ik = ready[trim]
        qpos, freq, meta = rt.refit_clip(
            path, model, "myofullbody", "0", lmap, src, ik=ik
        )
        assert freq == FPS
        return qpos, meta

    return run


def test_walk_is_fitted_and_grounded(fit: Fit, tmp_path: Path) -> None:
    qpos, meta = fit(_walk(tmp_path / "walk_poses.npz"))
    metrics = meta["metrics"]
    assert metrics["flags"] == []
    assert metrics["landmark_rmse_mm"] < 25.0
    assert metrics["penetration_mm"] < 1e-6
    assert metrics["contact_float_mm_median"] < 5.0
    # the subject's path towards -y, scaled by the leg length
    speed = np.diff(qpos[10:-10, 1]).mean() * FPS
    assert speed == pytest.approx(-SIZE * meta["root_scale"], rel=0.03)
    model = compiled_body("myofullbody")
    assert np.ptp(qpos[:, model.joint("knee_angle_r").qposadr[0]]) > 0.2


def test_heading_and_position_only_move_the_root(
    fit: Fit, body_models: Path, tmp_path: Path
) -> None:
    clips = [_walk(tmp_path / "ref_poses.npz"),
             _walk(tmp_path / "turned_poses.npz", yaw=0.7, shift=(2.0, -1.0, 0.3))]  # fmt: skip
    turn = Rotation.from_euler("z", 0.7)
    model = compiled_body("myofullbody")
    source, lmap = rs.smplh_source(model, body_models)
    ref, turned = (source.targets(c, model, lmap).pos for c in clips)
    np.testing.assert_allclose(turned, ref @ turn.as_matrix().T, atol=1e-9)
    ref, turned = (fit(c)[0] for c in clips)
    np.testing.assert_allclose(turned[:, 7:], ref[:, 7:], atol=1e-6)
    np.testing.assert_allclose(turned[:, :3], turn.apply(ref[:, :3]), atol=1e-6)


def test_trim_equals_a_shorter_clip(fit: Fit, tmp_path: Path) -> None:
    trimmed, meta = fit(_walk(tmp_path / "full_poses.npz"), trim=(3, 5))
    cut, _ = fit(_walk(tmp_path / "cut_poses.npz", keep=slice(3, -5)))
    np.testing.assert_array_equal(trimmed, cut)
    assert (meta["trim"], meta["frames_source"]) == ([3, 5], 40)


def test_elbow_target_has_the_subjects_angle(body_models: Path, tmp_path: Path) -> None:
    model = compiled_body("myofullbody")
    source, lmap = rs.smplh_source(model, body_models)
    targets = source.targets(_walk(tmp_path / "walk_poses.npz"), model, lmap)
    assert lmap.posture[-1][0] == "elbow_flexion_r"
    data = mujoco.MjData(model)
    data.qpos[:] = source.calibration.qpos
    data.joint("elbow_flexion_r").qpos = targets.posture[20, -1]
    mujoco.mj_kinematics(model, data)
    arm = [data.body(b).xpos for b in ("humerus_r", "ulna_r", "lunate_r")]
    shoulder, elbow, wrist = (
        _side(LEFT, f"R_{n}") for n in ("Shoulder", "Elbow", "Wrist")
    )
    wrist = elbow + Rotation.from_euler("y", 0.4).apply(wrist - elbow)
    assert _bend(*arm) == pytest.approx(_bend(shoulder, elbow, wrist), abs=1e-3)


def test_start_pose_is_on_the_first_frames_pelvis(
    body_models: Path, tmp_path: Path
) -> None:
    model = compiled_body("myofullbody")
    source, lmap = rs.smplh_source(model, body_models)
    # with an upright pelvis the two root rotations commute, and their order would not matter
    clip = _walk(tmp_path / "walk_poses.npz", yaw=0.7, lean=0.3)
    targets = source.targets(clip, model, lmap)
    data = mujoco.MjData(model)
    data.qpos[:] = targets.seed
    mujoco.mj_kinematics(model, data)
    assert (lmap.landmarks[0].source, lmap.orientations[0].body) == ("Hips", "pelvis")
    hips = (data.body("femur_l").xpos + data.body("femur_r").xpos) / 2
    np.testing.assert_allclose(hips, targets.pos[0, 0], atol=1e-6)
    assert abs(data.body("pelvis").xquat @ targets.quat[0, 0]) == pytest.approx(1.0)
