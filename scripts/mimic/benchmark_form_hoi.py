# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Fit myofullbody to FORM-HOI and score landmark and object proximity errors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from myosuite.biomechanics.retarget import (
    Landmark,
    LandmarkIK,
    LandmarkMap,
    RefitConfig,
)
from scipy.spatial.transform import Rotation


def decode_soma(folder: Path, layer: Any) -> np.ndarray:
    """Return ordered SOMA joint positions in metres in the original Y-up frame.

    Args:
        folder: Extracted FORM-HOI episode directory.
        layer: A SOMALayer in MHR mode with the 77-joint public rig.

    Returns:
        A (frames, 77, 3) array. The layer caches this episode's identity.
    """
    import torch

    with (
        np.load(folder / "soma_params.npz", allow_pickle=False) as src,
        torch.no_grad(),
    ):
        required = {
            "unit": "meters",
            "rotation_repr": "rotvec",
            "identity_model_type": "mhr",
            "absolute_pose": False,
            "keep_root": False,
        }
        for name, value in required.items():
            if src[name].item() != value:
                raise ValueError(f"Expected {name}={value} for {folder.name}")
        if tuple(src["joint_names"]) != tuple(layer.public_joint_names[1:]):
            raise ValueError("Unexpected SOMA joint order")
        for field in ("identity_coeffs", "scale_params"):
            if not np.allclose(src[field], src[field][:1]):
                raise ValueError(f"Time-varying {field} in {folder.name}")
        layer.prepare_identity(
            torch.from_numpy(src["identity_coeffs"][:1]),
            torch.from_numpy(src["scale_params"][:1]),
        )
        return (
            layer.pose(
                torch.from_numpy(src["poses"]),
                transl=torch.from_numpy(src["transl"]),
                apply_correctives=False,
                fk_only=True,
            )["joints"]
            .cpu()
            .numpy()
        )


def _mapping() -> LandmarkMap:
    body = {
        "Leg": "femur",
        "Shin": "tibia",
        "Foot": "talus",
        "ToeBase": "toes",
        "Arm": "humerus",
        "ForeArm": "ulna",
        "Hand": "lunate",
    }
    fingers = {
        "Thumb": "TH",
        "Index": "IF",
        "Middle": "MF",
        "Ring": "RF",
        "Pinky": "LF",
    }
    points = []
    for side, suffix in (("Left", "_l"), ("Right", "_r")):
        points.extend(Landmark(side + src, name + suffix) for src, name in body.items())
        points.extend(
            Landmark(side + "Hand" + finger + "End", "", name + "tip" + suffix)
            for finger, name in fingers.items()
        )
    return LandmarkMap("form_hoi_myofullbody", "1", tuple(points))


def _held_out() -> LandmarkMap:
    fingers = {
        "Thumb3": "distal_thumb",
        "Index4": "distph2",
        "Middle4": "distph3",
        "Ring4": "distph4",
        "Pinky4": "distph5",
    }
    points = tuple(
        Landmark(side + "Hand" + joint, name + suffix)
        for side, suffix in (("Left", "_l"), ("Right", "_r"))
        for joint, name in fingers.items()
    )
    return LandmarkMap("form_hoi_distal_phalanges", "1", points)


def _valid_frames(folder: Path, n: int) -> np.ndarray:
    pose_mask = folder / "pose_valid_mask.npy"
    valid = (
        np.load(pose_mask, allow_pickle=False)
        if pose_mask.is_file()
        else np.ones(n, dtype=bool)
    )
    if valid.shape != (n,) or valid.dtype != np.bool_:
        raise ValueError("Expected one boolean object pose mask value per frame")
    for entry in json.loads(
        (folder / "failure_segments.json").read_text(encoding="utf-8")
    ):
        a, b = entry["start_frame"], entry["end_frame"]
        if not 0 <= a < b <= n:
            raise ValueError(f"Invalid excluded interval [{a}, {b}) for {n} frames")
        valid[a:b] = False
    return valid


def _world(folder: Path, joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    poses = np.load(folder / "poses.npy", allow_pickle=False)
    if poses.shape != (len(joints), 4, 4):
        raise ValueError("Object poses must have shape (frames, 4, 4)")
    plane = np.asarray(
        json.loads((folder / "ground_plane.json").read_text(encoding="utf-8"))["plane"]
    )
    if plane.shape != (4,) or not np.isfinite(plane).all():
        raise ValueError("Invalid ground plane")
    norm = np.linalg.norm(plane[:3])
    if norm == 0:
        raise ValueError("Invalid ground plane")
    # OpenCV is right, down, forward. SOMA is right, up, backward.
    cv_to_z, _ = Rotation.align_vectors([0.0, 0.0, 1.0], plane[:3] / norm)
    cv_to_z = cv_to_z.as_matrix()
    xyz = joints @ np.diag([1.0, -1.0, -1.0]) @ cv_to_z.T
    obj = poses.astype(float)
    obj[:, :3] = cv_to_z @ poses[:, :3]
    xyz[..., 2] += plane[3] / norm
    obj[:, 2, 3] += plane[3] / norm
    return xyz, obj


def _seed(ik: LandmarkIK, targets: np.ndarray) -> np.ndarray:
    # Align the hip midpoint and yaw at the start of each unflagged segment.
    q = ik.model.qpos0.copy()
    ids = [
        i
        for i, lm in enumerate(ik.lmap.landmarks)
        if lm.source in ("LeftLeg", "RightLeg")
    ]
    hip, dest = ik.landmarks(q)[ids], targets[ids]
    a, b = hip[0] - hip[1], dest[0] - dest[1]
    yaw = np.arctan2(b[1], b[0]) - np.arctan2(a[1], a[0])
    root = np.flatnonzero(ik.model.jnt_type == mujoco.mjtJoint.mjJNT_FREE).item()
    adr = int(ik.model.jnt_qposadr[root])
    dq = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    quat = q[adr + 3 : adr + 7]
    mujoco.mju_mulQuat(quat, dq, quat.copy())
    q[adr : adr + 3] += dest.mean(0) - ik.landmarks(q)[ids].mean(0)
    return q


def _distance(points: np.ndarray, poses: np.ndarray, mesh: Any) -> np.ndarray:
    import point_cloud_utils as pcu

    local = (points - poses[:, None, :3, 3]) @ poses[:, :3, :3]
    dist, _, _ = pcu.closest_points_on_mesh(
        np.ascontiguousarray(local.reshape(-1, 3), dtype=float),
        np.asarray(mesh.vertices, dtype=float),
        np.asarray(mesh.faces, dtype=np.int32),
    )
    return dist.reshape(points.shape[:2])


def _counts(
    reference: np.ndarray, estimate: np.ndarray, threshold: float
) -> dict[str, int]:
    if not np.isfinite(reference).all() or not np.isfinite(estimate).all():
        raise ValueError("Expected finite distances")
    source, fit = reference <= threshold, estimate <= threshold
    return {
        "tp": int((source & fit).sum()),
        "fp": int((~source & fit).sum()),
        "fn": int((source & ~fit).sum()),
        "tn": int((~source & ~fit).sum()),
    }


def benchmark(
    folder: Path, model: mujoco.MjModel, layer: Any, output: Path, max_iters: int = 30
) -> dict:
    """Fit an episode and measure distances in metres against its moving mesh.

    Args:
        folder: Extracted FORM-HOI episode.
        layer: SOMA-X layer with the MHR identity model.
        model: A compiled myofullbody model.
        output: Directory for fitted arrays and source frame indices.
        max_iters: Maximum IK steps per frame.

    Returns:
        Per-episode statistics. Quality exclusions restart the IK prediction.
    """
    import trimesh

    mapping = _mapping()
    ik = LandmarkIK(model, mapping, RefitConfig(max_iters=max_iters))
    with np.load(folder / "soma_params.npz", allow_pickle=False) as src:
        names = src["joint_names"].tolist()
        n = len(src["poses"])
    joints = decode_soma(folder, layer)
    if joints.shape != (n, len(names), 3):
        raise ValueError("SOMA joint positions must match the episode and rig")
    valid = _valid_frames(folder, n)
    frames = np.flatnonzero(valid)
    if not len(frames):
        raise ValueError("All frames excluded")
    holdout = LandmarkIK(model, _held_out())
    world, obj = _world(folder, joints)
    world, obj = world[valid], obj[valid]
    target = world[:, [names.index(lm.source) for lm in mapping.landmarks]]
    distal = world[:, [names.index(lm.source) for lm in holdout.lmap.landmarks]]
    if not np.isfinite(world).all() or not np.isfinite(obj).all():
        raise ValueError("Nonfinite poses in valid frames")
    rot = obj[:, :3, :3]
    if not (
        np.allclose(rot @ rot.transpose(0, 2, 1), np.eye(3), atol=1e-4)
        and np.allclose(np.linalg.det(rot), 1, atol=1e-4)
        and np.allclose(obj[:, 3], [0, 0, 0, 1])
    ):
        raise ValueError("Expected rigid object transformations")
    fits = []
    for segment in np.split(target, np.flatnonzero(np.diff(frames) > 1) + 1):
        fits.append(
            ik.fit(segment, np.empty((len(segment), 0, 4)), _seed(ik, segment[0]))
        )
    qpos, iterations = (np.concatenate(a) for a in zip(*fits))
    fitted = np.stack([ik.landmarks(q) for q in qpos])
    distal_fit = np.stack([holdout.landmarks(q) for q in qpos])
    if not (np.isfinite(fitted).all() and np.isfinite(distal_fit).all()):
        raise ValueError("IK produced nonfinite positions")
    mask = np.array([lm.site is not None for lm in mapping.landmarks])
    mesh_path = folder / "object_mesh" / "output_aligned.glb"
    mesh = trimesh.load_mesh(
        mesh_path if mesh_path.exists() else folder / mesh_path.name,
        process=False,
        skip_materials=True,
    )
    source_dist, source_dip = np.split(
        _distance(np.concatenate((target[:, mask], distal), axis=1), obj, mesh),
        2,
        axis=1,
    )
    fitted_dist, fitted_dip = np.split(
        _distance(np.concatenate((fitted[:, mask], distal_fit), axis=1), obj, mesh),
        2,
        axis=1,
    )
    dip_err = np.linalg.norm(distal - distal_fit, axis=-1)
    err = np.linalg.norm(target - fitted, axis=-1)
    np.savez_compressed(
        output / f"{folder.name}.npz",
        qpos=qpos,
        frames=frames,
        iterations=iterations,
        landmark_error_m=err,
        held_out_names=[lm.source for lm in holdout.lmap.landmarks],
        held_out_error_m=dip_err,
        held_out_source_distance_m=source_dip,
        held_out_fitted_distance_m=fitted_dip,
        source_distance_m=source_dist,
        fitted_distance_m=fitted_dist,
        landmark_names=[lm.source for lm in mapping.landmarks],
        fingertip_mask=mask,
    )
    return {
        "episode": folder.name,
        "frames": len(frames),
        "excluded": int((~valid).sum()),
        "mujoco_version": mujoco.__version__,
        "max_iters": max_iters,
        "nq": model.nq,
        "nv": model.nv,
        "iterations_at_cap": int((iterations == max_iters).sum()),
        "mean_landmark_error_mm": float(1000 * err.mean()),
        "mean_body_error_mm": float(1000 * err[:, ~mask].mean()),
        "mean_tip_error_mm": float(1000 * err[:, mask].mean()),
        "tip_surface_mae_mm": float(1000 * np.abs(source_dist - fitted_dist).mean()),
        "mean_held_out_error_mm": float(1000 * dip_err.mean()),
        "held_out_surface_mae_mm": float(1000 * np.abs(source_dip - fitted_dip).mean()),
        "held_out_proximity_mm": {
            k: _counts(source_dip, fitted_dip, k / 1000) for k in [5, 10, 20]
        },
        "proximity_mm": {
            k: _counts(source_dist, fitted_dist, k / 1000) for k in [5, 10, 20]
        },
    }


def main() -> None:
    """Benchmark local FORM-HOI episode directories."""
    import myo_sim
    import torch
    from soma import SOMALayer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-iters", type=int, default=30)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = myo_sim.load_spec("myofullbody").compile()
    files = sorted(args.root.glob("*/soma_params.npz"))
    if not files or args.max_iters < 1:
        parser.error("Expected extracted episodes and a positive iteration limit")
    # Match the pilot. Reduction order affects the decoded targets.
    torch.set_num_threads(4)
    layer = SOMALayer(
        data_root=str(args.assets),
        identity_model_type="mhr",
        device="cpu",
        enable_procedural_transforms=False,
    )
    for file in files:
        path = args.output / (file.parent.name + ".json")
        report = benchmark(file.parent, model, layer, args.output, args.max_iters)
        path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
