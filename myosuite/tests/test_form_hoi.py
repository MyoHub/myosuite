# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Geometric checks for the FORM-HOI workflow."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.mimic import benchmark_form_hoi as hoi

pytestmark = pytest.mark.tier2


def test_disjoint_landmarks() -> None:
    def names(mapping: hoi.LandmarkMap) -> set[str]:
        return {p.source for p in mapping.landmarks}

    train, test = names(hoi._mapping()), names(hoi._held_out())
    assert len(train) == 24 and len(test) == 10 and train.isdisjoint(test)


def test_ground_alignment_and_object_frame(tmp_path: Path) -> None:
    # Plane y=2 in the OpenCV frame. A point one metre above it is at y=-1 in SOMA.
    (tmp_path / "ground_plane.json").write_text(json.dumps({"plane": [0, -2, 0, 4]}))
    transform = np.eye(4)[None]
    transform[0, :3, 3] = (0, 1, 3)
    np.save(tmp_path / "poses.npy", transform)
    xyz, obj = hoi._world(tmp_path, np.array([[[0.0, -1.0, -3.0], [0.0, -2.0, -3.0]]]))
    np.testing.assert_allclose(xyz[0, 0], obj[0, :3, 3], atol=1e-12)
    np.testing.assert_allclose(xyz[0, :, 2], [1.0, 0.0], atol=1e-12)
    with pytest.raises(ValueError, match="Object poses"):
        hoi._world(tmp_path, np.zeros((2, 1, 3)))


def test_quality_excludes_half_open_union(tmp_path: Path) -> None:
    f = tmp_path / "failure_segments.json"
    f.write_text(
        json.dumps(
            [{"start_frame": 1, "end_frame": 4}, {"start_frame": 3, "end_frame": 5}]
        )
    )
    assert hoi._valid_frames(tmp_path, 6).tolist() == [
        True,
        False,
        False,
        False,
        False,
        True,
    ]
    with pytest.raises(ValueError, match="Invalid excluded interval"):
        hoi._valid_frames(tmp_path, 4)


def test_proximity_threshold_and_missing_positives() -> None:
    with pytest.raises(ValueError, match="finite distances"):
        hoi._counts(np.array([0.0]), np.array([np.nan]), 0.01)
    estimate = np.array([0.01, 0.02, 0.0, 0.03])
    reference = np.array([0.0, 0.01, 0.011, 0.02])
    assert hoi._counts(reference, estimate, 0.01) == {
        "tp": 1,
        "fn": 1,
        "fp": 1,
        "tn": 1,
    }
    assert hoi._counts(reference + 1, estimate + 1, 0.01) == {
        "tp": 0,
        "fn": 0,
        "fp": 0,
        "tn": 4,
    }


def test_triangle_distance_in_object_coordinates() -> None:
    pytest.importorskip("point_cloud_utils")
    mesh = SimpleNamespace(
        vertices=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], faces=[[0, 1, 2]]
    )
    poses = np.tile(np.eye(4), (2, 1, 1))
    poses[1, :3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    poses[1, :3, 3] = [1.0, 2.0, 3.0]
    positions = np.array([[[0.25, 0.25, 0.2]], [[1.2, 2.25, 2.75]]])
    np.testing.assert_allclose(hoi._distance(positions, poses, mesh), [[0.2], [0.2]])


def test_quality_intersects_pose_mask(tmp_path: Path) -> None:
    (tmp_path / "failure_segments.json").write_text('[{"start_frame":1,"end_frame":2}]')
    np.save(tmp_path / "pose_valid_mask.npy", [False, True, True])
    assert hoi._valid_frames(tmp_path, 3).tolist() == [False, False, True]
    with pytest.raises(ValueError, match="boolean"):
        hoi._valid_frames(tmp_path, 4)
