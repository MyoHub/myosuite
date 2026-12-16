# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Published policies must match the task's default body."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import gymnasium as gym
import pytest

from myosuite.core.hf_io import (
    BASELINES_DIR_ENV,
    download_baseline_checkpoint,
    download_baseline_file,
)
from myosuite.physics import compliant_plant
from myosuite.policies import checkpoint_utils

pytestmark = pytest.mark.tier1


@pytest.fixture
def downloads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Mock:
    """Intercept every Hub request on the newer provider."""
    monkeypatch.setattr(compliant_plant, "_has_later_myo_sim", lambda: True)
    monkeypatch.delenv(BASELINES_DIR_ENV, raising=False)
    monkeypatch.setattr(checkpoint_utils, "mjlab_experiment", lambda _: None)
    fetch = Mock(return_value=str(tmp_path))
    monkeypatch.setattr("huggingface_hub.snapshot_download", fetch)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", fetch)
    return fetch


def _external_model(monkeypatch: pytest.MonkeyPatch, folder: Path, entry: str) -> None:
    package = ModuleType("musclemimic_models")
    monkeypatch.setitem(sys.modules, "musclemimic_models", package)
    monkeypatch.setattr(
        package, "get_xml_path", lambda name: folder / f"{name}.xml", raising=False
    )
    (folder / f"{entry}.xml").write_text("<mujoco/>")


@pytest.mark.parametrize(
    "env_id",
    [
        "motorFingerReachFixed-v0",
        "myoFingerPoseRandom-v0",
        "myoElbowPose1D6MExoFixed-v0",
        "myoSarcArmReachFixed-v0",
        "myoReafHandPoseFixed-v0",
        "myoHandObjHoldRandom-v0",
        "myoFatiLegWalk-v0",
        "myoLegDirectionalForward-v0",
        "myoTorsoExoPoseFixed-v0",
        "myoMimic-v0",
        "myoChallengeBaodingP1-v1",
        "myoChallengeOslRunRandom-v0",
    ],
)
def test_no_original_baseline_for_new_body(
    env_id: str, downloads: Mock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    filename = f"checkpoints/{env_id}/model_7.pt"
    local = tmp_path / "baselines"
    (local / filename).parent.mkdir(parents=True)
    (local / filename).touch()
    monkeypatch.setenv(BASELINES_DIR_ENV, str(local))
    with pytest.warns(UserWarning, match=env_id):
        assert checkpoint_utils.find_checkpoint(env_id, roots=(tmp_path,)) is None
    with pytest.warns(UserWarning, match=env_id):
        assert download_baseline_checkpoint(env_id, revision="v3.0") is None
    with pytest.warns(UserWarning, match=env_id):
        assert download_baseline_file(filename) is None
    downloads.assert_not_called()


@pytest.mark.parametrize(
    ("env_id", "entry"),
    [
        ("myoMimicFullbody-v0", "myofullbody"),
        ("myoMimicBimanual-v0", "bimanual"),
        ("myoFullBodyWaypoint-v0", "myofullbody"),
    ],
)
def test_external_model_and_native_fallback(
    env_id: str,
    entry: str,
    downloads: Mock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if env_id == "myoFullBodyWaypoint-v0":
        kwargs = gym.spec(env_id).kwargs
        monkeypatch.setitem(kwargs, "model_recipe", "musclemimic_fullbody")
    for package in (None, ModuleType("musclemimic_models")):
        monkeypatch.setitem(sys.modules, "musclemimic_models", package)
        with pytest.warns(UserWarning, match=env_id):
            assert download_baseline_checkpoint(env_id) is None
    _external_model(monkeypatch, tmp_path, "other")
    with pytest.warns(UserWarning, match=env_id):
        assert download_baseline_checkpoint(env_id) is None
    downloads.assert_not_called()
    _external_model(monkeypatch, tmp_path, entry)
    local = tmp_path / "checkpoints" / env_id
    local.mkdir(parents=True)
    (local / "model_7.pt").touch()
    assert download_baseline_checkpoint(env_id) == local
    downloads.assert_called_once()


def test_waypoint_native_recipe(
    downloads: Mock, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env_id = "myoFullBodyWaypoint-v0"
    _external_model(monkeypatch, tmp_path, "myofullbody")
    monkeypatch.setitem(
        gym.spec(env_id).kwargs, "model_recipe", "myofullbody_locomotion"
    )
    with pytest.warns(UserWarning, match=env_id):
        assert download_baseline_checkpoint(env_id) is None
    downloads.assert_not_called()


def test_local_runs_and_custom_repositories(
    downloads: Mock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_id = "myoHandPoseFixed-v0"
    model = tmp_path / "logs" / "rsl_rl" / "pose" / "run" / "model_1.pt"
    model.parent.mkdir(parents=True)
    model.touch()
    monkeypatch.setattr(checkpoint_utils, "mjlab_experiment", lambda _: "pose")
    assert checkpoint_utils.find_checkpoint(env_id, roots=(tmp_path,)) == model
    assert checkpoint_utils.find_checkpoint(env_id, checkpoint=model) == model
    downloads.assert_not_called()
    local = tmp_path / "checkpoints" / env_id
    local.mkdir(parents=True)
    (local / model.name).touch()
    assert download_baseline_checkpoint(env_id, repo_id="lab/policies") == local
    downloads.assert_called_once()


@pytest.mark.parametrize(
    "filename",
    [
        "supermimic/tracker_myofullbody_kit_30min.pt",
        "directional/walker_myofullbody.pt",
        "onnx/chasetag_fbvs_baseline.onnx",
        "onnx/chasetag_supermimic_selfplay.onnx",
    ],
)
def test_tutorial_policies(filename: str, downloads: Mock) -> None:
    with pytest.warns(UserWarning, match="myo-sim==0.2.5"):
        assert download_baseline_file(filename, revision="v3.0") is None
    downloads.assert_not_called()


def test_single_clip_and_metadata(
    downloads: Mock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = "checkpoints/myoMimicFullbody-v0-walking_medium06"
    filename = f"{folder}/model_81380.pt"
    monkeypatch.setitem(sys.modules, "musclemimic_models", None)
    with pytest.warns(UserWarning, match="musclemimic_models"):
        assert download_baseline_file(filename) is None
    downloads.assert_not_called()
    assert download_baseline_file(f"{folder}/manifest.json") == tmp_path
    _external_model(monkeypatch, tmp_path, "myofullbody")
    assert download_baseline_file(filename) == tmp_path
