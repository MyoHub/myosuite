# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""A non-default task must be evaluated and recorded as trained."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

ELBOW = "myoElbowPose1D6MRandom-v0"


@pytest.mark.tier2
def test_task_kwargs_reach_evaluation_and_manifest(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from myosuite.utils.checkpoint_manifest import check_contract

    from myosuite_training.adapters import VecEnvAdapter
    from myosuite_training.artifacts import write_run_manifests
    from myosuite_training.evaluation import make_eval_env

    envs = VecEnvAdapter(ELBOW, backend="cpu", task_kwargs={"frame_skip": 5})
    try:
        kwargs, n_obs, n_act = envs.task_kwargs, envs.num_obs, envs.num_actions
    finally:
        envs.close()

    trained = make_eval_env(ELBOW, kwargs)
    default = make_eval_env(ELBOW)
    try:
        step_dt = trained.unwrapped.dt
        assert step_dt == pytest.approx(default.unwrapped.dt / 2)
    finally:
        trained.close()
        default.close()

    path = write_run_manifests(
        tmp_path,
        ELBOW,
        obs_dim=n_obs,
        act_dim=n_act,
        env_steps=1,
        success_pct=None,
        onnx_path=None,
        has_cpu_env=True,
        task_kwargs=kwargs,
    )
    manifest = json.loads(path.read_text())
    assert manifest["contract"]["ctrl_dt"] == pytest.approx(step_dt)
    assert '"frame_skip": 5' in manifest["note"]
    with pytest.warns(UserWarning, match="contract"):
        assert not check_contract(ELBOW, tmp_path)


@pytest.mark.tier2
def test_scale_file_is_recorded_without_its_path(tmp_path: Path) -> None:
    """The manifest is published with checkpoints, so local paths must not reach it."""
    pytest.importorskip("torch")
    from myosuite_training.artifacts import write_run_manifests
    from myosuite_training.evaluation import make_eval_env

    scale_file = tmp_path / "private_folder" / "subject.xml"
    scale_file.parent.mkdir()
    scale_file.write_text(
        "<OpenSimDocument><ScaleSet><objects><Scale><scales>1.05 1.05 1.05</scales>"
        "<segment>femur_l</segment></Scale></objects></ScaleSet></OpenSimDocument>"
    )
    kwargs = {"scales": str(scale_file), "frame_skip": 5}
    env = make_eval_env("myoLegWalk-v0", kwargs)
    try:
        obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
    finally:
        env.close()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    path = write_run_manifests(
        run_dir,
        "myoLegWalk-v0",
        obs_dim=obs_dim,
        act_dim=act_dim,
        env_steps=1,
        success_pct=None,
        onnx_path=None,
        has_cpu_env=True,
        task_kwargs=kwargs,
    )
    text = path.read_text()
    assert "private_folder" not in text
    assert "subject.xml" in text
    assert '"frame_skip": 5' in json.loads(text)["note"]


@dataclass
class _Motion:
    clips: str


class _Opaque:
    def __init__(self, path: str) -> None:
        self.path = path

    def __repr__(self) -> str:
        return self.path


@pytest.mark.tier1
def test_paths_in_task_arguments_are_noted_by_name(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from myosuite_training.artifacts import write_run_manifests

    clip = tmp_path / "private_folder" / "walk.npz"
    overrides = {
        "motion.clips": [str(clip), clip, "C:\\private_folder\\run.npz"],
        "motion.root": "~/private_folder/clips",
        "motion.split": "train/walk",
        "scale": 0.5,
        "motion": _Motion(clips=str(clip)),
        "object": _Opaque(str(clip)),
    }
    path = write_run_manifests(
        tmp_path,
        "myoMimic-v0",
        obs_dim=1,
        act_dim=1,
        env_steps=1,
        success_pct=None,
        onnx_path=None,
        has_cpu_env=False,
        task_kwargs={"overrides": overrides},
    )
    note = json.loads(path.read_text())["note"]
    assert "private_folder" not in note
    noted = json.loads(note.removeprefix("Trained with task arguments ").rstrip("."))
    assert noted["overrides"] == {
        "motion.clips": ["walk.npz", "walk.npz", "run.npz"],
        "motion.root": "clips",
        "motion.split": "train/walk",
        "scale": 0.5,
        "motion": {"clips": "walk.npz"},
        "object": "_Opaque",
    }
