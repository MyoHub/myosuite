# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The target-velocity arrow and the floor in the videos of ``scripts/eval_mjlab_policy.py``."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mujoco
import numpy as np
import pytest

from myosuite import make_env

pytestmark = pytest.mark.tier1

REPO_ROOT = Path(__file__).resolve().parents[2]


def _eval_script() -> Any:
    pytest.importorskip("tyro")
    spec = importlib.util.spec_from_file_location(
        "eval_mjlab_policy", REPO_ROOT / "scripts" / "eval_mjlab_policy.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["eval_mjlab_policy"] = module
    spec.loader.exec_module(module)
    return module


def test_cpu_walk_arrow_points_along_rewarded_motion() -> None:
    script = _eval_script()
    env = make_env("myoLegWalk-v0")
    env.reset(seed=0)
    walk = env.unwrapped
    target = np.array([walk.target_x_vel, walk.target_y_vel])
    walk.data.qvel[:] = 0.0
    # world velocity at which the task's com_vel equals its target
    walk.data.qvel[:2] = -target
    mujoco.mj_forward(walk.model, walk.data)
    np.testing.assert_allclose(walk._get_com_velocity(), target, atol=1e-6)
    arrow = script._cpu_target_velocity(env)
    np.testing.assert_allclose(arrow, walk.data.qvel[:2], atol=1e-12)
    env.close()


def test_video_floor_lies_below_a_curled_finger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = _eval_script()
    env = make_env("myoFingerPoseRandom-v0")
    model = env.unwrapped.model
    option = script._render_option(model, show_scene=False, show_tendons=False)
    _, _, lowest = script._visible_bounds(model, option)
    monkeypatch.setattr(script, "POSE_SAMPLES", 0)
    _, _, lowest_at_default_pose = script._visible_bounds(model, option)
    assert lowest < lowest_at_default_pose - 0.1
    env.close()


def test_mjlab_walk_arrow_matches_cpu_frame() -> None:
    script = _eval_script()

    def success(env: Any, target_x_vel: float = 0.0, target_y_vel: float = 1.2) -> None:
        """Stand-in for the walk tasks' success metric (only its parameters are read)."""

    term = SimpleNamespace(func=success, params={})
    env = SimpleNamespace(metrics_manager=SimpleNamespace(cfg={"success": term}))
    np.testing.assert_allclose(script._mjlab_velocity_fn(env)(0), [0.0, -1.2])
