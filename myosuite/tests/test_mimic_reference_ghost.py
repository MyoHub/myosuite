# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""``myoMimic-v0`` twin: mjlab's viewers draw the reference body and its targets."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest

from myosuite import make_env
from myosuite.core.config import EnvConfig
from myosuite.envs.myo.tasks.mimic.tracking import MIMIC_ENV_ID
from myosuite.envs.myo.tasks.mimic.tracking.models import compiled_body, model_cfg
from myosuite.envs.myo.tasks.mimic.tracking.motion import write_synthetic_clip

pytestmark = pytest.mark.tier2

torch = pytest.importorskip("torch")
pytest.importorskip("mjlab")

_MODEL = "myofullbody"
_NUM_ENVS = 2


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def env(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[Any]:
    """The twin on one synthetic clip that starts at its first frame."""
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    clip: Path = tmp_path_factory.mktemp("ghost") / "synthetic.npz"
    write_synthetic_clip(clip, compiled_body(_MODEL), 1.0, 1.0, 0.3, 0)
    overrides = {"motion.clips": str(clip), "reset.mode": "start"}
    twin = make_env(
        EnvConfig(
            MIMIC_ENV_ID,
            backend="mjlab",
            num_envs=_NUM_ENVS,
            task_kwargs={"overrides": overrides},
        ),
        device=request.param,
    )
    yield twin.unwrapped
    twin.close()


def _recorder(show_all_envs: bool) -> Any:
    """A visualizer that keeps the ghosts and spheres it is asked to draw."""
    from mjlab.viewer.debug_visualizer import NullDebugVisualizer

    class Recorder(NullDebugVisualizer):
        def __init__(self) -> None:
            super().__init__()
            self.show_all_envs = show_all_envs
            self.ghosts: list[tuple[np.ndarray, mujoco.MjModel]] = []
            self.spheres: list[np.ndarray] = []

        def add_ghost_mesh(self, qpos, model, *args, **kwargs) -> None:
            self.ghosts.append((qpos, model))

        def add_sphere(self, center, *args, **kwargs) -> None:
            self.spheres.append(center)

    return Recorder()


@pytest.mark.parametrize("show_all_envs", [False, True])
def test_ghost_follows_the_reference_of_each_env(env: Any, show_all_envs: bool) -> None:
    """The ghost starts on the simulated pose, then moves with the clip, not the body."""
    env.reset()
    origins = env.scene.env_origins.cpu().numpy()
    assert not np.allclose(origins[0], origins[1])
    cmd = env.command_manager.get_term("motion")
    for steps in (0, 5):
        for _ in range(steps):
            env.step(torch.zeros_like(env.action_manager.action))
        qpos_before = env.sim.data.qpos.clone()
        drawn = _recorder(show_all_envs)
        env.update_visualizers(drawn)
        assert torch.equal(env.sim.data.qpos, qpos_before)
        shown = range(_NUM_ENVS) if show_all_envs else [0]
        assert len(drawn.ghosts) == len(shown)
        targets = np.reshape(drawn.spheres, (len(shown), -1, 3))
        for i, points, (qpos, model) in zip(shown, targets, drawn.ghosts):
            reference = cmd.motion.frames["reset_qpos"][steps].cpu().numpy().copy()
            reference[:3] += origins[i]
            np.testing.assert_allclose(qpos, reference, atol=1e-6)
            tracks = np.allclose(qpos, qpos_before[i].cpu().numpy(), atol=1e-5)
            assert tracks == (steps == 0)
            data = mujoco.MjData(model)
            data.qpos[:] = qpos
            mujoco.mj_kinematics(model, data)
            bodies = [f"{cmd.cfg.entity_name}/{b}" for b in _tracked()]
            np.testing.assert_allclose(
                points, [data.body(b).xpos for b in bodies], atol=1e-4
            )


def _tracked() -> tuple[str, ...]:
    return model_cfg(_MODEL).tracked_bodies


def test_viewer_scene_gets_the_bones_and_targets_only(env: Any) -> None:
    """No muscle, site, wrapping or collision geom of the ghost reaches the scene."""
    from mjlab.viewer.native.visualizer import MujocoNativeDebugVisualizer

    env.reset()
    model = env.sim.mj_model
    n_bones = int(np.sum(model.geom_type == mujoco.mjtGeom.mjGEOM_MESH))
    scene = mujoco.MjvScene(model, maxgeom=5000)
    env.update_visualizers(MujocoNativeDebugVisualizer(scene, model, env_idx=0))
    assert scene.ngeom == n_bones + len(_tracked())
    ghost = env.command_manager.get_term("motion")._ghost_model
    np.testing.assert_array_equal(
        ghost.geom_rgba[:, 3] > 0, model.geom_type == mujoco.mjtGeom.mjGEOM_MESH
    )
    assert model.geom_matid.max() >= 0  # the simulated model keeps its look
