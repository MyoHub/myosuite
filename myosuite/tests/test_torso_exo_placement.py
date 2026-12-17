# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The exosuit of ``myoTorsoExoPoseFixed-v0`` must sit on the trunk it is welded to.

The exo bodies are placed in world coordinates and their weld poses are taken from the
initial configuration, so a torso frame change (the pip ``myo_sim`` torso is rotated
about the vertical axis relative to the original one) silently leaves the brace beside or
in front of the skeleton.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

import myosuite  # noqa: F401  (registers the CPU envs)
from myosuite import make_env

pytestmark = pytest.mark.tier1


def _mesh_vertices(model: mujoco.MjModel, data: mujoco.MjData, geom: int) -> np.ndarray:
    mesh = model.geom_dataid[geom]
    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    vertices = model.mesh_vert[start : start + count]
    return (data.geom_xmat[geom].reshape(3, 3) @ vertices.T).T + data.geom_xpos[geom]


def _geom_names(model: mujoco.MjModel, prefix: str) -> list[int]:
    return [
        g
        for g in range(model.ngeom)
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(
            prefix
        )
        and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
    ]


def test_exo_shell_covers_the_back_of_the_rib_cage() -> None:
    env = make_env("myoTorsoExoPoseFixed-v0").unwrapped
    env.reset(seed=0)
    model, data = env.model, env.data
    ribs = np.vstack(
        [_mesh_vertices(model, data, g) for g in _geom_names(model, "torso_geom")]
    )
    spine = np.vstack(
        [
            _mesh_vertices(model, data, g)
            for g in _geom_names(model, "lumbar") + _geom_names(model, "sacrum")
        ]
    )
    shell = _mesh_vertices(model, data, model.geom("upper_exo_geom").id)

    # The ribs sit in front of the spine: that horizontal direction is anterior.
    anterior = (ribs.mean(0) - spine.mean(0))[:2]
    anterior /= np.linalg.norm(anterior)
    lateral = np.array([-anterior[1], anterior[0]])

    def along(points: np.ndarray, direction: np.ndarray) -> np.ndarray:
        return points[:, :2] @ direction

    # centred on the sagittal plane, and reaching behind the whole rib cage
    lateral_offset = along(shell, lateral).mean() - along(spine, lateral).mean()
    assert abs(lateral_offset) < 0.03, f"shell is {lateral_offset:.3f} m off the spine"
    assert (
        along(shell, anterior).min() < along(ribs, anterior).min()
    ), "shell not behind ribs"
    # a vest opens at the front: the shell's centre lies behind the rib cage's centre
    assert along(shell, anterior).mean() < along(ribs, anterior).mean()
    # and it does not float away from the trunk
    assert along(shell, anterior).min() > along(ribs, anterior).min() - 0.1


@pytest.mark.parametrize("suffix", ["PoseFixed", "ExoPoseFixed"])
def test_fixed_torso_pose_tracks_the_trunk(suffix: str) -> None:
    """The target covers every trunk joint and excludes the free exosuit."""
    import myo_sim

    from myosuite.physics.compliant_plant import has_dgf_actuators

    env = make_env(f"myoTorso{suffix}-v0")
    try:
        task = env.unwrapped
        model = task.model
        trunk = myo_sim.load_spec("myotorso").compile()
        np.testing.assert_array_equal(task.target_jnt_value, trunk.qpos0)
        assert task.dt == pytest.approx(0.01)
        if hasattr(myo_sim, "compliant"):
            assert has_dgf_actuators(model)
            np.testing.assert_array_equal(model.actuator_user, trunk.actuator_user)
        else:
            # Both legacy torso variants include the active abdomen and the exosuit is passive.
            abdomen = myo_sim.load_spec("myotorso_abdomen")
            expected_actuators = [trunk.actuator(i).name for i in range(trunk.nu)] + [
                actuator.name for actuator in abdomen.actuators
            ]
            assert [
                model.actuator(i).name for i in range(model.nu)
            ] == expected_actuators
        initial, _ = env.reset(seed=42)
        obs, reward, _, _, info = env.step(np.full(env.action_space.shape, 0.5))
        assert np.isfinite(obs).all() and np.isfinite(reward)
        assert not info["mj_unstable"]
        assert np.any(task.data.actuator_force)
        np.testing.assert_allclose(
            info["obs_dict"]["pose_err"], trunk.qpos0 - task.data.qpos[: trunk.nq]
        )
        np.testing.assert_array_equal(env.reset(seed=42)[0], initial)
    finally:
        env.close()


def test_named_pose_target_uses_the_named_coordinates() -> None:
    """Targets can select a subset of trunk joints in a different order."""
    names = ("axial_rotation", "lat_bending")
    env = make_env(
        "myoTorsoPoseFixed-v0", target_jnt_range={name: (0, 0) for name in names}
    )
    try:
        env.reset(seed=42)
        _, _, _, _, info = env.step(np.full(env.action_space.shape, 0.5))
        expected = [-env.unwrapped.data.joint(name).qpos[0] for name in names]
        np.testing.assert_allclose(info["obs_dict"]["pose_err"], expected)
    finally:
        env.close()
