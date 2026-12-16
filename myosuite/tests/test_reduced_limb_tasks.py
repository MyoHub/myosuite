# Copyright (c) MyoSuite Authors. All rights reserved.
"""Contracts for the reduced arm and index finger on the composed bodies."""

from importlib.util import find_spec

import mujoco
import numpy as np
import pytest

from myosuite import make_env, myosuite_env_suite
from myosuite.physics.compliant_plant import has_dgf_actuators

pytestmark = pytest.mark.tier2

_FINGER = sorted(
    name for name in myosuite_env_suite if "FingerPose" in name or "FingerReach" in name
)
_ELBOW = sorted(name for name in myosuite_env_suite if "ElbowPose1D6M" in name)


@pytest.mark.parametrize("env_id", _FINGER + _ELBOW)
def test_reduced_task(env_id: str) -> None:
    """Check topology, drive type, control timing and a repeatable first step."""
    finger = env_id in _FINGER
    module = "finger" if finger else "elbow"
    if find_spec(f"myo_sim.build.{module}") is None:
        pytest.skip(f"Requires the reduced {module} builder.")
    motor = env_id.startswith("motor")
    with make_env(env_id) as env:
        task = env.unwrapped
        model = task.model
        initial, _ = env.reset(seed=42)
        assert model.nq == (4 if finger else 1)
        assert model.nu == (5 if finger else 6 + int("Exo" in env_id))
        assert has_dgf_actuators(model) == (not motor)
        assert task.dt == pytest.approx(0.01 if motor else 0.02)
        if "Pose" in env_id:
            target = task.target_jnt_value
            assert np.all(model.jnt_range[:, 0] <= target)
            assert np.all(target <= model.jnt_range[:, 1])
        if "ReachFixed" in env_id:
            reference = mujoco.MjData(model)
            reference.qpos[:] = (0.0, 0.0, 0.75, 0.75)
            mujoco.mj_forward(model, reference)
            np.testing.assert_allclose(
                task.data.site("IFtip_r_target").xpos,
                reference.site("IFtip_r").xpos,
                atol=1e-7,
            )
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        obs, reward, terminated, truncated, _ = env.step(action)
        assert np.isfinite(obs).all() and np.isfinite(reward)
        assert not (terminated or truncated)
        np.testing.assert_array_equal(env.reset(seed=42)[0], initial)
        np.testing.assert_array_equal(env.step(action)[0], obs)


def test_reduced_task_inventory() -> None:
    """Keep both actuations and condition aliases in the task matrix."""
    assert len(_FINGER) == 16
    assert len(_ELBOW) == 12


@pytest.mark.parametrize(
    "env_id", sorted(name for name in myosuite_env_suite if "ElbowPoseTask" in name)
)
def test_elbow_pose_task_model(env_id: str) -> None:
    """Exercise the modular registrations with the provider's flexion coordinate."""
    reduced = find_spec("myo_sim.build.elbow") is not None
    with make_env(env_id) as env:
        obs, _ = env.reset(seed=42)
        assert obs.shape == (9,)
        assert env.action_space.shape == (6,)
        task = env.unwrapped
        assert has_dgf_actuators(task.model) == reduced
        assert task.model.joint(0).name == (
            "elbow_flexion_r" if reduced else "r_elbow_flex"
        )
        target = task._task_state["target_angles"][0]
        if "Fixed" in env_id:
            assert target == 2.0
        assert 0 <= target <= 2.27
        obs, rwd, *_ = env.step(np.zeros(6, dtype=np.float32))
        assert np.isfinite(obs).all() and np.isfinite(rwd)


def test_elbow_sarcopenia_scales_the_active_muscles() -> None:
    """The standard strength edit changes the forces used by the installed plant."""
    from myosuite.core.model_builder import build_from_recipe

    model = build_from_recipe("elbow_standard")[0]
    weak = build_from_recipe("elbow_sarcopenia")[0]
    assert (model.nq, model.nu) == (weak.nq, weak.nu) == (1, 6)
    np.testing.assert_allclose(
        weak.actuator_gainprm[:, 2], model.actuator_gainprm[:, 2] / 2
    )
    if has_dgf_actuators(model):
        np.testing.assert_allclose(
            weak.actuator_user[:, 1], model.actuator_user[:, 1] / 2
        )
