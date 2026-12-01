# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Opt-in ``buchanan_excitation`` muscle action map; the default stays unchanged."""

from __future__ import annotations

from collections.abc import Iterator

import gymnasium as gym
import numpy as np
import pytest

import myosuite  # noqa: F401
from myosuite import make_env
from myosuite.biomechanics.effort import muscle_saturation_bounds
from myosuite.core import registry
from myosuite.terms.base_action import (
    apply_muscle_excitation,
    buchanan_excitation,
    inverse_buchanan_excitation,
    muscle_normalize_action,
    normalized_action_bounds,
    sigmoid_muscle_activation,
    validate_muscle_excitation,
)

pytestmark = pytest.mark.tier1

_POSE = "myoElbowPose1D6MRandom-v0"
_REACH = "myoFingerReachFixed-v0"
_WALK = "myoLegWalk-v0"


def test_buchanan_endpoints_and_inverse() -> None:
    pts = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    out = buchanan_excitation(pts, np)
    assert out[0] == 0.0 and out[-1] == 1.0
    assert out[2] == pytest.approx(np.expm1(-1.0) / np.expm1(-2.0), abs=1e-12)
    np.testing.assert_allclose(inverse_buchanan_excitation(out, np), pts, atol=1e-12)
    np.testing.assert_allclose(buchanan_excitation(pts, np, shape_A=0.0), pts)
    # Out-of-range commands are clipped.
    assert buchanan_excitation(np.array([-2.0, 3.0]), np).tolist() == [0.0, 1.0]


def test_term_functions_default_to_sigmoid() -> None:
    a = np.linspace(-1.0, 1.0, 9)
    np.testing.assert_array_equal(
        apply_muscle_excitation(a, np), sigmoid_muscle_activation(a, np)
    )
    assert validate_muscle_excitation()[0] == "sigmoid"
    np.testing.assert_allclose(
        apply_muscle_excitation(a, np, mode="linear"), np.clip(a, 0.0, 1.0)
    )
    with pytest.raises(ValueError, match="muscle_excitation"):
        validate_muscle_excitation("bogus")
    with pytest.raises(ValueError, match="buchanan_shape_A"):
        validate_muscle_excitation("buchanan", 9.0)


def test_muscle_normalize_action_default_is_sigmoid() -> None:
    from myosuite.envs.gymnasium_env import CpuEnvAccessor
    import mujoco

    model = mujoco.MjModel.from_xml_string("<mujoco/>")
    acc = CpuEnvAccessor(model, mujoco.MjData(model), ctrl_dt=0.002)
    a = np.array([-1.0, 0.0, 0.5, 1.0])
    np.testing.assert_array_equal(
        muscle_normalize_action(acc, a), sigmoid_muscle_activation(a, np)
    )
    np.testing.assert_array_equal(
        muscle_normalize_action(acc, a, mode="buchanan"), buchanan_excitation(a, np)
    )


@pytest.mark.parametrize("margin", [0.01, 0.05, 0.2])
def test_buchanan_saturation_bounds(margin: float) -> None:
    lo, hi = muscle_saturation_bounds(mode="buchanan", margin=margin)
    np.testing.assert_allclose(
        buchanan_excitation(np.array([lo, hi]), np), [margin, 1.0 - margin], rtol=1e-12
    )
    # The legacy keyword keeps its meaning.
    assert muscle_saturation_bounds(sigmoid=True) == muscle_saturation_bounds(
        mode="sigmoid"
    )
    assert muscle_saturation_bounds(sigmoid=False) == muscle_saturation_bounds(
        mode="linear"
    )


def test_normalized_action_bounds() -> None:
    env = make_env(_POSE).unwrapped
    lo, hi = normalized_action_bounds(env.model, muscle_excitation="sigmoid")
    assert (lo == -1.0).all() and (hi == 1.0).all()
    lo, hi = normalized_action_bounds(env.model, muscle_excitation="buchanan")
    assert (lo == 0.0).all() and (hi == 1.0).all()  # muscle-only model


@pytest.mark.parametrize("env_id", [_POSE, _REACH])
def test_cpu_default_is_sigmoid_on_minus_one_one(env_id: str) -> None:
    env = make_env(env_id).unwrapped
    env.reset(seed=0)
    assert env.muscle_excitation == "sigmoid"
    np.testing.assert_array_equal(env.action_space.low, -1.0)
    np.testing.assert_array_equal(env.action_space.high, 1.0)
    action = np.linspace(-1.0, 1.0, env.model.nu).astype(np.float32)
    env.step(action)
    expected = np.asarray(action, dtype=np.float64).copy()
    expected[env._muscle_act_ind] = sigmoid_muscle_activation(
        action[env._muscle_act_ind].astype(np.float32), np
    )
    np.testing.assert_allclose(env.data.ctrl, expected, atol=1e-6)


def test_cpu_walk_default_stays_linear_on_zero_one() -> None:
    env = make_env(_WALK).unwrapped
    assert env.muscle_excitation == "linear"
    np.testing.assert_array_equal(env.action_space.low, 0.0)
    np.testing.assert_array_equal(env.action_space.high, 1.0)
    env.reset(seed=0)
    action = np.linspace(0.0, 1.0, env.model.nu).astype(np.float32)
    env.step(action)
    np.testing.assert_allclose(env.data.ctrl, action, atol=1e-6)


@pytest.mark.parametrize("env_id", [_POSE, _REACH, _WALK])
def test_cpu_opt_in_buchanan(env_id: str) -> None:
    env = make_env(env_id, muscle_excitation="buchanan").unwrapped
    env.reset(seed=0)
    assert env.muscle_excitation == "buchanan"
    np.testing.assert_array_equal(env.action_space.low, 0.0)
    np.testing.assert_array_equal(env.action_space.high, 1.0)
    action = np.linspace(0.0, 1.0, env.model.nu).astype(np.float32)
    env.step(action)
    # ctrl is the Buchanan map of the action (rest and full excitation are exact).
    np.testing.assert_allclose(
        env.data.ctrl, buchanan_excitation(action.astype(np.float64), np), atol=1e-6
    )
    assert env.data.ctrl[0] == 0.0


def test_cpu_opt_in_shape_parameter_and_validation() -> None:
    env = make_env(_POSE, muscle_excitation="buchanan", buchanan_shape_A=-1.0).unwrapped
    env.reset(seed=0)
    action = np.full(env.action_space.shape, 0.5, np.float32)
    env.step(action)
    np.testing.assert_allclose(
        env.data.ctrl, buchanan_excitation(0.5, np, shape_A=-1.0), atol=1e-6
    )
    with pytest.raises(ValueError, match="muscle_excitation"):
        make_env(_POSE, muscle_excitation="bogus")


def test_manifest_contract_unchanged_by_default_and_records_non_default_map() -> None:
    from myosuite.utils.checkpoint_manifest import contract_from_env

    assert "action_mapping" not in contract_from_env(make_env(_POSE))
    assert "action_mapping" not in contract_from_env(make_env(_WALK))
    opt = contract_from_env(make_env(_POSE, muscle_excitation="buchanan"))
    assert opt["action_mapping"] == {"mode": "buchanan", "shape_A": -2.0}
    walk = contract_from_env(make_env(_WALK, muscle_excitation="sigmoid"))
    assert walk["action_mapping"] == {"mode": "sigmoid"}
    pose = contract_from_env(make_env(_POSE, muscle_excitation="linear"))
    assert pose["action_mapping"] == {"mode": "linear"}
    # The deployment manifest carries the same map, so playback on another map fails.
    from myosuite.utils.deployment_manifest import env_deployment_manifest

    default_iface = env_deployment_manifest(make_env(_POSE))["interface"]
    opt_iface = env_deployment_manifest(make_env(_POSE, muscle_excitation="buchanan"))[
        "interface"
    ]
    assert default_iface["action_mapping"] is None
    assert opt_iface["action_mapping"] == {"mode": "buchanan", "shape_A": -2.0}
    mimic = "myoMimicFullbody-v0"
    assert "action_mapping" not in contract_from_env(make_env(mimic))
    opt_mimic = contract_from_env(make_env(mimic, muscle_excitation="buchanan"))
    assert opt_mimic["action_mapping"]["mode"] == "buchanan"


def test_opt_in_rejected_without_normalized_actions_or_a_selectable_map() -> None:
    with pytest.raises(ValueError, match="normalize_act"):
        make_env(_POSE, normalize_act=False, muscle_excitation="buchanan")
    with pytest.raises(ValueError, match="buchanan_shape_A"):
        make_env(_POSE, buchanan_shape_A=-1.0)
    with pytest.raises(TypeError, match="selectable muscle action map"):
        make_env("myoLegDirectionalForward-v0", muscle_excitation="buchanan")


# ---------------------------------------------------------------------------
# mjlab twin
# ---------------------------------------------------------------------------

_OPT_IN = "myoElbowPose1D6MBuchananTest-v0"


@pytest.fixture(scope="module")
def buchanan_id() -> Iterator[str]:
    """A CPU registration of the elbow pose task that opts into the Buchanan map."""
    spec = gym.spec(_POSE)
    registry.register_env(
        env_id=_OPT_IN,
        entry_point=spec.entry_point,
        max_episode_steps=spec.max_episode_steps,
        kwargs={**spec.kwargs, "muscle_excitation": "buchanan"},
    )
    yield _OPT_IN
    gym.registry.pop(_OPT_IN, None)


@pytest.mark.tier2
def test_mjlab_cfg_default_and_opt_in(buchanan_id: str) -> None:
    pytest.importorskip("mjlab")
    from myosuite.envs.myo.backends.mjlab.tasks.pose.config.elbow.env_cfgs import (
        elbow_pose_env_cfg,
    )

    default = elbow_pose_env_cfg(_POSE).actions["muscles"]
    assert default.excitation_mode == "sigmoid"
    opt = elbow_pose_env_cfg(buchanan_id).actions["muscles"]
    assert opt.excitation_mode == "buchanan"


@pytest.mark.tier2
def test_mjlab_walk_default_stays_linear() -> None:
    pytest.importorskip("mjlab")
    from myosuite.envs.myo.backends.mjlab.tasks.cpu_reference import (
        action_cfg,
        cpu_task_spec,
    )

    cfg = action_cfg(
        cpu_task_spec(_WALK), "robot", action_range=(0.0, 1.0), muscle_sigmoid=False
    )
    assert cfg.excitation_mode == "linear" and cfg.action_range == (0.0, 1.0)


@pytest.mark.tier2
def test_mjlab_walk_sigmoid_opt_in_uses_the_cpu_action_space() -> None:
    """A CPU walk registered with the sigmoid map gets its [-1, 1] twin range."""
    pytest.importorskip("mjlab")
    from myosuite.envs.myo.backends.mjlab.tasks.cpu_reference import (
        action_cfg,
        cpu_task_spec,
    )

    spec = gym.spec(_WALK)
    env_id = "myoLegWalkSigmoidTest-v0"
    registry.register_env(
        env_id=env_id,
        entry_point=spec.entry_point,
        max_episode_steps=spec.max_episode_steps,
        kwargs={**spec.kwargs, "muscle_excitation": "sigmoid"},
    )
    try:
        assert make_env(env_id).unwrapped.action_space.low.min() == -1.0
        cfg = action_cfg(
            cpu_task_spec(env_id),
            "robot",
            action_range=(0.0, 1.0),
            muscle_sigmoid=False,
        )
        assert cfg.excitation_mode == "sigmoid" and cfg.action_range == (-1.0, 1.0)
    finally:
        gym.registry.pop(env_id, None)


@pytest.mark.tier2
def test_mjlab_table_tennis_default_and_opt_in() -> None:
    pytest.importorskip("mjlab")
    import dataclasses

    from myosuite.envs.myo.backends.mjlab.configs.table_tennis_cfg import (
        TableTennisCfg,
    )
    from myosuite.envs.myo.backends.mjlab.register_mjlab_tabletennis import (
        make_table_tennis_mjlab_env_cfg,
    )

    base = TableTennisCfg.p0()
    default = make_table_tennis_mjlab_env_cfg(base).actions["ctrl"]
    assert default.muscle_excitation == "sigmoid"
    opt_cfg = dataclasses.replace(base, muscle_excitation="buchanan")
    assert make_table_tennis_mjlab_env_cfg(opt_cfg).actions[
        "ctrl"
    ].muscle_excitation == ("buchanan")


@pytest.mark.tier2
def test_mjlab_twin_matches_cpu_opt_in(buchanan_id: str) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("mjlab")
    from mjlab.envs import ManagerBasedRlEnv

    from myosuite.envs.myo.backends.mjlab.tasks.pose.config.elbow.env_cfgs import (
        elbow_pose_env_cfg,
    )

    cfg = elbow_pose_env_cfg(buchanan_id)
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    env.reset()
    term = env.action_manager.get_term("muscles")
    actions = torch.tensor([[0.0, 0.25, 0.5, 0.75, 1.0, 2.0]] * 2)[:, : term.action_dim]
    term.process_actions(actions)
    expected = buchanan_excitation(actions.clamp(0.0, 1.0), torch)
    torch.testing.assert_close(term.processed_action, expected)
    env.close()


def _checkpoint_dir(tmp_path, **env_kwargs):
    from myosuite.utils.checkpoint_manifest import write_manifest

    tmp_path.mkdir(parents=True)
    env = make_env(_POSE, **env_kwargs)
    write_manifest(tmp_path, _POSE, env=env)
    return tmp_path


def test_check_contract_matches_the_env_of_the_recorded_map(tmp_path) -> None:
    import warnings

    from myosuite.utils.checkpoint_manifest import check_contract

    buchanan = _checkpoint_dir(tmp_path / "b", **{"muscle_excitation": "buchanan"})
    default = _checkpoint_dir(tmp_path / "d")
    kw = {"muscle_excitation": "buchanan"}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_contract(_POSE, buchanan, env_kwargs=kw) is True
        assert check_contract(_POSE, default) is True
    # A mismatch in either direction still warns.
    with pytest.warns(UserWarning, match="action map"):
        assert check_contract(_POSE, buchanan) is False
    with pytest.warns(UserWarning, match="action map"):
        assert check_contract(_POSE, default, env_kwargs=kw) is False


def test_mjlab_rebuild_applies_the_cpu_kwarg_validation() -> None:
    """The twin path of an env without a selectable map rejects the kwarg, as CPU does."""
    pytest.importorskip("mjlab")
    from myosuite.envs.myo.backends.mjlab.tasks.cpu_reference import (
        cpu_task_spec,
        feature_overrides,
    )

    with feature_overrides(task_kwargs={"muscle_excitation": "buchanan"}):
        with pytest.raises(TypeError, match="selectable muscle action map"):
            cpu_task_spec("myoMimic-v0")
        with pytest.raises(TypeError, match="selectable muscle action map"):
            cpu_task_spec("myoFullBodyWaypoint-v0")
        assert cpu_task_spec(_POSE).kwargs["muscle_excitation"] == "buchanan"
    with feature_overrides(task_kwargs={"buchanan_shape_A": -1.0}):
        with pytest.raises(ValueError, match="buchanan_shape_A"):
            cpu_task_spec(_POSE)
    with feature_overrides(
        task_kwargs={"muscle_excitation": "buchanan", "normalize_act": False}
    ):
        with pytest.raises(ValueError, match="normalize_act"):
            cpu_task_spec(_POSE)


def test_term_configs_reject_the_opt_in_without_normalization() -> None:
    from myosuite.terms.base_action import MuscleActionTermCfg

    with pytest.raises(ValueError, match="normalize"):
        MuscleActionTermCfg(normalize=False, muscle_excitation="buchanan")
    MuscleActionTermCfg(normalize=False)  # the default stays valid
    pytest.importorskip("mjlab")
    from myosuite.envs.myo.backends.mjlab.tasks.mdp.actions import MyoActionCfg

    with pytest.raises(ValueError, match="normalize_act"):
        MyoActionCfg(
            entity_name="robot", normalize_act=False, muscle_excitation="buchanan"
        )
