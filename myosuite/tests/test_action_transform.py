# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Selectable ``action_transform`` and the opt-in Buchanan transform; the default stays unchanged."""

from __future__ import annotations

import functools
import pickle
from collections.abc import Iterator

import gymnasium as gym
import numpy as np
import pytest

import myosuite  # noqa: F401
from myosuite import make_env
from myosuite.biomechanics.effort import muscle_saturation_bounds
from myosuite.core import registry
from myosuite.terms.base_action import (
    ACTION_TRANSFORMS,
    MuscleActionTerm,
    MuscleActionTermCfg,
    action_transform_range,
    buchanan_excitation,
    inverse_buchanan_excitation,
    linear_excitation,
    muscle_normalize_action,
    normalized_action_bounds,
    resolve_action_transform,
    sigmoid_muscle_activation,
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


def test_registry_and_ranges() -> None:
    a = np.linspace(-1.0, 1.0, 9)
    assert resolve_action_transform("sigmoid") is sigmoid_muscle_activation
    np.testing.assert_array_equal(
        ACTION_TRANSFORMS["sigmoid"](a, np), sigmoid_muscle_activation(a, np)
    )
    np.testing.assert_allclose(linear_excitation(a, np), np.clip(a, 0.0, 1.0))
    assert action_transform_range("sigmoid") == (-1.0, 1.0)
    for other in ("linear", "buchanan", functools.partial(buchanan_excitation)):
        assert action_transform_range(other) == (0.0, 1.0)
    sigmoid = functools.partial(sigmoid_muscle_activation)
    assert action_transform_range(sigmoid) == (-1.0, 1.0)


def _bad_shape(action, xp):
    return xp.zeros(3)


@pytest.mark.parametrize(
    "bad, error, match",
    [
        ("bogus", ValueError, "action_transform"),
        (3, TypeError, "name or a callable"),
        (lambda a, xp: a * 2.0, ValueError, "in \\[0, 1\\]"),
        (lambda a, xp: xp.log(a), ValueError, "finite"),
        (_bad_shape, ValueError, "shape"),
        (
            functools.partial(buchanan_excitation, shape_A=float("nan")),
            ValueError,
            "finite",
        ),
        (
            functools.partial(buchanan_excitation, shape_A=1e4),
            ValueError,
            "action_transform",
        ),
    ],
)
def test_resolve_rejects_invalid_transforms(bad, error, match) -> None:
    with pytest.raises(error, match=match):
        resolve_action_transform(bad)


def test_muscle_normalize_action_is_sigmoid() -> None:
    from myosuite.envs.gymnasium_env import CpuEnvAccessor
    import mujoco

    model = mujoco.MjModel.from_xml_string("<mujoco/>")
    acc = CpuEnvAccessor(model, mujoco.MjData(model), ctrl_dt=0.002)
    a = np.array([-1.0, 0.0, 0.5, 1.0])
    np.testing.assert_array_equal(
        muscle_normalize_action(acc, a), sigmoid_muscle_activation(a, np)
    )


@pytest.mark.parametrize("margin", [0.01, 0.05, 0.2])
def test_saturation_bounds_by_bisection(margin: float) -> None:
    for transform in ("buchanan", functools.partial(buchanan_excitation, shape_A=-1.0)):
        lo, hi = muscle_saturation_bounds(action_transform=transform, margin=margin)
        fn = resolve_action_transform(transform)
        np.testing.assert_allclose(
            fn(np.array([lo, hi]), np), [margin, 1.0 - margin], rtol=1e-9
        )
    # The released keyword keeps its meaning and the closed forms are exact.
    assert muscle_saturation_bounds(sigmoid=True) == muscle_saturation_bounds(
        action_transform="sigmoid"
    )
    assert muscle_saturation_bounds(sigmoid=False) == muscle_saturation_bounds(
        action_transform="linear"
    )
    with pytest.raises(ValueError, match="not both"):
        muscle_saturation_bounds(sigmoid=True, action_transform="linear")


def test_normalized_action_bounds() -> None:
    env = make_env(_POSE).unwrapped
    lo, hi = normalized_action_bounds(env.model, action_transform="sigmoid")
    assert (lo == -1.0).all() and (hi == 1.0).all()
    lo, hi = normalized_action_bounds(env.model, action_transform="buchanan")
    assert (lo == 0.0).all() and (hi == 1.0).all()  # muscle-only model


@pytest.mark.parametrize("env_id", [_POSE, _REACH])
def test_cpu_default_is_sigmoid_on_minus_one_one(env_id: str) -> None:
    env = make_env(env_id).unwrapped
    env.reset(seed=0)
    assert env.action_transform == "sigmoid"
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
    assert env.action_transform == "linear"
    np.testing.assert_array_equal(env.action_space.low, 0.0)
    np.testing.assert_array_equal(env.action_space.high, 1.0)
    env.reset(seed=0)
    action = np.linspace(0.0, 1.0, env.model.nu).astype(np.float32)
    env.step(action)
    np.testing.assert_allclose(env.data.ctrl, action, atol=1e-6)


@pytest.mark.parametrize("env_id", [_POSE, _REACH, _WALK])
def test_cpu_opt_in_buchanan(env_id: str) -> None:
    env = make_env(env_id, action_transform="buchanan").unwrapped
    env.reset(seed=0)
    assert env.action_transform == "buchanan"
    np.testing.assert_array_equal(env.action_space.low, 0.0)
    np.testing.assert_array_equal(env.action_space.high, 1.0)
    action = np.linspace(0.0, 1.0, env.model.nu).astype(np.float32)
    env.step(action)
    # ctrl is the Buchanan map of the action (rest and full excitation are exact).
    np.testing.assert_allclose(
        env.data.ctrl, buchanan_excitation(action.astype(np.float64), np), atol=1e-6
    )
    assert env.data.ctrl[0] == 0.0


def test_cpu_partial_transform_pickles_and_validates() -> None:
    transform = functools.partial(buchanan_excitation, shape_A=-1.0)
    env = make_env(_POSE, action_transform=transform).unwrapped
    env.reset(seed=0)
    action = np.full(env.action_space.shape, 0.5, np.float32)
    env.step(action)
    np.testing.assert_allclose(
        env.data.ctrl, buchanan_excitation(0.5, np, shape_A=-1.0), atol=1e-6
    )
    clone = pickle.loads(pickle.dumps(env))
    assert clone.action_transform.keywords == transform.keywords
    with pytest.raises(ValueError, match="action_transform"):
        make_env(_POSE, action_transform="bogus")
    with pytest.raises(ValueError, match="finite"):
        make_env(
            _POSE,
            action_transform=functools.partial(
                buchanan_excitation, shape_A=float("inf")
            ),
        )


def test_manifest_contract_unchanged_by_default_and_records_non_default_transform() -> (
    None
):
    from myosuite.utils.checkpoint_manifest import contract_from_env

    assert "action_mapping" not in contract_from_env(make_env(_POSE))
    assert "action_mapping" not in contract_from_env(make_env(_WALK))
    buchanan = {"transform": "buchanan", "shape_A": -2.0}
    # A name, the bare function and partials with the default describe the same map.
    for transform in (
        "buchanan",
        buchanan_excitation,
        functools.partial(buchanan_excitation),
        functools.partial(buchanan_excitation, shape_A=-2.0),
    ):
        opt = contract_from_env(make_env(_POSE, action_transform=transform))
        assert opt["action_mapping"] == buchanan
    other = functools.partial(buchanan_excitation, shape_A=-1.5)
    assert contract_from_env(make_env(_POSE, action_transform=other))[
        "action_mapping"
    ] == {"transform": "buchanan", "shape_A": -1.5}
    walk = contract_from_env(make_env(_WALK, action_transform="sigmoid"))
    assert walk["action_mapping"] == {"transform": "sigmoid"}
    pose = contract_from_env(make_env(_POSE, action_transform="linear"))
    assert pose["action_mapping"] == {"transform": "linear"}
    # The default transform spelled out is the default contract.
    assert "action_mapping" not in contract_from_env(
        make_env(_WALK, action_transform=linear_excitation)
    )
    # The deployment manifest carries the same map, so playback on another map fails.
    from myosuite.utils.deployment_manifest import env_deployment_manifest

    default_iface = env_deployment_manifest(make_env(_POSE))["interface"]
    opt_iface = env_deployment_manifest(make_env(_POSE, action_transform="buchanan"))[
        "interface"
    ]
    assert default_iface["action_mapping"] is None
    assert opt_iface["action_mapping"] == buchanan
    mimic = "myoMimicFullbody-v0"
    assert "action_mapping" not in contract_from_env(make_env(mimic))
    opt_mimic = contract_from_env(make_env(mimic, action_transform="buchanan"))
    assert opt_mimic["action_mapping"]["transform"] == "buchanan"


def test_contract_rejects_transforms_it_cannot_record() -> None:
    from myosuite.utils.checkpoint_manifest import describe_action_transform

    def local(action, xp):
        return xp.clip(action, 0.0, 1.0)

    for bad in (lambda a, xp: xp.clip(a, 0.0, 1.0), local):
        with pytest.raises(ValueError, match="cannot be recorded"):
            describe_action_transform(bad)
    with pytest.raises(ValueError, match="positional"):
        describe_action_transform(functools.partial(_scaled, 1.0))
    custom = describe_action_transform(linear_excitation)
    assert custom == {"transform": "linear"}
    assert describe_action_transform(_module_level) == {
        "transform": f"{__name__}:_module_level"
    }
    env = make_env(_POSE, action_transform=lambda a, xp: xp.clip(a, 0.0, 1.0))
    from myosuite.utils.checkpoint_manifest import contract_from_env

    with pytest.raises(ValueError, match="cannot be recorded"):
        contract_from_env(env)


def _scaled(k, action, xp):
    return k * xp.clip(action, 0.0, 1.0)


def _module_level(action, xp):
    return xp.clip(action, 0.0, 1.0)


def test_opt_in_rejected_without_normalized_actions_or_a_selectable_transform() -> None:
    with pytest.raises(ValueError, match="normalize_act"):
        make_env(_POSE, normalize_act=False, action_transform="buchanan")
    with pytest.raises(TypeError, match="selectable action transform"):
        make_env("myoLegDirectionalForward-v0", action_transform="buchanan")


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
        kwargs={**spec.kwargs, "action_transform": "buchanan"},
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
    assert default.effective_action_transform == "sigmoid"
    opt = elbow_pose_env_cfg(buchanan_id).actions["muscles"]
    assert opt.effective_action_transform == "buchanan"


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
    assert cfg.effective_action_transform == "linear"
    assert cfg.action_range == (0.0, 1.0)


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
        kwargs={**spec.kwargs, "action_transform": "sigmoid"},
    )
    try:
        assert make_env(env_id).unwrapped.action_space.low.min() == -1.0
        cfg = action_cfg(
            cpu_task_spec(env_id),
            "robot",
            action_range=(0.0, 1.0),
            muscle_sigmoid=False,
        )
        assert cfg.effective_action_transform == "sigmoid"
        assert cfg.action_range == (-1.0, 1.0)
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
    assert default.action_transform == "sigmoid"
    opt_cfg = dataclasses.replace(base, action_transform="buchanan")
    assert (
        make_table_tennis_mjlab_env_cfg(opt_cfg).actions["ctrl"].action_transform
        == "buchanan"
    )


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

    buchanan = _checkpoint_dir(tmp_path / "b", **{"action_transform": "buchanan"})
    default = _checkpoint_dir(tmp_path / "d")
    kw = {"action_transform": "buchanan"}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_contract(_POSE, buchanan, env_kwargs=kw) is True
        assert check_contract(_POSE, default) is True
    # A mismatch in either direction still warns.
    with pytest.warns(UserWarning, match="action transform"):
        assert check_contract(_POSE, buchanan) is False
    with pytest.warns(UserWarning, match="action transform"):
        assert check_contract(_POSE, default, env_kwargs=kw) is False


def test_mjlab_rebuild_applies_the_cpu_kwarg_validation() -> None:
    """The twin path of an env without a selectable transform rejects the kwarg, as CPU does."""
    pytest.importorskip("mjlab")
    from myosuite.envs.myo.backends.mjlab.tasks.cpu_reference import (
        cpu_task_spec,
        feature_overrides,
    )

    with feature_overrides(task_kwargs={"action_transform": "buchanan"}):
        with pytest.raises(TypeError, match="selectable action transform"):
            cpu_task_spec("myoMimic-v0")
        with pytest.raises(TypeError, match="selectable action transform"):
            cpu_task_spec("myoFullBodyWaypoint-v0")
        assert cpu_task_spec(_POSE).kwargs["action_transform"] == "buchanan"
    with feature_overrides(task_kwargs={"action_transform": "bogus"}):
        with pytest.raises(ValueError, match="action_transform"):
            cpu_task_spec(_POSE)
    with feature_overrides(
        task_kwargs={"action_transform": "buchanan", "normalize_act": False}
    ):
        with pytest.raises(ValueError, match="normalize_act"):
            cpu_task_spec(_POSE)


@pytest.mark.tier2
def test_make_env_mjlab_passes_action_transform_to_the_twin() -> None:
    pytest.importorskip("mjlab")
    from myosuite.envs.myo.backends.mjlab.tasks.registration import rebuild_twin_cfg

    transform = functools.partial(buchanan_excitation, shape_A=-1.5)
    cfg = rebuild_twin_cfg(_POSE, task_kwargs={"action_transform": transform})
    assert cfg.actions["muscles"].action_transform is transform
    assert rebuild_twin_cfg(_POSE).actions["muscles"].action_transform is None
    env = make_env(_POSE, backend="mjlab", action_transform="buchanan", device="cpu")
    try:
        term = env.unwrapped.action_manager.get_term("muscles")
        assert term.cfg.action_transform == "buchanan"
    finally:
        env.close()


def test_term_configs_reject_the_opt_in_without_normalization() -> None:
    from myosuite.terms.base_action import MuscleActionTermCfg

    with pytest.raises(ValueError, match="normalize"):
        MuscleActionTermCfg(normalize=False, action_transform="buchanan")
    MuscleActionTermCfg(normalize=False)  # the default stays valid
    pytest.importorskip("mjlab")
    from myosuite.envs.myo.backends.mjlab.tasks.mdp.actions import MyoActionCfg

    with pytest.raises(ValueError, match="normalize_act"):
        MyoActionCfg(
            entity_name="robot", normalize_act=False, action_transform="buchanan"
        )


def test_action_transform_rejected_on_a_model_without_muscles() -> None:
    with pytest.raises(ValueError, match="no muscle actuators"):
        make_env("motorFingerPoseFixed-v0", action_transform="buchanan")
    make_env("motorFingerPoseFixed-v0").close()


@pytest.mark.tier2
def test_mjlab_rejects_the_same_action_transforms_as_the_cpu() -> None:
    pytest.importorskip("mjlab")
    with pytest.raises(ValueError, match="no muscle actuators"):
        make_env(
            "motorFingerPoseFixed-v0",
            backend="mjlab",
            action_transform="buchanan",
            device="cpu",
        )
    for backend in ("cpu", "mjlab"):
        with pytest.raises(TypeError, match="must be a name or a callable"):
            make_env(_POSE, backend=backend, action_transform=None)


class _Adapt:
    def __init__(self, k: float) -> None:
        self.k = k

    def scale(self, action, xp):
        return xp.clip(self.k * action, 0.0, 1.0)

    def __call__(self, action, xp):
        return self.scale(action, xp)


def test_contract_rejects_instance_bound_transforms() -> None:
    from myosuite.utils.checkpoint_manifest import describe_action_transform

    with pytest.raises(ValueError, match="bound to an instance"):
        describe_action_transform(_Adapt(0.5).scale)
    with pytest.raises(ValueError, match="bound to an instance"):
        describe_action_transform(_Adapt(1.0).scale)
    with pytest.raises(ValueError, match="callable object"):
        describe_action_transform(_Adapt(0.5))


class _Half:
    factor = 0.5

    @classmethod
    def scale(cls, action, xp):
        return xp.clip(cls.factor * action, 0.0, 1.0)


class _Full(_Half):
    factor = 1.0


def test_contract_records_the_class_a_class_method_is_bound_to() -> None:
    from myosuite.utils.checkpoint_manifest import describe_action_transform

    assert describe_action_transform(_Half.scale) == {
        "transform": f"{__name__}:_Half.scale"
    }
    assert describe_action_transform(_Full.scale) == {
        "transform": f"{__name__}:_Full.scale"
    }
    for bound in (_Half.scale, _Full.scale):
        assert describe_action_transform(
            functools.partial(bound)
        ) == describe_action_transform(bound)


def test_muscle_saturation_bounds_see_through_partials() -> None:
    from myosuite.biomechanics.effort import muscle_saturation_bounds
    from myosuite.terms.base_action import sigmoid_muscle_activation

    named = muscle_saturation_bounds(action_transform=sigmoid_muscle_activation)
    wrapped = muscle_saturation_bounds(
        action_transform=functools.partial(sigmoid_muscle_activation)
    )
    assert wrapped == pytest.approx(named)


def _square(action, xp):
    return action**2


def test_custom_transform_receives_actions_clipped_to_unit_range() -> None:
    """Out-of-range actions reach a callable that does not clip as 0 or 1."""

    class _Entity:
        num_actuators = 3

    class _Env:
        scene = {"robot": _Entity()}

    actions = np.array([-1.0, 0.5, 2.0])
    term = MuscleActionTerm(MuscleActionTermCfg(action_transform=_square), _Env())
    term.process_actions(actions)
    np.testing.assert_allclose(term._processed, [0.0, 0.25, 1.0])

    env = make_env("myoMimicBimanual-v0", action_transform=_square)
    try:
        env.reset(seed=0)
        env.unwrapped._apply_action(np.full(env.action_space.shape, -1.0))
        np.testing.assert_array_equal(env.unwrapped.data.ctrl, 0.0)
    finally:
        env.close()
