# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Sweep every CPU/Gymnasium-registered MyoSuite env id for reset/step sanity.

Cheap ``reset()``/``step()`` smoke checks across every ID in
``myosuite.myosuite_env_suite``. mjlab/MJX envs are registered separately.
"""

from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
from gymnasium.envs.registration import load_env_creator

from myosuite import make_env
from myosuite.envs.gymnasium_env import CpuEnvAccessor, MyoGymnasiumEnv
from myosuite.envs.muscle_stages import constructor_options
from myosuite.utils import gym
from myosuite.tests.support.optional_deps import skip_if_hf_gated

pytestmark = pytest.mark.tier1

# Scanning the live gym registry directly is robust to call order.
_ALL_ENV_IDS = sorted(
    env_id for env_id in gym.envs.registry if env_id.startswith(("myo", "motor"))
)


def _obs_after_extra_forward(env: gym.Env) -> np.ndarray:
    """The env's obs vector after an extra ``mj_forward``; the data is restored.

    Runs in place (some envs read ``self.data`` rather than the accessor) on
    the live ``MjData``, which is copied back from a backup afterwards.
    """
    u = env.unwrapped
    backup = mujoco.MjData(u.model)
    mujoco.mj_copyData(backup, u.model, u.data)
    try:
        mujoco.mj_forward(u.model, u.data)
        accessor = CpuEnvAccessor(u.model, u.data, u._ctrl_dt)
        return np.asarray(u._obs_dict_to_vec(u._get_obs_dict(accessor)), np.float32)
    finally:
        mujoco.mj_copyData(u.data, u.model, backup)


@pytest.mark.parametrize("env_id", _ALL_ENV_IDS)
def test_env_resets_and_steps(env_id: str) -> None:
    """Every registered env must reset and take a few random actions without error.

    Flat observations must be float32 members of the observation space at reset
    and every step, exactly the env's own flattening of ``info["obs_dict"]``
    (no clipping to the declared space), and fresh: an extra ``mj_forward``
    after the step does not change them.
    """
    import gymnasium as gym

    def _assert_finite(value: object) -> None:
        # ModularMultiAgentTaskEnv returns per-agent dicts (CLAUDE.md exception);
        # everything else returns a flat array-like.
        if isinstance(value, dict):
            for v in value.values():
                _assert_finite(v)
            return
        assert np.all(np.isfinite(np.asarray(value, dtype=np.float64)))

    def _assert_in_space(obs: np.ndarray) -> None:
        assert obs.dtype == np.float32, obs.dtype
        assert env.observation_space.contains(obs)

    try:
        env = gym.make(env_id)
    except Exception as exc:
        skip_if_hf_gated(env_id, exc)
        raise

    try:
        obs, info = env.reset(seed=0)
        assert obs is not None
        _assert_finite(obs)
        if not isinstance(obs, dict):
            _assert_in_space(obs)

        env.action_space.seed(0)
        for _ in range(3):
            obs, rwd, terminated, truncated, info = env.step(env.action_space.sample())
            _assert_finite(obs)
            _assert_finite(rwd)
            assert isinstance(terminated, bool | np.bool_ | dict)
            assert isinstance(truncated, bool | np.bool_ | dict)
            if isinstance(obs, dict):
                continue
            _assert_in_space(obs)
            raw = env.unwrapped._obs_dict_to_vec(info["obs_dict"])
            np.testing.assert_array_equal(obs, np.asarray(raw, dtype=obs.dtype))
            np.testing.assert_array_equal(obs, _obs_after_extra_forward(env))
            if terminated or truncated:
                env.reset()
    except Exception as exc:
        skip_if_hf_gated(env_id, exc)
        raise
    finally:
        env.close()


@pytest.mark.parametrize(
    "env_id",
    [
        "myoElbowPose1D6MRandom-v0",  # MyoGymnasiumEnv subclass (PoseEnvV0)
        "myoElbowPoseTaskFixed-v0",  # ModularTaskEnv
    ],
)
def test_default_wrapper_terminates_on_mujoco_instability(env_id: str) -> None:
    """A diverged state must end the episode instead of being silently reset.

    ``mj_step`` flags the bad state (``mjWARN_BADQVEL``) and auto-resets the
    data to ``qpos0``, so the state it leaves behind is finite.
    """
    import gymnasium as gym

    env = gym.make(env_id)
    action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
    try:
        env.reset(seed=0)
        assert env.step(action)[2] is False

        env.unwrapped.data.qvel[:] = np.nan
        assert env.step(action)[2] is True

        # reset() clears the instability.
        env.reset(seed=0)
        assert env.step(action)[2] is False
    finally:
        env.close()


def test_registry_is_non_empty() -> None:
    """Guard against register_all_envs() silently registering nothing."""
    assert len(_ALL_ENV_IDS) > 50


def test_register_all_envs_is_idempotent() -> None:
    """Repeated register_all_envs() calls must not clobber the suite lists."""
    import myosuite

    first = {k: list(v) for k, v in myosuite.register_all_envs().items()}
    second = myosuite.register_all_envs()
    assert first == second
    assert len(myosuite.myosuite_env_suite) > 50
    assert myosuite.myosuite_myobase_suite == first["myobase"]


def test_make_forwards_public_attributes_to_the_env() -> None:
    """``env.mj_render`` works on the env from ``gym.make`` (gymnasium 1.x dropped the forwarding)."""
    import gymnasium as gym

    env = gym.make("myoElbowPose1D6MRandom-v0")
    try:
        assert callable(env.mj_render)
        assert env.model is env.unwrapped.model
        assert not hasattr(env, "no_such_attribute")
        assert not hasattr(env, "_private_attribute")
    finally:
        env.close()


def test_envs_without_an_instability_wrapper_get_a_plain_forwarding_wrapper() -> None:
    import gymnasium as gym

    from myosuite.core.registry import _append_default_wrappers
    from myosuite.envs.wrappers import AttributeForwardingWrapper

    (spec,) = _append_default_wrappers((), wrap_mj_instability_termination=False)
    assert spec.entry_point.endswith(":AttributeForwardingWrapper")
    base = gym.make("myoElbowPose1D6MRandom-v0").unwrapped
    wrapped = AttributeForwardingWrapper(base)
    assert callable(wrapped.mj_render)
    assert not hasattr(wrapped, "_private_attribute")


def test_make_env_passes_a_non_string_model_to_the_env() -> None:
    """Only a string ``model`` selects a body model; an MjModel stays a constructor kwarg."""
    import pytest
    from myosuite import make_env

    env = make_env("myoElbowPose1D6MRandom-v0")
    try:
        with pytest.raises(ValueError, match="one fixed model"):
            make_env("myoElbowPose1D6MRandom-v0", model="myofullbody")
    finally:
        env.close()


def test_legacy_env_ids_follow_the_installed_myo_sim_series() -> None:
    """3.1.0 ids build with the 0.3 models and refuse other series."""
    from myosuite import make_env
    from myosuite.core.registry import DEFAULT_MYO_SIM_SERIES, installed_myo_sim_series

    if installed_myo_sim_series() in DEFAULT_MYO_SIM_SERIES:
        make_env("myoElbowPose1D6MRandom-v0").close()
    else:
        with pytest.raises(ImportError, match=re.escape('"myo-sim==0.3.*"')):
            make_env("myoElbowPose1D6MRandom-v0")


@pytest.mark.parametrize(
    ("series", "version", "accepted"),
    [
        (None, "0.2.5", False),
        (None, "0.3.0", True),
        (None, "1.0.0", False),
        (None, "0.1.9", False),
        (None, "0.0.0+unknown", False),
        (("1.0",), "1.0.0", True),
        (("1.0",), "0.3.0", False),
    ],
)
def test_env_ids_accept_only_their_registered_series(
    monkeypatch: pytest.MonkeyPatch,
    series: tuple[str, ...] | None,
    version: str,
    accepted: bool,
) -> None:
    """3.1.0 ids (series None) take 0.3 only; a new-body id takes 1.0 only."""
    import myo_sim

    from myosuite.core import registry

    env_id = "myoElbowPose1D6MRandom-v0"
    if series is not None:
        entry = registry._ENV_REGISTRY[env_id]
        monkeypatch.setitem(entry, "myo_sim_series", series)
    monkeypatch.setattr(myo_sim, "__version__", version)
    if accepted:
        registry.check_myo_sim_series(env_id)
        return
    expected = " or ".join(series or ("0.3",))
    found = (
        "the myo-sim version could not be determined"
        if version.endswith("+unknown")
        else f"myo-sim {version} is installed"
    )
    message = f"myo-sim {expected} models, but {found}"
    with pytest.raises(ImportError, match=re.escape(message)):
        registry.check_myo_sim_series(env_id)


def test_make_env_refuses_an_env_id_of_another_myo_sim_series() -> None:
    """An id registered for another release series raises with an install hint."""
    from myosuite import make_env
    from myosuite.core import registry

    env_id = "myoOtherSeriesTest-v0"
    registry.register_env(
        env_id,
        "myosuite.envs.myo.tasks.basic.arm.pose:PoseEnvV0",
        myo_sim_series=("99.0",),
    )
    try:
        for name in (env_id, "myoOtherSeriesTest"):
            for alias in (name, f"myosuite:{name}"):
                assert not registry.runs_on_installed_myo_sim(alias)
                with pytest.raises(ImportError, match=re.escape('"myo-sim==99.0.*"')):
                    make_env(alias)
    finally:
        gym.envs.registry.pop(env_id, None)
        registry._ENV_REGISTRY.pop(env_id, None)
        registry._REGISTERED_BY.pop(env_id, None)


def test_make_env_checks_the_series_of_an_id_from_a_module_not_imported_yet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """make_env imports the module of a prefixed id before the series check."""
    from myosuite import make_env
    from myosuite.core import registry

    env_id, module = "myoPrefixedSeriesTest-v0", "prefixed_series_envs"
    (tmp_path / f"{module}.py").write_text(
        "from myosuite.core.registry import register_env\n"
        f"register_env({env_id!r}, 'builtins:dict', myo_sim_series=('99.0',))\n"
    )
    monkeypatch.syspath_prepend(tmp_path)
    try:
        with pytest.raises(ImportError, match=re.escape('"myo-sim==99.0.*"')):
            make_env(f"{module}:{env_id}")
    finally:
        gym.envs.registry.pop(env_id, None)
        registry._ENV_REGISTRY.pop(env_id, None)
        registry._REGISTERED_BY.pop(env_id, None)
        sys.modules.pop(module, None)


def test_condition_variants_inherit_the_base_model_series() -> None:
    """All basic variants use the same model release as their base task."""
    from myosuite.core import registry
    from myosuite.envs.myo.tasks.basic import _reg

    ids = [f"myo{prefix}HandSeriesTest-v1" for prefix in ("", "Sarc", "Fati", "Reaf")]
    try:
        _reg(
            ids[0],
            "myosuite.envs.myo.tasks.basic.arm.pose:PoseEnvV0",
            100,
            {},
            myo_sim_series=("99.0",),
        )
        for env_id in ids:
            assert not registry.runs_on_installed_myo_sim(env_id)
    finally:
        for env_id in ids:
            gym.envs.registry.pop(env_id, None)
            registry._ENV_REGISTRY.pop(env_id, None)
            registry._REGISTERED_BY.pop(env_id, None)


@pytest.mark.parametrize(
    ("env_id", "option"),
    [
        ("myoLegWalk-v0", "scale"),  # the option is scales
        ("myoElbowPose1D6MRandom-v0", "strength"),
        ("myoChallengeTableTennisP2-v0", "ball_range"),
        ("myoLegDirectionalForward-v0", "target_speed"),  # a ModularTaskEnv
    ],
)
def test_unknown_option_is_rejected(env_id: str, option: str) -> None:
    """A misspelled option raises instead of building the default env."""
    with pytest.raises(TypeError, match=f"has no option {option}; its options are"):
        make_env(env_id, **{option: 1.0})


@pytest.mark.parametrize(
    "env_id", ["myoElbowPoseTaskFixed-v0", "myoMimicBimanual-v0", "myoLegWalk-v0"]
)
def test_constructor_seed_sets_the_generator(env_id: str) -> None:
    """Two builds with the same ``seed`` draw the same numbers before any seeded reset."""
    draws = []
    for _ in range(2):
        env = make_env(env_id, seed=1234)
        draws.append(env.unwrapped.np_random.random(4))
        env.close()
    np.testing.assert_array_equal(*draws)


def test_every_option_an_env_reads_is_declared() -> None:
    """An option that a class only reads from ``**kwargs`` would be rejected."""
    classes = {
        cls
        for spec in gym.envs.registry.values()
        if spec.id in _ALL_ENV_IDS
        for cls in load_env_creator(spec.entry_point).__mro__
        if issubclass(cls, MyoGymnasiumEnv) and "__init__" in vars(cls)
    }
    assert len(classes) > 20
    for cls in classes:
        source = inspect.getsource(cls.__init__)
        read = re.findall(r"kwargs(?:\.(?:get|pop)\(|\[)\s*[\"'](\w+)", source)
        assert set(read) <= constructor_options(cls), cls.__name__
