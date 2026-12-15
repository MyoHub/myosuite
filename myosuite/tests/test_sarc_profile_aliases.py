# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Tests for generic ``myoSarc*`` deprecated aliases and ``subject_profile`` routing on ``myo_sim`` 0.3."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from myosuite import make_env
from myosuite.core.config import EnvConfig
from myosuite.core.registry import resolve_deprecated_env_alias
from myosuite.physics.compliant_plant import has_compliant_tendons

pytestmark = pytest.mark.tier2


def _has_sarcopenia_75_profile() -> bool:
    try:
        from myo_sim.physics import body_profiles  # type: ignore[import-not-found]
    except ImportError:
        return False
    return "sarcopenia_75" in getattr(body_profiles, "SUBJECT_PROFILES", {})


def _has_mjlab() -> bool:
    try:
        import mjlab  # noqa: F401
    except ImportError:
        return False
    return True


def test_myosarc_alias_resolution_and_challenge_exclusion() -> None:
    """Non-challenge ``myoSarc*`` resolve to ``subject_profile:sarcopenia_75``; challenge IDs stay frozen."""
    assert resolve_deprecated_env_alias("myoSarcLegWalk-v0") == (
        "myoLegWalk-v0",
        "subject_profile:sarcopenia_75",
    )
    assert resolve_deprecated_env_alias("myoSarcLegStandRandom-v0") == (
        "myoLegStandRandom-v0",
        "subject_profile:sarcopenia_75",
    )
    assert resolve_deprecated_env_alias("myoSarcChallengeChaseTagFBP2-v0") is None
    assert resolve_deprecated_env_alias("myoSarcChallengeBaodingP1-v1") is None
    assert resolve_deprecated_env_alias("myoLegWalk-v0") is None


def test_myosarc_warning_without_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fallback warning must reproduce the alias without a subject profile."""
    from myosuite.core import registry

    monkeypatch.setattr(registry, "_has_myo_sim_subject_profile", lambda _: False)
    with pytest.warns(DeprecationWarning, match="myoSarcTorsoPoseFixed-v0") as caught:
        config = registry._apply_deprecated_env_alias(
            EnvConfig("myoSarcTorsoPoseFixed-v0")
        )
    message = str(caught[0].message)
    assert (
        "make_env(EnvConfig('myoTorsoPoseFixed-v0', features=['sarcopenia']))"
        in message
    )
    assert "subject_profile=" not in message
    assert config == EnvConfig("myoTorsoPoseFixed-v0", features=["sarcopenia"])


@pytest.mark.skipif(
    not _has_sarcopenia_75_profile(),
    reason="Requires myo_sim >= 0.3.0 with sarcopenia_75 subject profile",
)
def test_myosarc_emits_deprecation_warning_and_challenge_does_not() -> None:
    """``myoSarcLegWalk-v0`` warns with ``subject_profile='sarcopenia_75'``; challenge IDs do not."""
    with pytest.warns(
        DeprecationWarning,
        match=r"make_env\(EnvConfig\('myoLegWalk-v0', subject_profile='sarcopenia_75'\)\)",
    ):
        env = make_env("myoSarcLegWalk-v0")
    try:
        env.reset(seed=0)
        assert has_compliant_tendons(env.unwrapped.model)
    finally:
        env.close()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        chal = make_env("myoSarcChallengeChaseTagFBP2-v0")
        try:
            dep = [
                str(w.message)
                for w in caught
                if issubclass(w.category, DeprecationWarning)
                and "myoSarcChallengeChaseTagFBP2-v0" in str(w.message)
            ]
            assert dep == []
        finally:
            chal.close()


@pytest.mark.skipif(
    not _has_sarcopenia_75_profile(),
    reason="Requires myo_sim >= 0.3.0 with sarcopenia_75 subject profile",
)
@pytest.mark.parametrize(
    "base_id,alias_id",
    [
        ("myoLegWalk-v0", "myoSarcLegWalk-v0"),
        ("myoLegStandRandom-v0", "myoSarcLegStandRandom-v0"),
        ("myoLegHillyTerrainWalk-v0", "myoSarcLegHillyTerrainWalk-v0"),
    ],
)
def test_sarcopenia_75_profile_scales_compliant_f0_and_steps(
    base_id: str, alias_id: str
) -> None:
    """``myoSarc*`` alias and ``subject_profile='sarcopenia_75'`` match and scale compliant ``F0``."""
    base = make_env(base_id)
    direct = make_env(EnvConfig(base_id, subject_profile="sarcopenia_75"))
    with pytest.warns(DeprecationWarning):
        aliased = make_env(alias_id)
    try:
        base.reset(seed=0)
        direct.reset(seed=0)
        aliased.reset(seed=0)
        m_base = base.unwrapped.model
        m_direct = direct.unwrapped.model
        m_alias = aliased.unwrapped.model
        assert has_compliant_tendons(m_base) and has_compliant_tendons(m_direct)

        dgf = np.isin(m_base.actuator_user[:, 0], (1.0, 2.0))
        np.testing.assert_allclose(
            m_alias.actuator_user[dgf, 1], m_direct.actuator_user[dgf, 1], rtol=1e-12
        )
        ratios = m_direct.actuator_user[dgf, 1] / m_base.actuator_user[dgf, 1]
        assert float(ratios.min()) >= 0.48 and float(ratios.max()) <= 0.65
        assert float(np.median(ratios)) == pytest.approx(0.51, abs=0.03)

        rng = np.random.default_rng(0)
        for _ in range(50):
            act = rng.uniform(direct.action_space.low, direct.action_space.high).astype(
                direct.action_space.dtype
            )
            obs, rwd, term, trunc, _ = direct.step(act)
            assert np.isfinite(obs).all() and np.isfinite(rwd)
            assert np.isfinite(direct.unwrapped.data.qpos).all()
            if term or trunc:
                direct.reset(seed=1)
    finally:
        base.close()
        direct.close()
        aliased.close()


@pytest.mark.skipif(
    not _has_sarcopenia_75_profile(),
    reason="Requires myo_sim >= 0.3.0 with older_adult_75 subject profile",
)
def test_older_adult_75_profile_builds_and_steps() -> None:
    """``EnvConfig('myoLegWalk-v0', subject_profile='older_adult_75')`` scales ``F0`` and steps."""
    base = make_env("myoLegWalk-v0")
    older = make_env(EnvConfig("myoLegWalk-v0", subject_profile="older_adult_75"))
    try:
        base.reset(seed=0)
        older.reset(seed=0)
        dgf = np.isin(base.unwrapped.model.actuator_user[:, 0], (1.0, 2.0))
        ratios = (
            older.unwrapped.model.actuator_user[dgf, 1]
            / base.unwrapped.model.actuator_user[dgf, 1]
        )
        assert 0.55 <= float(np.median(ratios)) <= 0.85
        obs, rwd, _, _, _ = older.step(
            np.zeros(older.action_space.shape, dtype=np.float32)
        )
        assert np.isfinite(obs).all() and np.isfinite(rwd)
    finally:
        base.close()
        older.close()


@pytest.mark.skipif(
    not (_has_sarcopenia_75_profile() and _has_mjlab()),
    reason="Requires myo_sim >= 0.3.0 with sarcopenia_75 and mjlab",
)
def test_sarcopenia_75_on_mjlab_twin_03() -> None:
    """``subject_profile='sarcopenia_75'`` and ``myoSarc*`` alias scale compliant ``F0`` and force on ``mjlab``."""
    import torch

    mj_base = make_env("myoLegWalk-v0", backend="mjlab", num_envs=1, device="cpu")
    mj_direct = make_env(
        EnvConfig("myoLegWalk-v0", subject_profile="sarcopenia_75"),
        backend="mjlab",
        num_envs=1,
        device="cpu",
    )
    with pytest.warns(DeprecationWarning):
        mj_alias = make_env(
            "myoSarcLegWalk-v0", backend="mjlab", num_envs=1, device="cpu"
        )
    try:
        m_base = mj_base.unwrapped.sim.mj_model
        m_direct = mj_direct.unwrapped.sim.mj_model
        m_alias = mj_alias.unwrapped.sim.mj_model
        dgf = np.isin(m_base.actuator_user[:, 0], (1.0, 2.0))
        np.testing.assert_allclose(
            m_alias.actuator_user[dgf, 1], m_direct.actuator_user[dgf, 1], rtol=1e-12
        )
        ratios = m_direct.actuator_user[dgf, 1] / m_base.actuator_user[dgf, 1]
        assert float(ratios.min()) >= 0.48 and float(ratios.max()) <= 0.65
        assert float(np.median(ratios)) == pytest.approx(0.51, abs=0.03)

        mj_base.reset(seed=0)
        mj_direct.reset(seed=0)
        act = torch.ones((1, 92), dtype=torch.float32)
        mj_base.step(act)
        mj_direct.step(act)
        f_base = float(
            np.mean(np.abs(mj_base.unwrapped.sim.wp_data.actuator_force.numpy()[0]))
        )
        f_direct = float(
            np.mean(np.abs(mj_direct.unwrapped.sim.wp_data.actuator_force.numpy()[0]))
        )
        assert f_base > 0.0
        assert 0.45 <= f_direct / f_base <= 0.65
    finally:
        mj_base.close()
        mj_direct.close()
        mj_alias.close()


@pytest.mark.parametrize(
    "alias, base_id",
    [
        ("myoSarcTorsoPoseFixed-v0", "myoTorsoPoseFixed-v0"),
        ("myoSarcFingerPoseFixed-v0", "myoFingerPoseFixed-v0"),
    ],
)
def test_myosarc_alias_keeps_wrapper_for_tasks_without_profiles(
    monkeypatch: pytest.MonkeyPatch, alias: str, base_id: str
) -> None:
    """With the profile available, tasks without subject models keep the sarcopenia wrapper."""
    from myosuite.core import registry

    monkeypatch.setattr(registry, "_has_myo_sim_subject_profile", lambda _: True)
    assert not registry._task_supports_subject_profile(base_id)
    with pytest.warns(DeprecationWarning, match="does not support subject profiles"):
        config = registry._apply_deprecated_env_alias(EnvConfig(alias))
    assert config == EnvConfig(base_id, features=["sarcopenia"])


def test_myosarc_alias_uses_profile_for_supporting_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the profile available, tasks that build subject models get the profile."""
    from myosuite.core import registry

    monkeypatch.setattr(registry, "_has_myo_sim_subject_profile", lambda _: True)
    assert registry._task_supports_subject_profile("myoLegWalk-v0")
    with pytest.warns(DeprecationWarning, match="subject_profile='sarcopenia_75'"):
        config = registry._apply_deprecated_env_alias(EnvConfig("myoSarcLegWalk-v0"))
    assert config == EnvConfig("myoLegWalk-v0", subject_profile="sarcopenia_75")


def test_explicit_profile_on_unsupported_task_stays_strict() -> None:
    """An explicit subject_profile on a task without subject models still raises."""
    with pytest.raises(NotImplementedError, match="no subject_profile"):
        make_env(EnvConfig("myoTorsoPoseFixed-v0", subject_profile="sarcopenia_75"))
