# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Tests for generic ``myoFati*`` / ``myoReaf*`` aliases, pluggable fatigue, and 0.3 compliant plants."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest

from myosuite import make_env
from myosuite.core.config import EnvConfig
from myosuite.core.registry import resolve_deprecated_env_alias
from myosuite.envs.wrappers import FatigueWrapper, normalize_features
from myosuite.physics.compliant_plant import has_compliant_tendons

pytestmark = pytest.mark.tier2


def _has_myo_sim_03() -> bool:
    try:
        from myo_sim import compliant as _compliant  # noqa: F401
    except ImportError:
        return False
    return True


def _has_mjlab() -> bool:
    try:
        import mjlab  # noqa: F401
    except ImportError:
        return False
    return True


def test_deprecated_alias_resolution_and_challenge_exclusion() -> None:
    """Non-challenge ``myoFati*``/``myoReaf*`` resolve generically; challenge IDs stay untouched."""
    assert resolve_deprecated_env_alias("myoFatiLegWalk-v0") == (
        "myoLegWalk-v0",
        "fatigue",
    )
    assert resolve_deprecated_env_alias("myoReafHandReachFixed-v0") == (
        "myoHandReachFixed-v0",
        "reafferentation",
    )
    assert resolve_deprecated_env_alias("myoFatiChallengeChaseTagFBP2-v0") is None
    assert resolve_deprecated_env_alias("myoFatiChallengeBaodingP1-v1") is None
    assert resolve_deprecated_env_alias("myoLegWalk-v0") is None


def test_normalize_features_accepts_condition_strings() -> None:
    """``EnvConfig.features`` accepts condition names like ``'fatigue'`` and ``'reafferentation'``."""
    specs = normalize_features(["fatigue", "reafferentation"])
    assert [s.name for s in specs] == ["FatigueWrapper", "ReafferentationWrapper"]


def test_cumulative_fatigue_public_imports_intact() -> None:
    """``CumulativeFatigue`` and helper exports remain available at their public import paths."""
    from myosuite.physics.fatigue import (
        FATIGUE_REST_THRESHOLD,
        MUSCLE_FATIGUE_PARAMS,
        CumulativeFatigue,
        TorchFatigueState,
        three_cc_r_step,
        torch_three_cc_r_step,
    )

    assert CumulativeFatigue is not None
    assert TorchFatigueState is not None
    assert callable(three_cc_r_step) and callable(torch_three_cc_r_step)
    assert isinstance(FATIGUE_REST_THRESHOLD, float)
    assert MUSCLE_FATIGUE_PARAMS is not None


@pytest.mark.skipif(not _has_myo_sim_03(), reason="Requires myo_sim >= 0.3.0")
def test_myofati_emits_deprecation_warning_and_challenge_does_not() -> None:
    """``myoFatiLegWalk-v0`` warns with ``EnvConfig(..., features=['fatigue'])``; challenge IDs do not."""
    with pytest.warns(
        DeprecationWarning,
        match=r"make_env\(EnvConfig\('myoLegWalk-v0', features=\['fatigue'\]\)\)",
    ):
        env = make_env("myoFatiLegWalk-v0")
    try:
        env.reset(seed=0)
        assert has_compliant_tendons(env.unwrapped.model)
    finally:
        env.close()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        chal = make_env("myoFatiChallengeChaseTagFBP2-v0")
        try:
            dep = [
                str(w.message)
                for w in caught
                if issubclass(w.category, DeprecationWarning)
                and "myoFatiChallengeChaseTagFBP2-v0" in str(w.message)
            ]
            assert dep == []
        finally:
            chal.close()


@pytest.mark.skipif(not _has_myo_sim_03(), reason="Requires myo_sim >= 0.3.0")
def test_pluggable_fatigue_factory_on_wrapper() -> None:
    """``FatigueWrapper`` accepts a custom ``fatigue_factory`` for alternative fatigue models."""

    class _HalfEffortModel:
        def __init__(self, nu: int) -> None:
            self.MF = np.zeros(nu, dtype=np.float64)
            self.calls = 0

        def reset(self, **_: Any) -> None:
            self.MF[:] = 0.0

        def compute_act(
            self, ctrl: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            self.calls += 1
            self.MF[:] = 0.5
            return 0.5 * ctrl, self.MF, 1.0 - self.MF

    base = make_env("myoLegWalk-v0")
    wrapped = FatigueWrapper(
        base, fatigue_factory=lambda m, _fs: _HalfEffortModel(m.nu)
    )
    try:
        wrapped.reset(seed=0)
        wrapped.step(np.ones(wrapped.action_space.shape, dtype=np.float32))
        assert wrapped.muscle_fatigue.calls >= 1
        assert float(np.max(wrapped.muscle_fatigue.MF)) == pytest.approx(0.5)
    finally:
        wrapped.close()


@pytest.mark.skipif(not _has_myo_sim_03(), reason="Requires myo_sim >= 0.3.0")
def test_fatigue_lowers_compliant_muscle_force_over_time() -> None:
    """``EnvConfig('myoLegWalk-v0', features=['fatigue'])`` lowers compliant muscle force over time."""
    base = make_env("myoLegWalk-v0")
    fati = make_env(EnvConfig("myoLegWalk-v0", features=["fatigue"]))
    try:
        base.reset(seed=0)
        fati.reset(seed=0)
        assert has_compliant_tendons(fati.unwrapped.model)
        full_act = np.ones(base.action_space.shape, dtype=np.float32)
        base_late: list[float] = []
        fati_late: list[float] = []
        for step_i in range(250):
            base.step(full_act)
            fati.step(full_act)
            if step_i >= 200:
                base_late.append(
                    float(np.mean(np.abs(base.unwrapped.data.actuator_force)))
                )
                fati_late.append(
                    float(np.mean(np.abs(fati.unwrapped.data.actuator_force)))
                )
        assert float(np.max(fati.muscle_fatigue.MF)) > 0.05
        assert float(np.mean(fati_late)) < float(np.mean(base_late)) - 5.0
    finally:
        base.close()
        fati.close()


@pytest.mark.skipif(
    not (_has_myo_sim_03() and _has_mjlab()),
    reason="Requires myo_sim >= 0.3.0 and mjlab",
)
def test_fatigue_feature_on_mjlab_twin_03() -> None:
    """``EnvConfig('myoLegWalk-v0', features=['fatigue'])`` activates ``TorchFatigueState`` and lowers output on ``mjlab``."""
    import torch

    from myosuite.physics.fatigue import TorchFatigueState

    mj_base = make_env("myoLegWalk-v0", backend="mjlab", num_envs=1, device="cpu")
    mj_fati = make_env(
        EnvConfig("myoLegWalk-v0", features=["fatigue"]),
        backend="mjlab",
        num_envs=1,
        device="cpu",
    )
    try:
        base_term = mj_base.unwrapped.action_manager.get_term("muscles")
        fati_term = mj_fati.unwrapped.action_manager.get_term("muscles")
        assert getattr(base_term, "_fatigue", None) is None
        assert isinstance(getattr(fati_term, "_fatigue", None), TorchFatigueState)

        mj_base.reset(seed=0)
        mj_fati.reset(seed=0)
        act = torch.ones((1, 92), dtype=torch.float32)
        f_base_sum = 0.0
        f_fati_sum = 0.0
        max_mf = 0.0
        for _ in range(40):
            obs_b, rew_b, _, _, _ = mj_base.step(act)
            obs_f, rew_f, _, _, _ = mj_fati.step(act)
            assert bool(torch.isfinite(obs_f["actor"]).all())
            assert bool(torch.isfinite(rew_f).all())
            max_mf = max(max_mf, float(fati_term._fatigue.MF.max()))
            f_base_sum += float(
                np.mean(np.abs(mj_base.unwrapped.sim.wp_data.actuator_force.numpy()[0]))
            )
            f_fati_sum += float(
                np.mean(np.abs(mj_fati.unwrapped.sim.wp_data.actuator_force.numpy()[0]))
            )
        assert max_mf > 0.0
        assert float(fati_term.processed_action.mean()) < float(
            base_term.processed_action.mean()
        )
        assert f_fati_sum < f_base_sum
    finally:
        mj_base.close()
        mj_fati.close()
