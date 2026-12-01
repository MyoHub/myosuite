# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Deprecated SB3 helper names in ``myosuite.utils`` warn and work; ``myosuite_ppo`` re-exports them."""

from __future__ import annotations

import importlib
import sys
import warnings
from pathlib import Path

import pytest

pytestmark = pytest.mark.tier1

_PPO_ROOT = Path(__file__).resolve().parents[2] / "training" / "ppo"

_MOVED_SWEEP = (
    "WinnerPpoConfig",
    "budget_for",
    "improved",
    "improvement_threshold",
    "is_excluded_env_id",
    "parse_act_dim",
)


def test_solved_from_info_stays_without_warning(
    recwarn: pytest.WarningsRecorder,
) -> None:
    from myosuite.utils.sb3_sweep import solved_from_info

    assert solved_from_info({"solved": True})
    assert solved_from_info({"rwd_dict": {"solved": 1.0}})
    assert not solved_from_info({})
    assert not solved_from_info({"solved": False})
    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]


@pytest.mark.parametrize("name", _MOVED_SWEEP)
def test_moved_sweep_helpers_warn_and_work(name: str) -> None:
    sweep = importlib.import_module("myosuite.utils.sb3_sweep")
    with pytest.warns(DeprecationWarning, match=f"myosuite_ppo.sb3_sweep.{name}"):
        obj = getattr(sweep, name)
    assert obj.__name__ == name


def test_moved_sweep_helpers_keep_their_results() -> None:
    with pytest.warns(DeprecationWarning):
        from myosuite.utils.sb3_sweep import (
            WinnerPpoConfig,
            budget_for,
            improved,
            improvement_threshold,
            is_excluded_env_id,
            parse_act_dim,
        )
    assert budget_for(5, 100_000) == 100_000
    assert budget_for(354, 100_000, escalate=True) == 3_000_000
    assert improved(-131.6, 656.4) and not improved(1e-5, 2e-5)
    assert improvement_threshold(-221.5) == pytest.approx(11.075)
    assert is_excluded_env_id("myoSarcElbowPose1D6MFixed-v0")
    assert parse_act_dim("obs=(17,) act=(5,)") == 5
    cfg = WinnerPpoConfig.for_n_envs(4)
    assert (4 * cfg.n_steps) % cfg.batch_size == 0


def test_moved_callback_warns() -> None:
    pytest.importorskip("stable_baselines3")
    from stable_baselines3.common.callbacks import BaseCallback

    with pytest.warns(DeprecationWarning, match="myosuite_ppo.sb3_callbacks"):
        from myosuite.utils.sb3_callbacks import OnnxCheckpointCallback
    assert issubclass(OnnxCheckpointCallback, BaseCallback)


def test_star_import_keeps_the_moved_names() -> None:
    namespace: dict[str, object] = {}
    with pytest.warns(DeprecationWarning):
        exec("from myosuite.utils.sb3_sweep import *", namespace)
    assert namespace["budget_for"](5, 100_000) == 100_000
    assert "solved_from_info" in namespace
    sweep = importlib.import_module("myosuite.utils.sb3_sweep")
    assert set(_MOVED_SWEEP) <= set(dir(sweep))


def test_unknown_names_raise_attribute_error() -> None:
    sweep = importlib.import_module("myosuite.utils.sb3_sweep")
    with pytest.raises(AttributeError):
        getattr(sweep, "not_a_helper")


def _fresh_myosuite_ppo(module: str, monkeypatch: pytest.MonkeyPatch):
    """Import ``myosuite_ppo.<module>`` anew from the checkout's ``training/ppo``."""
    if not _PPO_ROOT.is_dir():
        pytest.skip("needs a source checkout with training/ppo")
    monkeypatch.syspath_prepend(str(_PPO_ROOT))
    monkeypatch.delitem(sys.modules, f"myosuite_ppo.{module}", raising=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mod = importlib.import_module(f"myosuite_ppo.{module}")
    assert not [w for w in caught if "myosuite.utils.sb3_" in str(w.message)]
    return mod


def _old(module: str, name: str) -> object:
    old = importlib.import_module(f"myosuite.utils.{module}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return getattr(old, name)


def test_myosuite_ppo_reexports_the_sweep_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``myosuite_ppo`` re-exports the single definitions, without the warning."""
    new = _fresh_myosuite_ppo("sb3_sweep", monkeypatch)
    for name in (*_MOVED_SWEEP, "solved_from_info"):
        assert getattr(new, name) is _old("sb3_sweep", name), name


def test_myosuite_ppo_reexports_the_callback(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("stable_baselines3")
    new = _fresh_myosuite_ppo("sb3_callbacks", monkeypatch)
    assert new.OnnxCheckpointCallback is _old("sb3_callbacks", "OnnxCheckpointCallback")
