# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Pytest configuration for MyoSuite tests."""

from __future__ import annotations

import gc
import re
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest

# Tier markers (see pyproject.toml [tool.pytest.ini_options].markers).
_TIER_MARKERS = frozenset({"tier1", "tier2", "tier3"})
# Test modules without an explicit tier marker are treated as this tier, so
# `pytest -m tierN` never silently drops a whole file. tier2 = "extended";
# a warning below lists offenders so they can be given an explicit tier.
_DEFAULT_TIER = "tier2"


def _assign_default_tiers(items: list[Any]) -> None:
    """Give every test an explicit tier so `-m tierN` selection is complete.

    Any item whose module declares no tier marker gets ``_DEFAULT_TIER`` and its
    module is collected into a single warning, so untagged files surface without
    being silently excluded from tier-filtered runs.
    """
    untagged_modules: set[str] = set()
    default_mark = getattr(pytest.mark, _DEFAULT_TIER)
    for item in items:
        if any(m.name in _TIER_MARKERS for m in item.iter_markers()):
            continue
        item.add_marker(default_mark)
        module = getattr(item, "module", None)
        untagged_modules.add(getattr(module, "__name__", item.nodeid.split("::")[0]))
    if untagged_modules:
        listing = ", ".join(sorted(untagged_modules))
        warnings.warn(
            f"{len(untagged_modules)} test module(s) have no tier marker and were "
            f"defaulted to {_DEFAULT_TIER}; add `pytestmark = pytest.mark.tierN` "
            f"to tier them explicitly: {listing}",
            stacklevel=2,
        )


# Modules that use the GPU stack (mjlab / MuJoCo Warp) get the ``mjlab`` marker, so
# CI can run them in their own job: `-m mjlab` and `-m "not mjlab"` split the suite.
_MJLAB_SOURCE = re.compile(
    r"^\s*(?:import mjlab|from mjlab|import warp|import mujoco_warp)"
    r"|importorskip\(\s*[\"'](?:mjlab|warp|mujoco_warp)[\"']"
    r"|backends[./]mjlab"
    r"|backend\s*=\s*[\"']mjlab[\"']",
    re.MULTILINE,
)


def _assign_mjlab_marker(items: list[Any]) -> None:
    """Mark every test of a module whose source uses mjlab or MuJoCo Warp."""
    uses_mjlab: dict[Path, bool] = {}
    for item in items:
        path = Path(item.path)
        if path not in uses_mjlab:
            uses_mjlab[path] = bool(
                _MJLAB_SOURCE.search(path.read_text(errors="ignore"))
            )
        if uses_mjlab[path]:
            item.add_marker(pytest.mark.mjlab)


# MuJoCo Warp + full biped mjlab leg walk has crashed the interpreter on macOS
# (segfault in native forward). Linux CI is the supported environment for these.
_DARWIN_MJLAB_LEG_WALK_SKIP_REASON = (
    "mjlab myoLegWalk-v0 / myoSarcLegWalk-v0 with MuJoCo Warp is unstable on macOS "
    "(native segfault); run on Linux (e.g. GitHub Actions ubuntu job)."
)

# Tests that always construct mjlab biped leg walk on CPU/GPU (non-parametrized).
_DARWIN_SKIP_ORIGINAL_NAMES: frozenset[str] = frozenset(
    {
        "test_mjlab_parallel_qacc_consistency_zero_state",
        "test_walk_tier_a_dense_reward_gate_cpu_vs_mjlab",
        "test_myo_leg_walk_reward_parity_cpu_vs_mjlab",
        "test_myo_leg_walk_reward_manager_matches_term_functions",
    }
)


def _env_ids_in(value: Any) -> list[str]:
    """Strings in a parametrize value (an env id or a tuple holding one)."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, (tuple, list)):
        return [v for v in value if isinstance(v, str)]
    return []


def _skip_other_myo_sim_series(items: list[Any]) -> None:
    """Skip parametrized cases of env ids registered for another myo-sim series.

    One installation holds one myo-sim release series, and ``make_env`` refuses
    the ids of the other one; an installation of that series runs these cases.
    """
    from myosuite.core.registry import (  # noqa: PLC0415
        _ENV_REGISTRY,
        runs_on_installed_myo_sim,
    )

    for item in items:
        params = getattr(getattr(item, "callspec", None), "params", {})
        for value in params.values():
            other = [
                env_id
                for env_id in _env_ids_in(value)
                if env_id in _ENV_REGISTRY and not runs_on_installed_myo_sim(env_id)
            ]
            if other:
                series = _ENV_REGISTRY[other[0]]["myo_sim_series"]
                item.add_marker(
                    pytest.mark.skip(reason=f"{other[0]} needs myo-sim {series}")
                )
                break


def pytest_collection_modifyitems(config: pytest.Config, items: list[Any]) -> None:
    """Assign default tiers and the mjlab marker, skip env ids of another myo-sim
    series, then skip mjlab biped leg-walk on macOS."""
    _ = config  # hook name is part of the pytest API contract
    _assign_default_tiers(items)
    _assign_mjlab_marker(items)
    _skip_other_myo_sim_series(items)
    if sys.platform != "darwin":
        return
    skip = pytest.mark.skip(reason=_DARWIN_MJLAB_LEG_WALK_SKIP_REASON)
    for item in items:
        orig = getattr(item, "originalname", None) or item.name
        if orig == "test_make_reset_step_supported_tasks":
            nid = item.nodeid
            if "[myoLegWalk-v0]" in nid or "[myoSarcLegWalk-v0]" in nid:
                item.add_marker(skip)
            continue
        if orig in _DARWIN_SKIP_ORIGINAL_NAMES:
            item.add_marker(skip)


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item: pytest.Item, nextitem: pytest.Item | None) -> None:
    """Free the closed envs of an mjlab test before the next test.

    mjlab's managers and terms keep a reference to their env, so a closed env sits
    in a reference cycle that only a full collection frees, and its native and numpy
    buffers don't trigger one.
    """
    _ = nextitem  # hook name and signature are part of the pytest API contract
    if item.get_closest_marker("mjlab") is not None:
        gc.collect()


def pytest_collection_finish(session: pytest.Session) -> None:
    """Freeze the objects alive after collection when mjlab tests run.

    The collection after each mjlab test then skips them (torch, mjlab and the
    collected items), which keeps it cheap.
    """
    if any(item.get_closest_marker("mjlab") is not None for item in session.items):
        gc.collect()
        gc.freeze()
