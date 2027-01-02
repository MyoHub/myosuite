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


_MUJOCO4_REFERENCE_SKIP_REASON = (
    "frozen MuJoCo 3 reference; MuJoCo 4 moves some muscle paths and contacts, see "
    "'Baselines on MuJoCo 4' in docs/baseline_checkpoints.md"
)


def _skip_mujoco3_reference_on_mujoco4(items: list[Any]) -> None:
    """Skip ``mujoco3_reference`` tests (results frozen on MuJoCo 3) when MuJoCo >= 4 is installed."""
    import mujoco  # noqa: PLC0415

    if int(mujoco.__version__.split(".")[0]) < 4:
        return
    skip = pytest.mark.skip(reason=_MUJOCO4_REFERENCE_SKIP_REASON)
    for item in items:
        if item.get_closest_marker("mujoco3_reference"):
            item.add_marker(skip)


def pytest_collection_modifyitems(config: pytest.Config, items: list[Any]) -> None:
    """Assign default tiers and the mjlab marker, skip MuJoCo 3 references on MuJoCo 4, and mjlab biped leg-walk on macOS."""
    _ = config  # hook name is part of the pytest API contract
    _assign_default_tiers(items)
    _assign_mjlab_marker(items)
    _skip_mujoco3_reference_on_mujoco4(items)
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


def _needs_env_cleanup(item: pytest.Item) -> bool:
    """Select mjlab tests and CPU tests parametrized over the environment registry."""
    case = getattr(item, "callspec", None)
    return item.get_closest_marker("mjlab") is not None or (
        case is not None and "env_id" in case.params
    )


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item: pytest.Item, nextitem: pytest.Item | None) -> None:
    """Release closed environments before the next case builds a model.

    CPU and mjlab environments can retain MuJoCo buffers in reference cycles.
    Their native allocations do not trigger Python's cyclic collector.
    """
    _ = nextitem  # hook name and signature are part of the pytest API contract
    if _needs_env_cleanup(item):
        gc.collect()


def pytest_collection_finish(session: pytest.Session) -> None:
    """Keep per-case collection cheap by freezing imports and collected tests."""
    if any(_needs_env_cleanup(item) for item in session.items):
        gc.collect()
        gc.freeze()
