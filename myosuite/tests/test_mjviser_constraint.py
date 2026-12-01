# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""mjviser stays compatible with every MuJoCo 3 that the core range still allows."""

from __future__ import annotations

from pathlib import Path

from packaging.requirements import Requirement
import pytest

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

pytestmark = pytest.mark.tier1


def test_mjviser_capped_before_mujoco_core_4_while_mujoco_3_allowed() -> None:
    """While any core mujoco requirement allows 3.x, mjviser must exclude >=0.0.17 (requires mujoco-core>=4.0.1)."""
    config = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())
    reqs = [Requirement(raw) for raw in config["project"]["dependencies"]]
    # The core range is split by platform markers; check every branch.
    mujoco_specs = [req.specifier for req in reqs if req.name == "mujoco"]
    (mjviser_spec,) = (req.specifier for req in reqs if req.name == "mjviser")
    assert mujoco_specs
    # Probe an early and a late 3.x, so a raised floor still counts as allowing MuJoCo 3.
    if any(spec.contains(v) for spec in mujoco_specs for v in ("3.11.0", "3.99.0")):
        assert mjviser_spec.contains("0.0.14")
        assert mjviser_spec.contains("0.0.16")
        assert not mjviser_spec.contains("0.0.17")
