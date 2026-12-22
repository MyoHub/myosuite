# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Envs that can't build a subject's body refuse ``scales`` and ``total_mass`` on every backend."""

from __future__ import annotations

import pytest

from myosuite import make_env
from myosuite.core.config import EnvConfig

pytestmark = pytest.mark.tier1

SCALES = {"femur_r": 1.04}


@pytest.mark.parametrize(
    "env_id",
    ["myoLegRoughTerrainWalk-v0", "myoLegStandRandom-v0", "myoElbowPose1D6MRandom-v0"],
)
def test_tasks_without_a_subject_model_refuse_scales(env_id: str) -> None:
    with pytest.raises(NotImplementedError, match="subject"):
        make_env(env_id, scales=SCALES)
    with pytest.raises(NotImplementedError, match="subject"):
        make_env(env_id, total_mass=70.0)


def test_mjx_refuses_scales() -> None:
    with pytest.raises(NotImplementedError, match="cpu and mjlab"):
        make_env("myoLegWalk-v0", backend="mjx", scales=SCALES)
    config = EnvConfig("myoLegWalk-v0", backend_options={"total_mass": 70.0})
    with pytest.raises(NotImplementedError, match="cpu and mjlab"):
        make_env(config, backend="mjx")


@pytest.mark.parametrize(
    "env_id", ["myoLegRoughTerrainWalk-v0", "myoElbowPose1D6MRandom-v0"]
)
def test_twins_without_a_subject_model_refuse_scales(env_id: str) -> None:
    pytest.importorskip("mjlab")
    with pytest.raises(NotImplementedError, match="subject"):
        make_env(env_id, backend="mjlab", device="cpu", scales=SCALES)
