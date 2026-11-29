# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""FastDSAC (Xue, Wang et al., 2026) trainer and building blocks for MyoSuite."""

from __future__ import annotations

from myosuite_fastdsac.buffer import (
    EmpiricalNormalization,
    RewardNormalizer,
    SimpleReplayBuffer,
)
from myosuite_fastdsac.networks import (
    DEMActor,
    GaussianDistCritic,
    LearnedTempDEMActor,
)
from myosuite_fastdsac.presets import (
    FOUR_BENCHMARK_TASKS,
    TASK_PRESETS,
    TaskPreset,
    get_task_preset,
)

__all__ = [
    "FOUR_BENCHMARK_TASKS",
    "TASK_PRESETS",
    "DEMActor",
    "EmpiricalNormalization",
    "GaussianDistCritic",
    "LearnedTempDEMActor",
    "RewardNormalizer",
    "SimpleReplayBuffer",
    "TaskPreset",
    "get_task_preset",
]
