# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""FlashSAC (Kim, Lee et al., 2026) trainer and building blocks for MyoSuite."""

from __future__ import annotations

from myosuite_flashsac.buffer import RewardNormalizer, SimpleReplayBuffer
from myosuite_flashsac.networks import (
    FlashSACActor,
    FlashSACBlock,
    FlashSACDoubleCritic,
    FlashSACEmbedder,
    FlashSACTemperature,
    NormalTanhPolicy,
    UnitBatchNorm,
    UnitLinear,
    UnitRMSNorm,
    ZetaNoiseSampler,
)
from myosuite_flashsac.presets import (
    FOUR_BENCHMARK_TASKS,
    TASK_PRESETS,
    TaskPreset,
    get_task_preset,
)

__all__ = [
    "FOUR_BENCHMARK_TASKS",
    "TASK_PRESETS",
    "FlashSACActor",
    "FlashSACBlock",
    "FlashSACDoubleCritic",
    "FlashSACEmbedder",
    "FlashSACTemperature",
    "NormalTanhPolicy",
    "RewardNormalizer",
    "SimpleReplayBuffer",
    "TaskPreset",
    "UnitBatchNorm",
    "UnitLinear",
    "UnitRMSNorm",
    "ZetaNoiseSampler",
    "get_task_preset",
]
