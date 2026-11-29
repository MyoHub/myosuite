# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Per-task architecture and return-scaling presets for FlashSAC on MyoSuite."""

from __future__ import annotations

from dataclasses import dataclass

FOUR_BENCHMARK_TASKS: tuple[str, ...] = (
    "myoElbowPose1D6MRandom-v0",
    "myoChallengeRelocateP1-v0",
    "myoFullBodyDirectional-v0",
    "myoMimic-v0",
)


@dataclass(frozen=True)
class TaskPreset:
    """Task-specific architecture and horizon settings for FlashSAC.

    Note: ``FlashSACBlock`` applies an internal ``4x`` inverted-residual expansion,
    so ``(128, 256)`` expands to ``(512, 1024)`` internal widths (upstream FlashSAC
    universal default across high-DoF humanoid tasks) and ``(64, 128)`` expands to
    ``(256, 512)`` on low-DoF tasks.
    """

    normalized_g_max: float = 5.0
    num_bins: int = 101
    actor_hidden_dim: int = 128
    critic_hidden_dim: int = 256
    actor_num_blocks: int = 2
    critic_num_blocks: int = 2
    num_steps: int = 3
    gamma: float = 0.99
    temp_target_sigma: float = 0.15
    learning_rate: float = 3e-4


DEFAULT_PRESET = TaskPreset()

TASK_PRESETS: dict[str, TaskPreset] = {
    "myoElbowPose1D6MRandom-v0": TaskPreset(
        normalized_g_max=5.0,
        num_bins=101,
        actor_hidden_dim=64,
        critic_hidden_dim=128,
        actor_num_blocks=1,
        critic_num_blocks=1,
        num_steps=3,
        gamma=0.97,
        temp_target_sigma=0.15,
        learning_rate=1e-3,
    ),
    "myoChallengeRelocateP1-v0": TaskPreset(
        normalized_g_max=5.0,
        num_bins=101,
        actor_hidden_dim=128,
        critic_hidden_dim=256,
        actor_num_blocks=2,
        critic_num_blocks=2,
        num_steps=4,
        gamma=0.99,
        temp_target_sigma=0.15,
    ),
    "myoFullBodyDirectional-v0": TaskPreset(
        normalized_g_max=5.0,
        num_bins=101,
        actor_hidden_dim=128,
        critic_hidden_dim=256,
        actor_num_blocks=2,
        critic_num_blocks=2,
        num_steps=4,
        gamma=0.99,
        temp_target_sigma=0.15,
    ),
    "myoMimic-v0": TaskPreset(
        normalized_g_max=5.0,
        num_bins=101,
        actor_hidden_dim=128,
        critic_hidden_dim=256,
        actor_num_blocks=2,
        critic_num_blocks=2,
        num_steps=4,
        gamma=0.99,
        temp_target_sigma=0.12,
    ),
}


def get_task_preset(env_id: str) -> TaskPreset:
    """Return the registered :class:`TaskPreset` for *env_id* or ``DEFAULT_PRESET``."""
    return TASK_PRESETS.get(env_id, DEFAULT_PRESET)


__all__ = [
    "DEFAULT_PRESET",
    "FOUR_BENCHMARK_TASKS",
    "TASK_PRESETS",
    "TaskPreset",
    "get_task_preset",
]
