# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Per-task architecture and reward-scaling presets for FastDSAC on MyoSuite."""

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
    """Task-specific network width, horizon, and DEM settings for FastDSAC."""

    reward_scale: float = 0.2
    actor_hidden_dim: int = 512
    critic_hidden_dim: int = 1024
    num_steps: int = 3
    gamma: float = 0.99
    alpha_init: float = 0.005
    target_entropy_ratio: float = 0.5
    log_std_min: float = -10.0
    log_std_max: float = 1.0


DEFAULT_PRESET = TaskPreset()

TASK_PRESETS: dict[str, TaskPreset] = {
    "myoElbowPose1D6MRandom-v0": TaskPreset(
        reward_scale=0.2,
        actor_hidden_dim=256,
        critic_hidden_dim=512,
        num_steps=3,
        gamma=0.97,
        alpha_init=0.01,
        target_entropy_ratio=0.5,
        log_std_min=-10.0,
        log_std_max=1.0,
    ),
    "myoChallengeRelocateP1-v0": TaskPreset(
        reward_scale=0.2,
        actor_hidden_dim=512,
        critic_hidden_dim=1024,
        num_steps=4,
        gamma=0.99,
        alpha_init=0.005,
        target_entropy_ratio=0.25,
        log_std_min=-10.0,
        log_std_max=1.0,
    ),
    "myoFullBodyDirectional-v0": TaskPreset(
        reward_scale=0.2,
        actor_hidden_dim=512,
        critic_hidden_dim=1024,
        num_steps=4,
        gamma=0.99,
        alpha_init=0.002,
        target_entropy_ratio=0.0,
        log_std_min=-10.0,
        log_std_max=1.0,
    ),
    "myoMimic-v0": TaskPreset(
        reward_scale=1.0,
        actor_hidden_dim=512,
        critic_hidden_dim=1024,
        num_steps=4,
        gamma=0.99,
        alpha_init=0.002,
        target_entropy_ratio=0.0,
        log_std_min=-10.0,
        log_std_max=1.0,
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
