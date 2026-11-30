# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Reference PPO presets, model-generation recipes, and canonical benchmark task list."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import mujoco

from myosuite.benchmarks import FOUR_BENCHMARK_TASKS
from myosuite.physics.compliant_plant import detect_model_generation
from myosuite_ppo.sb3_sweep import WinnerPpoConfig, budget_for

RewardMode = Literal["default", "task_only"]
ActionStructure = Literal["buchanan", "sigmoid", "excitation", "synergy_residual"]


@dataclass(frozen=True)
class TrainingRecipe:
    """Recommended ``(task_family, model_generation, method)`` PPO configuration."""

    task_family: str
    model_generation: str
    method: str = "ppo"
    reward_mode: RewardMode = "default"
    reward_weights: dict[str, float] = field(default_factory=dict)
    action_structure: ActionStructure = "buchanan"
    rsi_prob: float = 0.0
    runner_kwargs: dict[str, Any] = field(default_factory=dict)


def resolve_training_recipe(
    task_family: str,
    model_or_generation: mujoco.MjModel | str = "v0",
    *,
    method: str = "ppo",
) -> TrainingRecipe:
    """Resolve the recommended PPO recipe for ``(task_family, model, method)``."""
    gen = (
        detect_model_generation(model_or_generation)
        if isinstance(model_or_generation, mujoco.MjModel)
        else str(model_or_generation)
    )
    if method == "task_only":
        return TrainingRecipe(
            task_family=task_family,
            model_generation=gen,
            method="task_only",
            reward_mode="task_only",
        )

    is_v1 = gen.startswith("v1")
    if task_family == "walk":
        if not is_v1:
            return TrainingRecipe(
                task_family="walk",
                model_generation=gen,
                method=method,
                reward_weights={
                    "vel_reward": 5.0,
                    "done": -100.0,
                    "cyclic_hip": -10.0,
                    "ref_rot": 10.0,
                    "joint_angle_rew": 5.0,
                },
                action_structure="buchanan",
                runner_kwargs={
                    "learning_rate": 3e-4,
                    "n_steps": 2048,
                    "ent_coef": 0.001,
                },
            )
        return TrainingRecipe(
            task_family="walk",
            model_generation=gen,
            method=method,
            reward_weights={
                "vel_reward": 8.0,
                "done": -10.0,
                "cyclic_hip": -5.0,
                "ref_rot": 8.0,
                "joint_angle_rew": 3.0,
                "act_mag": -0.5,
            },
            action_structure="synergy_residual",
            rsi_prob=0.5,
            runner_kwargs={
                "learning_rate": 3e-4,
                "n_steps": 4096,
                "ent_coef": 0.005,
                "gamma": 0.995,
            },
        )

    if task_family == "waypoint":
        return TrainingRecipe(
            task_family="waypoint",
            model_generation=gen,
            method=method,
            reward_weights={
                "progress": 20.0,
                "arrival": 10.0,
                "failure": 5.0 if is_v1 else 10.0,
            },
            action_structure="synergy_residual" if is_v1 else "excitation",
            runner_kwargs={"learning_rate": 3e-4, "n_steps": 4096 if is_v1 else 2048},
        )

    if task_family == "mimic":
        return TrainingRecipe(
            task_family="mimic",
            model_generation=gen,
            method=method,
            reward_weights={"scale": 1.0},
            action_structure="synergy_residual"
            if (is_v1 and method == "ppo")
            else "excitation",
            rsi_prob=0.8,
            runner_kwargs={"learning_rate": 1e-4 if is_v1 else 3e-4, "gamma": 0.99},
        )

    return TrainingRecipe(
        task_family=task_family,
        model_generation=gen,
        method=method,
        action_structure="synergy_residual" if is_v1 else "buchanan",
    )


__all__ = [
    "ActionStructure",
    "FOUR_BENCHMARK_TASKS",
    "RewardMode",
    "TrainingRecipe",
    "WinnerPpoConfig",
    "budget_for",
    "resolve_training_recipe",
]
