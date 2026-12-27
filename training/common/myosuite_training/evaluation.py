# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Seeded deterministic CPU evaluation shared by all training methods (#953)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


def make_eval_env(env_id: str, task_kwargs: dict[str, Any] | None = None) -> Any:
    """Build the CPU environment used for evaluation episodes.

    Args:
        env_id: Registered CPU environment id.
        task_kwargs: Task arguments the policy was trained with
            (:attr:`VecEnvAdapter.task_kwargs`).

    Returns:
        The environment.
    """
    from myosuite import make_env
    from myosuite.core.config import EnvConfig

    return make_env(EnvConfig(env_id=env_id, task_kwargs=dict(task_kwargs or {})))


def evaluate_policy_cpu(
    env_id: str,
    act_fn: Callable[[np.ndarray], np.ndarray],
    *,
    episodes: int,
    seed: int,
    mimic_clips: int = 0,
    task_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate an ``obs -> env_action`` callable on fresh seeded CPU episodes.

    Runs :func:`myosuite.utils.policy_utils.score_policy`, as ``scripts/train_sb3.py`` does,
    with actions clipped to the CPU action space, and optionally the Mimic clips.

    Args:
        env_id: Registered CPU environment id.
        act_fn: Maps one float32 observation to one environment action.
        episodes: Number of evaluation episodes.
        seed: Training seed the evaluation seeds derive from.
        mimic_clips: For ``myoMimic-v0``, also run the clip-tracking evaluation on
            this many clips (``-1``: all clips, ``0``: skip).
        task_kwargs: Task arguments the policy was trained with.

    Returns:
        ``mean_return``, ``final_solved_rate``, ``any_step_solved_rate`` and
        ``mean_episode_length``, plus ``mimic_eval`` when clips were evaluated (without
        the episode time limit, so every clip runs to its end). With ``episodes > 0``,
        the rates are ``None`` for an env without a ``solved`` flag.
    """
    from myosuite.envs.myo.tasks.mimic.tracking.metrics import (
        evaluate as evaluate_mimic,
    )
    from myosuite.utils.policy_utils import score_policy

    out: dict[str, Any] = {
        "mean_return": 0.0,
        "final_solved_rate": 0.0,
        "any_step_solved_rate": 0.0,
        "mean_episode_length": 0.0,
    }
    if episodes <= 0 and mimic_clips == 0:
        return out
    env = make_eval_env(env_id, task_kwargs)
    try:
        low = np.asarray(env.action_space.low, dtype=np.float32)
        high = np.asarray(env.action_space.high, dtype=np.float32)

        def _clipped_act(obs_np: np.ndarray) -> np.ndarray:
            raw = np.asarray(
                act_fn(np.asarray(obs_np, dtype=np.float32)), dtype=np.float32
            ).reshape(-1)
            return np.clip(raw, low, high)

        if episodes > 0:
            out.update(score_policy(env, _clipped_act, episodes=episodes, seed=seed))
        if mimic_clips != 0 and env_id == "myoMimic-v0":
            kwargs = dict(task_kwargs or {})
            # The clip metrics' protocol has no time limit.
            kwargs["overrides"] = {
                **(kwargs.get("overrides") or {}),
                "episode_length_s": None,
            }
            clip_env = make_eval_env(env_id, kwargs)
            try:
                total_clips = len(clip_env.unwrapped.motion.names)
                n_clips = (
                    total_clips if mimic_clips < 0 else min(mimic_clips, total_clips)
                )
                report = evaluate_mimic(_clipped_act, clip_env, clips=range(n_clips))
            finally:
                clip_env.close()
            out["mimic_eval"] = {
                "n_clips": n_clips,
                "total_clips": total_clips,
                "norm_return": float(report["norm_return"]),
                "tracked_to_end": float(report["tracked_to_end"]),
                "mpjpe_mm": float(report["mpjpe_mm"]),
            }
        return out
    finally:
        env.close()


def has_cpu_registration(env_id: str) -> bool:
    """Return whether ``env_id`` has a CPU Gymnasium registration.

    Args:
        env_id: Environment id to look up.

    Returns:
        ``True`` if ``env_id`` can be built with ``make_env(env_id, backend="cpu")``.
    """
    import myosuite

    return env_id in myosuite.gym_registry_specs()
