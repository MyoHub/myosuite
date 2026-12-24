# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Seeded deterministic CPU evaluation shared by all training methods (#953).

Moved from ``evaluate_policy_cpu`` in ``training/sac/myosuite_sac/train.py``
(``feat/training-sac`` at c9b7a7a1).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

#: Offset between training seeds and evaluation episode seeds.
EVAL_SEED_OFFSET = 10_000

#: Task options for evaluation episodes. ``myoMimic-v0`` trains with adaptive start
#: states (return-based bins, resets near recent failures) that would make evaluation
#: starts depend on the evaluated policy's earlier episodes; evaluation draws them
#: uniformly instead, as a fresh sampler does.
EVAL_TASK_KWARGS: dict[str, dict[str, Any]] = {
    "myoMimic-v0": {"overrides": {"reset.mode": "uniform", "reset.fail_reset": 0.0}},
}


def make_eval_env(env_id: str, task_kwargs: dict[str, Any] | None = None) -> Any:
    """Build the CPU environment used for evaluation episodes.

    Args:
        env_id: Registered CPU environment id.
        task_kwargs: Task arguments the policy was trained with
            (:attr:`VecEnvAdapter.task_kwargs`).

    Returns:
        The environment, with :data:`EVAL_TASK_KWARGS` applied on top of ``task_kwargs``.
    """
    from myosuite import make_env
    from myosuite.core.config import EnvConfig

    kwargs = dict(task_kwargs or {})
    for key, value in EVAL_TASK_KWARGS.get(env_id, {}).items():
        # ``overrides`` is itself a mapping: keep the training entries it does not replace
        kwargs[key] = (
            {**(kwargs.get(key) or {}), **value} if key == "overrides" else value
        )
    return make_env(EnvConfig(env_id=env_id, task_kwargs=kwargs))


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

    Episode ``i`` is reset with ``seed + EVAL_SEED_OFFSET + i`` in the environment from
    :func:`make_eval_env`, so start states do not depend on the policy. Actions are clipped to
    the CPU action space. Success is read with ``solved_from_info`` and reported both on
    the final step and on any step of the episode.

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
        ``mean_episode_length``, plus ``mimic_eval`` when clips were evaluated.
    """
    from myosuite.envs.myo.tasks.mimic.tracking.metrics import (
        evaluate as evaluate_mimic,
    )
    from myosuite.utils.sb3_sweep import solved_from_info

    if episodes <= 0 and mimic_clips == 0:
        return {
            "mean_return": 0.0,
            "final_solved_rate": 0.0,
            "any_step_solved_rate": 0.0,
            "mean_episode_length": 0.0,
        }
    env = make_eval_env(env_id, task_kwargs)
    returns: list[float] = []
    final_solved: list[float] = []
    any_solved: list[float] = []
    lengths: list[int] = []
    try:
        low = np.asarray(env.action_space.low, dtype=np.float32)
        high = np.asarray(env.action_space.high, dtype=np.float32)

        def _clipped_act(obs_np: np.ndarray) -> np.ndarray:
            raw = np.asarray(
                act_fn(np.asarray(obs_np, dtype=np.float32)), dtype=np.float32
            ).reshape(-1)
            return np.clip(raw, low, high)

        for ep in range(max(0, episodes)):
            obs, _ = env.reset(seed=seed + EVAL_SEED_OFFSET + ep)
            ep_ret = 0.0
            ep_final = 0.0
            ep_any = False
            ep_len = 0
            done = False
            while not done:
                obs, rew, term, trunc, info = env.step(_clipped_act(obs))
                ep_ret += float(rew)
                step_solved = float(bool(solved_from_info(info)))
                ep_final = step_solved
                ep_any = ep_any or (step_solved > 0.0)
                ep_len += 1
                done = bool(term or trunc)
            returns.append(ep_ret)
            final_solved.append(ep_final)
            any_solved.append(float(ep_any))
            lengths.append(ep_len)
        out: dict[str, Any] = {
            "mean_return": float(np.mean(returns)) if returns else 0.0,
            "final_solved_rate": float(np.mean(final_solved)) if final_solved else 0.0,
            "any_step_solved_rate": float(np.mean(any_solved)) if any_solved else 0.0,
            "mean_episode_length": float(np.mean(lengths)) if lengths else 0.0,
        }
        if mimic_clips != 0 and env_id == "myoMimic-v0":
            total_clips = len(env.unwrapped.motion.names)
            n_clips = total_clips if mimic_clips < 0 else min(mimic_clips, total_clips)
            report = evaluate_mimic(_clipped_act, env, clips=range(n_clips))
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
