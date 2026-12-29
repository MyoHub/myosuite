# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""Policy rollout utilities for MyoSuite environments."""

from __future__ import annotations

import tempfile
import time as timer
from collections.abc import Callable
from pathlib import Path
from sys import platform
from typing import Any

import numpy as np

from myosuite.utils.prompt_utils import Prompt, prompt
from myosuite.utils.sb3_sweep import has_solved_flag, solved_from_info

#: Offset between training seeds and evaluation episode seeds.
EVAL_SEED_OFFSET = 10_000


def score_policy(
    env: Any,
    act_fn: Callable[[np.ndarray], np.ndarray],
    *,
    episodes: int,
    seed: int,
) -> dict[str, float | None]:
    """Score an ``obs -> action`` callable on seeded episodes of a CPU environment.

    Episode ``i`` is reset with ``seed + EVAL_SEED_OFFSET + i``, so every policy is scored
    on the same start states.

    Args:
        env: Gymnasium environment; the caller closes it.
        act_fn: Maps one observation to one environment action.
        episodes: Number of episodes (at least 1).
        seed: Training seed the evaluation seeds derive from.

    Returns:
        ``mean_return``, ``final_solved_rate`` (solved on the last step),
        ``any_step_solved_rate`` and ``mean_episode_length``. Both rates are ``None``
        when the env reports no ``solved`` flag.

    Raises:
        ValueError: If ``episodes`` is less than 1.
    """
    if episodes < 1:
        raise ValueError(f"episodes must be positive, got {episodes}")
    results, has_flag = [], False
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + EVAL_SEED_OFFSET + episode)
        total, solved, done = 0.0, [], False
        while not done:
            obs, reward, terminated, truncated, info = env.step(act_fn(obs))
            total += float(reward)
            solved.append(solved_from_info(info))
            has_flag |= has_solved_flag(info)
            done = bool(terminated or truncated)
        results.append((total, solved[-1], any(solved), len(solved)))
    mean = np.mean(np.asarray(results, dtype=np.float64), axis=0)
    return {
        "mean_return": float(mean[0]),
        "final_solved_rate": float(mean[1]) if has_flag else None,
        "any_step_solved_rate": float(mean[2]) if has_flag else None,
        "mean_episode_length": float(mean[3]),
    }


def examine_policy(
    env: Any,
    policy: Any,
    horizon: int = 1000,
    num_episodes: int = 1,
    mode: str = "exploration",
    render: str | None = None,
    camera_name: str | None = None,
    frame_size: tuple[int, int] = (640, 480),
    output_dir: str | Path | None = None,
    filename: str = "newvid",
    device_id: int = 0,
) -> Any:
    """Roll out a policy and return a :class:`~myosuite.logger.grouped_datasets.Trace`.

    Records are time-aligned, as in :mod:`myosuite.logger.examine_logs`: record
    ``t`` holds the observation, ``env_infos``, reward and ``done`` of state
    ``s_t`` and the action taken in it; the last record is the final state with
    a NaN action. Each state's info is logged once, so e.g. ``evaluate_success``
    counts every solved state once.

    Args:
        env: A :class:`~myosuite.envs.gymnasium_env.MyoGymnasiumEnv` instance.
        policy: Policy object exposing ``get_action(obs)``.
        horizon: Maximum steps per episode.
        num_episodes: Number of episodes to collect.
        mode: ``"exploration"`` uses stochastic actions; ``"evaluation"`` uses
            deterministic (mean) actions.
        render: ``"onscreen"`` / ``"offscreen"`` / ``None``.
        camera_name: Camera name (or id) for offscreen rendering; ``None`` uses
            the free camera.
        frame_size: ``(width, height)`` for offscreen frames.
        output_dir: Directory for saving MP4 files.
        filename: Base filename for saved videos.
        device_id: Unused; kept for signature compatibility.

    Returns:
        A :class:`~myosuite.logger.grouped_datasets.Trace` containing all
        rollout data grouped by episode (``Trial0``, ``Trial1``, …).
    """
    from myosuite.logger.grouped_datasets import Trace
    from myosuite.utils.video_io import write_video

    base_env = getattr(env, "unwrapped", env)
    env_spec = getattr(env, "spec", None) or getattr(base_env, "spec", None)
    env_id = (
        getattr(env, "id", None)
        or getattr(base_env, "id", None)
        or (env_spec.id if env_spec is not None else "env")
    )
    out_dir = Path(tempfile.gettempdir()) if output_dir is None else Path(output_dir)

    trace = Trace(f"{env_id}_rollouts")
    exp_t0 = timer.time()

    frames: np.ndarray | None = None
    renderer = None
    if render == "onscreen":
        base_env.render_mode = "human"
        try:
            env.render_mode = "human"
        except AttributeError:
            pass
    elif render == "offscreen":
        from myosuite.viz.mj_renderer import MJRenderer

        # env.render() returns None without a render_mode: render offscreen here.
        renderer = MJRenderer(base_env.model, base_env.data)
        frames = np.zeros((horizon, frame_size[1], frame_size[0], 3), dtype=np.uint8)

    dt = getattr(base_env, "dt", None)
    try:
        for ep in range(num_episodes):
            ep_t0 = timer.time()
            group_key = "Trial" + str(ep)
            trace.create_group(group_key)
            prompt(f"Episode {ep}", end=":> ", type=Prompt.INFO)

            obs, _ = env.reset()
            # reset() returns no info; forward() evaluates the reset state s_0.
            _, rwd, _, _, env_info = base_env.forward()
            done = False
            t = 0
            ep_rwd = 0.0

            while t < horizon and not done:
                act = (
                    policy.get_action(obs)[0]
                    if mode == "exploration"
                    else policy.get_action(obs)[1]["evaluation"]
                )

                if renderer is not None and frames is not None:
                    frames[t] = renderer.render_offscreen(
                        width=frame_size[0],
                        height=frame_size[1],
                        camera_id=camera_name,
                    )
                    prompt(str(t), end=", ", flush=True, type=Prompt.INFO)
                elif render == "onscreen":
                    env.render()

                # log s_t, then step s_t -> s_{t+1}
                trace.append_datums(
                    group_key=group_key,
                    dataset_key_val=dict(
                        time=t * dt if dt is not None else t,
                        observations=obs,
                        actions=act.copy(),
                        rewards=rwd,
                        env_infos=env_info,
                        done=done,
                    ),
                )

                obs, rwd, terminated, truncated, env_info = env.step(act)
                done = terminated or truncated
                t += 1
                ep_rwd += rwd

            # final state s_T: no action is taken
            trace.append_datums(
                group_key=group_key,
                dataset_key_val=dict(
                    time=t * dt if dt is not None else t,
                    observations=obs,
                    actions=np.full(env.action_space.shape, np.nan),
                    rewards=rwd,
                    env_infos=env_info,
                    done=done,
                ),
            )

            prompt(
                f"Episode {ep}:> Finished in {(timer.time() - ep_t0):0.4f} sec. "
                f"Total rewards {ep_rwd}",
                type=Prompt.INFO,
            )

            if frames is not None:
                out_dir.mkdir(parents=True, exist_ok=True)
                file_name = str(out_dir / (filename + str(ep) + ".mp4"))
                if platform == "darwin":
                    write_video(
                        file_name,
                        np.asarray(frames[:t]),
                        outputdict={"-pix_fmt": "yuv420p"},
                    )
                else:
                    write_video(file_name, np.asarray(frames[:t]))
                prompt("saved: " + file_name, type=Prompt.ALWAYS)
    finally:
        if renderer is not None:
            renderer.close()

    prompt("Total time taken = %f" % (timer.time() - exp_t0), type=Prompt.INFO)
    trace.stack()
    return trace
