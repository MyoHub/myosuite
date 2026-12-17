# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""``myoLegWalkSpeed-v1``: a forward speed command drawn per episode, observed,
and tracked by the velocity reward and the success flags (myo-sim 0.3 body)."""

from __future__ import annotations

import re

import numpy as np
import pytest

from myosuite import make_env
from myosuite.core.registry import runs_on_installed_myo_sim
from myosuite.terms.base_reward import LOCOMOTION_VEL_TOL

pytestmark = pytest.mark.tier1

ENV_ID = "myoLegWalkSpeed-v1"
needs_series = pytest.mark.skipif(
    not runs_on_installed_myo_sim(ENV_ID), reason=f"{ENV_ID} needs myo-sim 0.3"
)


def test_other_installations_refuse_the_task() -> None:
    """Without the 0.3 models, make_env names the series to install."""
    if runs_on_installed_myo_sim(ENV_ID):
        pytest.skip("myo-sim 0.3 is installed")
    with pytest.raises(ImportError, match=re.escape('"myo-sim==0.3.*"')):
        make_env(ENV_ID)


@needs_series
def test_speed_command_is_drawn_per_episode_and_observed() -> None:
    """Each reset draws a command in range, and the observation carries it."""
    with make_env(ENV_ID) as env:
        task = env.unwrapped
        low, high = task.speed_range
        commands = []
        for seed in range(5):
            obs, _ = env.reset(seed=seed)
            obs_dict = task._get_obs_dict(task._accessor)
            keys = task.obs_keys[: task.obs_keys.index("speed_cmd")]
            offset = sum(np.asarray(obs_dict[key]).size for key in keys)
            assert low <= task.speed_cmd <= high
            assert obs[offset] == np.float32(task.speed_cmd)
            commands.append(task.speed_cmd)
        assert len(set(commands)) == len(commands)


@needs_series
def test_reward_and_success_track_the_command() -> None:
    """The velocity reward and on_target flag use the episode's command."""
    with make_env(ENV_ID) as env:
        task = env.unwrapped
        env.reset(seed=0)
        _, _, terminated, _, info = env.step(
            np.zeros(env.action_space.shape, np.float32)
        )
        vx, vy = task._get_obs_dict(task._accessor)["com_vel"][0]
        rwd = info["rwd_dict"]
        expected = np.exp(-((task.speed_cmd - vy) ** 2)) + np.exp(-(vx**2))
        assert rwd["vel_reward"] == pytest.approx(expected)
        on_target = np.hypot(vx, task.speed_cmd - vy) < LOCOMOTION_VEL_TOL
        assert bool(rwd["on_target"]) == bool(on_target and not terminated)


@needs_series
def test_same_seed_gives_the_same_command_and_start() -> None:
    """reset(seed=...) fixes the command and the first observation."""
    with make_env(ENV_ID) as env:
        first, _ = env.reset(seed=3)
        command = env.unwrapped.speed_cmd
        env.reset(seed=4)
        again, _ = env.reset(seed=3)
        assert env.unwrapped.speed_cmd == command
        np.testing.assert_array_equal(first, again)


@needs_series
def test_other_reset_types_are_rejected() -> None:
    """Only the standing posture exists; the 0.2 reset keyframes do not."""
    with pytest.raises(ValueError, match="standing posture"):
        make_env(ENV_ID, reset_type="random")
