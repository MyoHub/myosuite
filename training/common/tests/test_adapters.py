# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Vector-environment adapter contracts on the CPU and ``mjlab`` backends."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from myosuite_training.adapters import (  # noqa: E402
    VecEnvAdapter,
    resolve_device,
    scale_unit_actions,
)

ELBOW = "myoElbowPose1D6MRandom-v0"


@pytest.mark.tier1
def test_import_needs_no_torch() -> None:
    code = "import sys, myosuite_training; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.tier1
def test_scale_unit_actions_maps_and_clamps() -> None:
    low, high = torch.tensor([0.0, -2.0]), torch.tensor([1.0, 2.0])
    out = scale_unit_actions(torch.tensor([[-1.0, 0.0], [3.0, 0.5]]), low, high)
    torch.testing.assert_close(out, torch.tensor([[0.0, 0.0], [1.0, 1.0]]))
    assert resolve_device("cpu", "mjlab") == torch.device("cpu")
    assert resolve_device("auto", "cpu") == torch.device("cpu")


@pytest.mark.tier2
def test_cpu_adapter_time_out_captures_terminal_obs() -> None:
    vec = VecEnvAdapter(ELBOW, backend="cpu", num_envs=2, seed=3)
    try:
        horizon = vec._cpu_envs[0].spec.max_episode_steps
        obs = vec.reset()
        assert obs.shape == (2, vec.num_obs) and obs.dtype == torch.float32
        assert vec.num_actions == 6
        zeros = torch.zeros(2, vec.num_actions)
        for _ in range(horizon - 1):
            next_obs, rew, done, info = vec.step(zeros)
            assert done.tolist() == [0, 0]
            torch.testing.assert_close(next_obs, info["terminal_obs"])
        next_obs, rew, done, info = vec.step(zeros)
        assert rew.shape == (2,) and info["solved"].shape == (2,)
        assert done.tolist() == [1, 1]
        assert info["time_outs"].tolist() == [1, 1]
        # next_obs is the post-reset observation; terminal_obs is a separate tensor.
        assert not torch.equal(next_obs, info["terminal_obs"])
        assert next_obs.data_ptr() != info["terminal_obs"].data_ptr()
    finally:
        vec.close()


@pytest.mark.tier2
def test_async_cpu_adapter_matches_sync_contract() -> None:
    import gymnasium as gym

    if not hasattr(gym.vector, "AutoresetMode"):
        pytest.skip("cpu_vec_mode='async' needs gymnasium>=1.1")
    vec = VecEnvAdapter(ELBOW, backend="cpu", num_envs=2, seed=3, cpu_vec_mode="async")
    try:
        obs = vec.reset()
        assert obs.shape == (2, vec.num_obs)
        zeros = torch.zeros(2, vec.num_actions)
        for _ in range(99):
            vec.step(zeros)
        next_obs, _, done, info = vec.step(zeros)
        assert done.tolist() == [1, 1]
        assert info["time_outs"].tolist() == [1, 1]
        assert not torch.equal(next_obs, info["terminal_obs"])
    finally:
        vec.close()


@pytest.mark.tier2
def test_cpu_adapter_scales_unit_actions_to_env_bounds() -> None:
    """``myoMimic-v0`` acts in ``[0, 1]``: a unit action of ``-1`` must reach the env as ``0``."""
    from myosuite.envs.myo.tasks.mimic.tracking import MissingMotionData

    try:
        vec = VecEnvAdapter("myoMimic-v0", backend="cpu", num_envs=1, seed=0)
    except MissingMotionData:
        pytest.skip("needs the KIT clips of myoMimic-v0")
    try:
        assert float(vec.action_low.min()) == 0.0
        assert float(vec.action_high.max()) == 1.0
        env = vec._cpu_envs[0]
        sent: list[np.ndarray] = []
        original_step = env.step

        def _record(action: np.ndarray):  # type: ignore[no-untyped-def]
            sent.append(np.asarray(action))
            return original_step(action)

        env.step = _record  # type: ignore[method-assign]
        vec.reset()
        vec.step(-torch.ones(1, vec.num_actions))
        np.testing.assert_allclose(sent[0], 0.0)
    finally:
        vec.close()


@pytest.mark.tier2
@pytest.mark.mjlab
def test_mjlab_adapter_partial_time_out_and_bounds() -> None:
    pytest.importorskip("mjlab")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    vec = VecEnvAdapter(ELBOW, backend="mjlab", num_envs=2, device=device, seed=7)
    cpu = VecEnvAdapter(ELBOW, backend="cpu", num_envs=1)
    try:
        torch.testing.assert_close(vec.action_low.cpu(), cpu.action_low)
        torch.testing.assert_close(vec.action_high.cpu(), cpu.action_high)
        assert vec.num_obs == cpu.num_obs
        vec.reset()
        unwrapped = vec._mjlab_env.unwrapped
        unwrapped.episode_length_buf[0] = unwrapped.max_episode_length - 1
        unwrapped.episode_length_buf[1] = 1
        next_obs, rew, done, info = vec.step(
            torch.zeros(2, vec.num_actions, device=vec.device)
        )
        assert done.tolist() == [1, 0]
        assert info["time_outs"].tolist() == [1, 0]
        torch.testing.assert_close(next_obs[1], info["terminal_obs"][1])
        assert next_obs.data_ptr() != info["terminal_obs"].data_ptr()
        assert int(unwrapped.episode_length_buf[0]) == 0
    finally:
        vec.close()
        cpu.close()


@pytest.mark.tier2
@pytest.mark.mjlab
@pytest.mark.parametrize("env_id", [ELBOW, "myoLegWalk-v0"])
def test_mjlab_term_bounds_match_cpu_action_space(env_id: str) -> None:
    """The action-term fallback (used without a CPU twin) agrees with the CPU bounds."""
    pytest.importorskip("mjlab")
    from myosuite_training.adapters import _resolve_mjlab_term_bounds

    vec = VecEnvAdapter(env_id, backend="mjlab", num_envs=2, device="cpu")
    cpu = VecEnvAdapter(env_id, backend="cpu", num_envs=1)
    try:
        unwrapped = vec._mjlab_env.unwrapped
        bounds = [
            _resolve_mjlab_term_bounds(
                unwrapped.action_manager.get_term(name), unwrapped, vec.device
            )
            for name in unwrapped.action_manager.active_terms
        ]
        torch.testing.assert_close(torch.cat([lo for lo, _ in bounds]), cpu.action_low)
        torch.testing.assert_close(torch.cat([hi for _, hi in bounds]), cpu.action_high)
    finally:
        vec.close()
        cpu.close()
