# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Unit, ONNX-export, and CPU/mjlab smoke tests for ``training/fast_dsac``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_FDSAC_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _FDSAC_ROOT.parents[1]
for _root in (_REPO_ROOT, _FDSAC_ROOT):
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))


@pytest.mark.tier1
def test_dem_actor_and_gaussian_dist_critic_contracts() -> None:
    from myosuite_fastdsac import (
        DEMActor,
        GaussianDistCritic,
        LearnedTempDEMActor,
    )

    actor = DEMActor(n_obs=12, n_act=6, num_envs=4, hidden_dim=64)
    obs = torch.randn(4, 12)
    act, logp, det_mean, explr_w = actor(obs, return_explr_weight=True)
    assert act.shape == (4, 6)
    assert logp.shape == (4, 1)
    assert det_mean.shape == (4, 6)
    assert explr_w.shape == (4, 6)
    assert bool((act.abs() <= 1.0).all())
    assert bool((det_mean.abs() <= 1.0).all())
    # Dimension-wise Entropy Modulation weights sum to action_dim (n_act = 6)
    np.testing.assert_allclose(
        explr_w.sum(dim=-1).detach().numpy(), np.full(4, 6.0), atol=1e-5
    )

    exp_act = actor.explore(obs, dones=torch.tensor([1, 0, 0, 1]), deterministic=False)
    assert exp_act.shape == (4, 6)
    assert bool((exp_act.abs() <= 1.0).all())

    lt_actor = LearnedTempDEMActor(
        n_obs=12,
        n_act=6,
        num_envs=4,
        hidden_dim=64,
        dem_temperature=1.2,
        temperature_min=0.25,
        temperature_max=5.0,
    )
    t_val = float(lt_actor.get_temperature().item())
    assert 0.25 <= t_val <= 5.0
    np.testing.assert_allclose(t_val, 1.2, atol=1e-4)

    critic = GaussianDistCritic(n_obs=12, n_act=6, hidden_dim=64)
    q1, q2 = critic(obs, act)
    assert q1.shape == (4, 2)
    assert q2.shape == (4, 2)
    assert bool((q1[:, 1] > 0.0).all())
    assert bool((q2[:, 1] > 0.0).all())


@pytest.mark.tier1
def test_nstep_replay_buffer_and_normalizers() -> None:
    from myosuite_fastdsac import (
        EmpiricalNormalization,
        RewardNormalizer,
        SimpleReplayBuffer,
    )

    norm = EmpiricalNormalization(shape=4)
    batch_in = torch.tensor([[1.0, 2.0, 3.0, 4.0], [3.0, 4.0, 5.0, 6.0]])
    out = norm(batch_in, update=True)
    assert out.shape == (2, 4)
    assert int(norm.count.item()) == 2

    rn = RewardNormalizer(num_envs=2, gamma=0.99, g_max=10.0)
    for _ in range(4):
        rn.update_stats(torch.tensor([1.5, -0.5]), torch.tensor([0, 1]))
    scaled = rn(torch.tensor([1.5, -0.5]))
    assert scaled.shape == (2,)
    assert bool(torch.isfinite(scaled).all())

    wrapped = SimpleReplayBuffer(
        n_env=1, buffer_size=8, n_obs=2, n_act=1, n_steps=3, gamma=0.5
    )
    for step in range(10):
        wrapped.extend(
            {
                "observations": torch.full((1, 2), float(step)),
                "actions": torch.zeros(1, 1),
                "next": {
                    "observations": torch.full((1, 2), float(step + 1)),
                    "rewards": torch.tensor([float(10 * (step + 1))]),
                    "dones": torch.zeros(1, dtype=torch.long),
                    "truncations": torch.zeros(1, dtype=torch.long),
                },
            }
        )
    torch.manual_seed(0)
    batch = wrapped.sample(batch_per_env=64)
    seam_mask = batch["observations"][:, 0] == 9.0
    assert bool(seam_mask.any())
    assert torch.allclose(
        batch["next"]["rewards"][seam_mask],
        torch.full_like(batch["next"]["rewards"][seam_mask], 100.0),
    )
    assert torch.allclose(
        batch["next"]["effective_n_steps"][seam_mask],
        torch.ones_like(batch["next"]["effective_n_steps"][seam_mask]),
    )


@pytest.mark.tier2
def test_cpu_smoke_and_standalone_onnx_playback(tmp_path: Path) -> None:
    import gymnasium as gym
    from myosuite import make_env
    from myosuite.utils.onnx_checkpoint import read_onnx_checkpoint_metadata
    from myosuite.utils.onnxruntime_utils import require_onnxruntime
    from myosuite_fastdsac.env import FastDSACVecEnv
    from myosuite_fastdsac.train import FastDSACConfig, train_fastdsac

    if hasattr(gym.vector, "AutoresetMode"):
        async_env = FastDSACVecEnv(
            "myoElbowPose1D6MRandom-v0",
            backend="cpu",
            num_envs=2,
            cpu_vec_mode="async",
            seed=5,
        )
        try:
            a_obs = async_env.reset()
            assert a_obs.shape == (2, async_env.num_obs)
            n_obs, rew, done, info = async_env.step(
                torch.zeros(2, async_env.num_actions)
            )
            assert n_obs.shape == (2, async_env.num_obs)
            assert rew.shape == (2,)
            assert done.shape == (2,)
            assert info["solved"].shape == (2,)
        finally:
            async_env.close()
    else:
        with pytest.raises(RuntimeError, match="gymnasium>=1.1"):
            FastDSACVecEnv(
                "myoElbowPose1D6MRandom-v0",
                backend="cpu",
                num_envs=2,
                cpu_vec_mode="async",
                seed=5,
            )

    run_dir = tmp_path / "fastdsac_cpu"
    summary = train_fastdsac(
        FastDSACConfig(
            env_id="myoElbowPose1D6MRandom-v0",
            backend="cpu",
            run_dir=run_dir,
            seed=3,
            num_envs=2,
            max_global_steps=12,
            buffer_size=32,
            batch_size=8,
            num_updates=1,
            actor_hidden_dim=64,
            critic_hidden_dim=64,
            learned_dem_temperature=True,
            learning_starts=4,
            eval_episodes=2,
            log_every=0,
            export_onnx=True,
        )
    )
    assert summary["updates"] > 0
    assert summary["eval_solved_rate"] is not None
    assert summary["eval_any_step_solved_rate"] is not None
    onnx_path = Path(summary["onnx_bundle"])
    assert onnx_path.is_file()
    assert Path(f"{onnx_path}.manifest.json").is_file()
    assert (run_dir / "manifest.json").is_file()

    meta = read_onnx_checkpoint_metadata(onnx_path)
    assert meta["framework"] == "fastdsac"

    ort = require_onnxruntime()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    env = make_env("myoElbowPose1D6MRandom-v0", backend="cpu")
    try:
        obs, _ = env.reset(seed=7)
        (act,) = sess.run(["action"], {"obs": obs.astype(np.float32)[None, :]})
        assert act.shape == (1, env.action_space.shape[0])
        assert bool(np.all(act[0] >= env.action_space.low - 1e-5))
        assert bool(np.all(act[0] <= env.action_space.high + 1e-5))
    finally:
        env.close()


@pytest.mark.tier2
def test_fastdsac_cli_entrypoint_exits_zero(tmp_path: Path) -> None:
    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover - Python 3.10
        tomllib = pytest.importorskip("tomli")  # type: ignore[assignment]
    from myosuite_fastdsac.train import cli

    pyproject = _FDSAC_ROOT / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert (
        data["project"]["scripts"]["myosuite-fastdsac"] == "myosuite_fastdsac.train:cli"
    )
    run_dir = tmp_path / "cli_smoke"
    argv = [
        "--env-id",
        "myoFingerReachFixed-v0",
        "--backend",
        "cpu",
        "--run-dir",
        str(run_dir),
        "--num-envs",
        "1",
        "--max-global-steps",
        "6",
        "--buffer-size",
        "16",
        "--batch-size",
        "4",
        "--learning-starts",
        "2",
        "--num-updates",
        "1",
        "--actor-hidden-dim",
        "64",
        "--critic-hidden-dim",
        "64",
        "--eval-episodes",
        "0",
        "--log-every",
        "0",
        "--no-export-onnx",
    ]
    with pytest.raises(SystemExit) as exc_info:
        sys.exit(cli(argv))
    assert exc_info.value.code == 0
    saved = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["env_steps"] == 6


@pytest.mark.tier2
def test_mimic_final_eval_preserves_curve_return(tmp_path: Path) -> None:
    from myosuite_fastdsac.train import FastDSACConfig, train_fastdsac

    summary = train_fastdsac(
        FastDSACConfig(
            env_id="myoMimic-v0",
            backend="cpu",
            run_dir=tmp_path / "mimic_eval_boundary",
            seed=1,
            num_envs=1,
            max_global_steps=4,
            buffer_size=16,
            batch_size=2,
            learning_starts=2,
            num_updates=1,
            actor_hidden_dim=64,
            critic_hidden_dim=64,
            eval_episodes=1,
            eval_every=4,
            eval_mimic_clips=1,
            log_every=0,
            export_onnx=False,
        )
    )
    assert len(summary["learning_curve"]) == 1
    assert summary["eval_return"] == summary["learning_curve"][-1]["mean_return"]
    assert summary["eval_return"] != 0.0
    assert "mimic_eval" in summary
    assert summary["mimic_eval"]["n_clips"] == 1


@pytest.mark.mjlab
def test_mjlab_action_bounds_and_gpu_smoke(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    from myosuite_fastdsac.env import FastDSACVecEnv, _resolve_mjlab_term_bounds
    from myosuite_fastdsac.train import FastDSACConfig, train_fastdsac

    for env_id in ("myoElbowPose1D6MRandom-v0", "myoLegWalk-v0"):
        cpu_env = FastDSACVecEnv(env_id, backend="cpu", num_envs=1, device="cpu")
        mj_env = FastDSACVecEnv(env_id, backend="mjlab", num_envs=2, device="cpu")
        try:
            np.testing.assert_allclose(
                mj_env.action_low.numpy(), cpu_env.action_low.numpy(), atol=1e-7
            )
            np.testing.assert_allclose(
                mj_env.action_high.numpy(), cpu_env.action_high.numpy(), atol=1e-7
            )
            unwrapped = mj_env._mjlab_env.unwrapped
            term_lo, term_hi = [], []
            for tname in unwrapped.action_manager.active_terms:
                lo, hi = _resolve_mjlab_term_bounds(
                    unwrapped.action_manager.get_term(tname),
                    unwrapped,
                    torch.device("cpu"),
                )
                term_lo.append(lo)
                term_hi.append(hi)
            np.testing.assert_allclose(
                torch.cat(term_lo).numpy(), cpu_env.action_low.numpy(), atol=1e-7
            )
            np.testing.assert_allclose(
                torch.cat(term_hi).numpy(), cpu_env.action_high.numpy(), atol=1e-7
            )
        finally:
            cpu_env.close()
            mj_env.close()

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for GPU mjlab smoke test")
    summary = train_fastdsac(
        FastDSACConfig(
            env_id="myoElbowPose1D6MRandom-v0",
            backend="mjlab",
            run_dir=tmp_path / "mjlab_smoke",
            num_envs=8,
            max_global_steps=8,
            buffer_size=32,
            batch_size=16,
            learning_starts=2,
            num_updates=1,
            actor_hidden_dim=64,
            critic_hidden_dim=64,
            eval_episodes=1,
            log_every=0,
            export_onnx=True,
        )
    )
    assert summary["updates"] > 0
    assert Path(summary["onnx_bundle"]).is_file()
