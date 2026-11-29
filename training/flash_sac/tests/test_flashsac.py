# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Unit, ONNX-export, and CPU/mjlab smoke tests for ``training/flash_sac``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_FSAC_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _FSAC_ROOT.parents[1]
for _root in (_REPO_ROOT, _FSAC_ROOT):
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))


@pytest.mark.tier1
def test_unit_norm_layers_and_actor_critic_shapes() -> None:
    from myosuite_flashsac import (
        FlashSACActor,
        FlashSACDoubleCritic,
        FlashSACTemperature,
        ZetaNoiseSampler,
    )

    actor = FlashSACActor(input_dim=12, action_dim=6, hidden_dim=32, num_blocks=2)
    critic = FlashSACDoubleCritic(
        obs_dim=12,
        action_dim=6,
        hidden_dim=64,
        num_blocks=2,
        num_bins=51,
        min_v=-5.0,
        max_v=5.0,
    )
    temp = FlashSACTemperature(initial_value=0.02)

    # Perturb weights, then verify unit-sphere projection invariants
    with torch.no_grad():
        actor.embedder.w.w.weight.mul_(3.5)
        actor.embedder.norm.weight.mul_(2.5)
        actor.post_norm.weight.mul_(4.0)
        critic.embedder.w.weight.mul_(3.0)
    actor.normalize_parameters()
    critic.normalize_parameters()

    row_norms = actor.embedder.w.w.weight.norm(dim=-1).detach().numpy()
    np.testing.assert_allclose(row_norms, np.ones_like(row_norms), atol=1e-5)
    bn_sq = float(
        (
            actor.embedder.norm.weight.square().sum()
            + actor.embedder.norm.bias.square().sum()
        ).item()
    )
    np.testing.assert_allclose(bn_sq, 12.0, atol=1e-4)
    rms_sq = float(actor.post_norm.weight.square().sum().item())
    np.testing.assert_allclose(rms_sq, 32.0, atol=1e-4)

    ens_norms = critic.embedder.w.weight.norm(dim=-1).detach().numpy()
    np.testing.assert_allclose(ens_norms, np.ones_like(ens_norms), atol=1e-5)

    obs = torch.randn(8, 12)
    act, log_prob = actor(obs, training=True)
    det = actor.deterministic_action(obs)
    assert act.shape == (8, 6)
    assert det.shape == (8, 6)
    assert log_prob.shape == (8,)
    assert bool((act.abs() <= 1.0).all())
    assert bool((det.abs() <= 1.0).all())

    qs, q_logp = critic(obs, act, training=True)
    assert qs.shape == (2, 8)
    assert q_logp.shape == (2, 8, 51)
    np.testing.assert_allclose(
        q_logp.exp().sum(dim=-1).detach().numpy(), np.ones((2, 8)), atol=1e-5
    )
    np.testing.assert_allclose(float(temp().item()), 0.02, atol=1e-6)

    sampler = ZetaNoiseSampler(num_envs=4, action_dim=6, zeta_mu=2.0, zeta_max=8)
    s_obs = torch.randn(4, 12)
    a1 = sampler.sample(actor, s_obs, dones=torch.tensor([0, 1, 0, 0]))
    assert a1.shape == (4, 6)
    assert bool((a1.abs() <= 1.0).all())


@pytest.mark.tier1
def test_categorical_projection_and_nstep_buffer() -> None:
    from myosuite_flashsac import RewardNormalizer, SimpleReplayBuffer
    from myosuite_flashsac.train import (
        _compute_categorical_td_target,
        _select_min_q_log_probs,
    )

    next_qs = torch.tensor([[2.0, -1.0], [0.5, 1.5]])
    raw_logits = torch.randn(2, 2, 21)
    log_probs = torch.log_softmax(raw_logits, dim=-1)
    sel = _select_min_q_log_probs(next_qs, log_probs)
    np.testing.assert_allclose(sel[0].numpy(), log_probs[1, 0].numpy(), atol=1e-6)
    np.testing.assert_allclose(sel[1].numpy(), log_probs[0, 1].numpy(), atol=1e-6)

    bins = torch.linspace(-5.0, 5.0, 21)
    proj = _compute_categorical_td_target(
        target_log_probs=sel,
        reward=torch.tensor([0.5, -0.5]),
        bootstrap=torch.tensor([1.0, 0.0]),
        actor_entropy=torch.tensor([-0.2, 0.1]),
        discount=torch.tensor([0.99, 0.99]),
        bin_values=bins,
        min_v=-5.0,
        max_v=5.0,
    )
    assert proj.shape == (2, 21)
    np.testing.assert_allclose(proj.sum(dim=-1).numpy(), np.ones(2), atol=1e-5)

    rn = RewardNormalizer(num_envs=2, gamma=0.99, g_max=5.0)
    for _ in range(5):
        rn.update(torch.tensor([2.0, -1.0]), torch.tensor([0, 1]))
    scaled = rn.scale(torch.tensor([2.0, -1.0]))
    assert scaled.shape == (2,)
    assert bool(torch.isfinite(scaled).all())

    # Wrapped circular-buffer seam test (buffer_size=8, n_steps=3, 10 extends)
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
    from myosuite_flashsac.env import FlashSACVecEnv
    from myosuite_flashsac.train import FlashSACConfig, train_flashsac

    if hasattr(gym.vector, "AutoresetMode"):
        async_env = FlashSACVecEnv(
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
            FlashSACVecEnv(
                "myoElbowPose1D6MRandom-v0",
                backend="cpu",
                num_envs=2,
                cpu_vec_mode="async",
                seed=5,
            )

    run_dir = tmp_path / "flashsac_cpu"
    summary = train_flashsac(
        FlashSACConfig(
            env_id="myoElbowPose1D6MRandom-v0",
            backend="cpu",
            run_dir=run_dir,
            seed=3,
            num_envs=2,
            max_global_steps=12,
            buffer_size=32,
            batch_size=8,
            num_updates=1,
            actor_hidden_dim=32,
            critic_hidden_dim=64,
            actor_num_blocks=1,
            critic_num_blocks=1,
            num_bins=21,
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
    assert meta["framework"] == "flashsac"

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
def test_flashsac_cli_entrypoint_exits_zero(tmp_path: Path) -> None:
    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover - Python 3.10
        tomllib = pytest.importorskip("tomli")  # type: ignore[assignment]
    from myosuite_flashsac.train import cli

    pyproject = _FSAC_ROOT / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert (
        data["project"]["scripts"]["myosuite-flashsac"] == "myosuite_flashsac.train:cli"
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
        "32",
        "--critic-hidden-dim",
        "32",
        "--actor-num-blocks",
        "1",
        "--critic-num-blocks",
        "1",
        "--num-bins",
        "11",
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
    from myosuite_flashsac.train import FlashSACConfig, train_flashsac

    summary = train_flashsac(
        FlashSACConfig(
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
            actor_hidden_dim=32,
            critic_hidden_dim=32,
            actor_num_blocks=1,
            critic_num_blocks=1,
            num_bins=11,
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
    from myosuite_flashsac.env import FlashSACVecEnv, _resolve_mjlab_term_bounds
    from myosuite_flashsac.train import FlashSACConfig, train_flashsac

    for env_id in ("myoElbowPose1D6MRandom-v0", "myoLegWalk-v0"):
        cpu_env = FlashSACVecEnv(env_id, backend="cpu", num_envs=1, device="cpu")
        mj_env = FlashSACVecEnv(env_id, backend="mjlab", num_envs=2, device="cpu")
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
    summary = train_flashsac(
        FlashSACConfig(
            env_id="myoElbowPose1D6MRandom-v0",
            backend="mjlab",
            run_dir=tmp_path / "mjlab_smoke",
            num_envs=8,
            max_global_steps=8,
            buffer_size=32,
            batch_size=16,
            learning_starts=2,
            num_updates=1,
            actor_hidden_dim=32,
            critic_hidden_dim=64,
            actor_num_blocks=1,
            critic_num_blocks=1,
            num_bins=21,
            eval_episodes=1,
            log_every=0,
            export_onnx=True,
        )
    )
    assert summary["updates"] > 0
    assert Path(summary["onnx_bundle"]).is_file()
