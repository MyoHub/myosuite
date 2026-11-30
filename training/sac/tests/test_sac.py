# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Unit, smoke, ONNX parity, CLI, and mjlab tests for ``myosuite_sac``."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_SAC_ROOT = Path(__file__).resolve().parents[1]
if str(_SAC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAC_ROOT))


@pytest.mark.tier1
def test_hypersphere_dem_actor_zeta_and_unbounded_gaussian_critic() -> None:
    from myosuite_sac.networks import (
        GaussianDistCritic,
        HypersphereNorm,
        SACActor,
        ZetaNoiseSampler,
    )

    torch.manual_seed(0)
    hnorm = HypersphereNorm(16)
    z = torch.randn(4, 16) * 9.0
    z_out = hnorm(z)
    rms = torch.sqrt(torch.mean(z_out * z_out, dim=-1)).numpy()
    np.testing.assert_allclose(rms, np.ones_like(rms), atol=1e-4)

    actor = SACActor(n_obs=24, n_act=8, num_envs=4, hidden_dim=128, use_dem=True)
    obs = torch.randn(4, 24)
    act, log_prob = actor(obs)
    assert act.shape == (4, 8)
    assert log_prob.shape == (4,)
    assert torch.isfinite(log_prob).all()
    det = actor.deterministic_action(obs)
    assert det.shape == (4, 8)
    assert bool((det.abs() <= 1.0).all())

    out_raw = actor.fc_out(actor.net(obs))
    _, _, explr_logits = torch.chunk(out_raw, 3, dim=-1)
    explr_w = actor._compute_explr_weights(explr_logits)
    np.testing.assert_allclose(
        explr_w.sum(dim=-1).detach().numpy(), np.full(4, 8.0), rtol=1e-5
    )

    zeta = ZetaNoiseSampler(num_envs=4, action_dim=8, zeta_mu=2.0, zeta_max=8)
    e1 = actor.explore(obs, noise_sampler=zeta, dones=torch.zeros(4))
    assert e1.shape == (4, 8)
    e_reset = actor.explore(obs, noise_sampler=zeta, dones=torch.ones(4))
    assert e_reset.shape == (4, 8)

    critic = GaussianDistCritic(n_obs=24, n_act=8, hidden_dim=128)
    with torch.no_grad():
        critic.fc_out.bias[:, :, 0] = -750.0
    means, stds = critic.forward_stacked(obs, act)
    assert means.shape == (2, 4)
    assert stds.shape == (2, 4)
    assert bool((stds > 0).all())
    assert float(means.mean().item()) < -700.0


@pytest.mark.tier1
def test_nstep_replay_buffer_and_normalizer() -> None:
    from myosuite_sac.buffer import EmpiricalNormalization, SimpleReplayBuffer

    norm = EmpiricalNormalization(shape=6)
    x = torch.randn(32, 6) * 4.0 + 2.0
    y = norm(x, update=True)
    assert y.shape == (32, 6)
    assert int(norm.count.item()) == 32

    rb_one = SimpleReplayBuffer(
        n_env=2, buffer_size=8, n_obs=4, n_act=2, n_steps=3, gamma=0.9
    )
    rb_one.extend(
        {
            "observations": torch.ones(2, 4),
            "actions": torch.zeros(2, 2),
            "next": {
                "observations": torch.full((2, 4), 2.0),
                "rewards": torch.full((2,), 5.0),
                "truncations": torch.zeros(2, dtype=torch.long),
                "dones": torch.zeros(2, dtype=torch.long),
            },
        }
    )
    b_one = rb_one.sample(batch_per_env=2)
    np.testing.assert_allclose(
        b_one["next"]["effective_n_steps"].numpy(), np.ones(4, dtype=np.float32)
    )
    np.testing.assert_allclose(
        b_one["next"]["rewards"].numpy(), np.full(4, 5.0, dtype=np.float32)
    )

    rb = SimpleReplayBuffer(
        n_env=2, buffer_size=8, n_obs=4, n_act=2, n_steps=3, gamma=0.9
    )
    for step in range(10):
        rb.extend(
            {
                "observations": torch.full((2, 4), float(step)),
                "actions": torch.zeros(2, 2),
                "next": {
                    "observations": torch.full((2, 4), float(step + 1)),
                    "rewards": torch.ones(2),
                    "truncations": torch.tensor([1 if step == 4 else 0, 0]),
                    "dones": torch.tensor([1 if step == 4 else 0, 0]),
                },
            }
        )
    batch = rb.sample(batch_per_env=4)
    assert batch["observations"].shape == (8, 4)
    assert batch["next"]["rewards"].shape == (8,)
    assert bool((batch["next"]["effective_n_steps"] >= 1.0).all())
    assert bool((batch["next"]["effective_n_steps"] <= 3.0).all())


@pytest.mark.tier2
def test_dimension_adaptive_sizing_and_alpha_scaling(tmp_path: Path) -> None:
    from myosuite_sac.train import SACConfig, train_sac

    with pytest.raises(ValueError, match="target_sigma"):
        train_sac(
            SACConfig(
                env_id="myoFingerReachFixed-v0",
                backend="cpu",
                target_sigma=0.6,
                max_global_steps=2,
                eval_episodes=0,
                export_onnx=False,
            )
        )

    with pytest.raises(ValueError, match="policy_frequency"):
        train_sac(
            SACConfig(
                env_id="myoFingerReachFixed-v0",
                backend="cpu",
                policy_frequency=0,
                max_global_steps=2,
                eval_episodes=0,
                export_onnx=False,
            )
        )

    run_dir = tmp_path / "adaptive_low_dof"
    summary = train_sac(
        SACConfig(
            env_id="myoFingerReachFixed-v0",
            backend="cpu",
            run_dir=run_dir,
            seed=2,
            num_envs=1,
            max_global_steps=4,
            buffer_size=16,
            batch_size=2,
            learning_starts=0,
            num_updates=2,
            policy_frequency=1,
            alpha_init=0.05,
            scale_alpha_by_action_dim=True,
            target_sigma=0.15,
            eval_episodes=0,
            log_every=0,
            export_onnx=False,
        )
    )
    assert summary["updates"] > 0
    assert summary["last_actor_loss"] != 0.0
    cfg_saved = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    ckpt = torch.load(
        run_dir / "model_final.pt", map_location="cpu", weights_only=False
    )
    n_act = int(ckpt["act_dim"])
    assert cfg_saved["resolved_actor_hidden_dim"] == 256
    assert cfg_saved["resolved_critic_hidden_dim"] == 512
    assert cfg_saved["resolved_gamma"] == 0.97
    np.testing.assert_allclose(
        cfg_saved["resolved_alpha_init"], 0.05 / n_act, rtol=1e-5
    )
    expected_h = 0.5 * n_act * math.log(2.0 * math.pi * math.e * 0.15**2)
    np.testing.assert_allclose(
        cfg_saved["resolved_target_entropy"], expected_h, rtol=1e-5
    )


@pytest.mark.tier2
def test_cpu_smoke_and_standalone_onnx_playback(tmp_path: Path) -> None:
    import gymnasium as gym
    from myosuite import make_env
    from myosuite.utils.onnx_checkpoint import read_onnx_checkpoint_metadata
    from myosuite.utils.onnxruntime_utils import require_onnxruntime
    from myosuite_sac.env import SACVecEnv
    from myosuite_sac.train import SACConfig, train_sac

    if hasattr(gym.vector, "AutoresetMode"):
        async_env = SACVecEnv(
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

    run_dir = tmp_path / "sac_cpu"
    summary = train_sac(
        SACConfig(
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
    assert meta["framework"] == "sac"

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
def test_sac_cli_entrypoint_exits_zero(tmp_path: Path) -> None:
    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover - Python 3.10
        tomllib = pytest.importorskip("tomli")  # type: ignore[assignment]
    from myosuite_sac.train import cli

    pyproject = _SAC_ROOT / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert data["project"]["scripts"]["myosuite-sac"] == "myosuite_sac.train:cli"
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
        "--scale-alpha-by-action-dim",
        "--target-sigma",
        "0.15",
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
    cfg_saved = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg_saved["scale_alpha_by_action_dim"] is True
    assert cfg_saved["target_sigma"] == 0.15


@pytest.mark.tier2
def test_mimic_final_eval_preserves_curve_return(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from myosuite.envs.myo.tasks.mimic.tracking.models import compiled_body
    from myosuite.envs.myo.tasks.mimic.tracking.motion import write_synthetic_clip
    from myosuite_sac.train import SACConfig, train_sac

    synth_root = tmp_path / "kit_synth"
    synth_root.mkdir(parents=True, exist_ok=True)
    write_synthetic_clip(
        synth_root / "walk.npz", compiled_body("myofullbody"), 1.5, 1.0, 0.3, 0
    )
    split_txt = synth_root / "kit_train.txt"
    split_txt.write_text("walk.npz\n", encoding="utf-8")
    monkeypatch.setenv("MYOSUITE_KIT_ROOT", str(synth_root))
    monkeypatch.setattr(
        "myosuite.envs.myo.tasks.mimic.tracking.kit_split", lambda _split: split_txt
    )

    summary = train_sac(
        SACConfig(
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
    from myosuite_sac.env import SACVecEnv, _resolve_mjlab_term_bounds
    from myosuite_sac.train import SACConfig, train_sac

    for env_id in ("myoElbowPose1D6MRandom-v0", "myoLegWalk-v0"):
        cpu_env = SACVecEnv(env_id, backend="cpu", num_envs=1, device="cpu")
        mj_env = SACVecEnv(env_id, backend="mjlab", num_envs=2, device="cpu")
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
    summary = train_sac(
        SACConfig(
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
