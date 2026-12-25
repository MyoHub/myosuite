# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Unit, smoke, ONNX parity, CLI, and mjlab tests for ``myosuite_sac``."""

from __future__ import annotations

import dataclasses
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


def _use_synthetic_mimic_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seconds: float = 1.5
) -> None:
    """Point ``myoMimic-v0`` at one synthetic walking clip (no download)."""
    from myosuite.envs.myo.tasks.mimic.tracking.models import compiled_body
    from myosuite.envs.myo.tasks.mimic.tracking.motion import write_synthetic_clip

    root = tmp_path / "kit_synth"
    root.mkdir(parents=True, exist_ok=True)
    write_synthetic_clip(
        root / "walk.npz", compiled_body("myofullbody"), seconds, 1.0, 0.3, 0
    )
    split_txt = root / "kit_train.txt"
    split_txt.write_text("walk.npz\n", encoding="utf-8")
    monkeypatch.setenv("MYOSUITE_KIT_ROOT", str(root))
    monkeypatch.setattr(
        "myosuite.envs.myo.tasks.mimic.tracking.kit_split", lambda _split: split_txt
    )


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

    actor = SACActor(n_obs=24, n_act=8, num_envs=4, hidden_dim=128, init_std=0.35)
    obs_zero = torch.zeros(4, 24)
    _, init_std_vec = actor.get_mean_and_std(obs_zero)
    assert bool(((init_std_vec > 0.2) & (init_std_vec < 0.5)).all())
    np.testing.assert_allclose(float(init_std_vec.mean().item()), 0.35, rtol=1e-1)
    high_dof_actor = SACActor(n_obs=64, n_act=275, num_envs=2, hidden_dim=512)
    assert high_dof_actor.fc_out.in_features >= 256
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
    # The noise is held for cur_n steps; a finished episode redraws only its own noise.
    zeta.sample_noise(dones=torch.ones(4))
    zeta.cur_n.fill_(3)
    held = zeta.cached_noise.clone()
    torch.testing.assert_close(zeta.sample_noise(), held)
    redrawn = zeta.sample_noise(dones=torch.tensor([0.0, 1.0, 0.0, 0.0]))
    torch.testing.assert_close(redrawn[[0, 2, 3]], held[[0, 2, 3]])
    assert not torch.allclose(redrawn[1], held[1])
    assert not torch.allclose(zeta.sample_noise()[0], held[0])

    critic = GaussianDistCritic(n_obs=24, n_act=8, hidden_dim=128)
    with torch.no_grad():
        critic.fc_out.bias[:, :, 0] = -750.0
    means, stds = critic.forward_stacked(obs, act)
    assert means.shape == (2, 4)
    assert stds.shape == (2, 4)
    assert bool((stds > 0).all())
    assert float(means.mean().item()) < -700.0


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
    assert cfg_saved["resolved_batch_size"] == 2
    assert cfg_saved["resolved_num_updates"] == 2
    np.testing.assert_allclose(
        cfg_saved["resolved_alpha_init"], 0.05 / n_act, rtol=1e-5
    )
    expected_h = 0.5 * n_act * math.log(2.0 * math.pi * math.e * 0.15**2)
    np.testing.assert_allclose(
        cfg_saved["resolved_target_entropy"], expected_h, rtol=1e-5
    )


@pytest.mark.tier2
def test_cpu_smoke_and_standalone_onnx_playback(tmp_path: Path) -> None:
    from myosuite import make_env
    from myosuite.utils.onnx_checkpoint import read_onnx_checkpoint_metadata
    from myosuite.utils.onnxruntime_utils import require_onnxruntime
    from myosuite_sac.train import SACConfig, train_sac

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
            eval_every=5,
            log_every=0,
            export_onnx=True,
        )
    )
    assert summary["updates"] > 0
    curve = summary["learning_curve"]
    assert [p["global_step"] for p in curve] == [5, 10, 12]
    assert all("train_wall_s" in p for p in curve)
    # results_table refuses seeds that differ in num_envs; it needs the field.
    assert summary["method"] == "sac" and summary["num_envs"] == 2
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
    from myosuite_sac.train import SACConfig, train_sac

    _use_synthetic_mimic_clip(tmp_path, monkeypatch)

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


@pytest.mark.tier2
def test_zero_eval_episodes_still_scores_mimic_clips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from myosuite_sac.train import SACConfig, train_sac

    _use_synthetic_mimic_clip(tmp_path, monkeypatch)
    summary = train_sac(
        SACConfig(
            env_id="myoMimic-v0",
            run_dir=tmp_path / "run",
            num_envs=1,
            max_global_steps=4,
            batch_size=2,
            learning_starts=2,
            actor_hidden_dim=32,
            critic_hidden_dim=32,
            eval_episodes=0,
            eval_mimic_clips=1,
            log_every=0,
            export_onnx=False,
        )
    )
    assert summary["mimic_eval"]["n_clips"] == 1
    assert summary["eval_return"] is None and summary["learning_curve"] == []


@pytest.mark.tier2
def test_zero_one_action_space_scaled_exactly_once_in_train_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from myosuite_sac.train import SACConfig, train_sac
    from myosuite_training.adapters import VecEnvAdapter

    _use_synthetic_mimic_clip(tmp_path, monkeypatch)

    applied: list[np.ndarray] = []
    orig_init = VecEnvAdapter.__init__

    def _recording_init(self: VecEnvAdapter, *args: object, **kwargs: object) -> None:
        orig_init(self, *args, **kwargs)  # type: ignore[arg-type]
        raw_env = self._cpu_envs[0]
        orig_step = raw_env.step

        def _rec_step(act: np.ndarray):
            applied.append(np.asarray(act, dtype=np.float32).copy())
            return orig_step(act)

        raw_env.step = _rec_step  # type: ignore[method-assign]

    monkeypatch.setattr(VecEnvAdapter, "__init__", _recording_init)
    monkeypatch.setattr(
        torch.Tensor,
        "uniform_",
        lambda self, *_a, **_k: self.fill_(-1.0),
    )

    train_sac(
        SACConfig(
            env_id="myoMimic-v0",
            backend="cpu",
            run_dir=tmp_path / "mimic_scale_once",
            seed=1,
            num_envs=1,
            max_global_steps=2,
            buffer_size=8,
            batch_size=2,
            learning_starts=4,
            num_updates=1,
            actor_hidden_dim=32,
            critic_hidden_dim=32,
            eval_episodes=0,
            log_every=0,
            export_onnx=False,
        )
    )
    assert len(applied) == 2
    # u = -1 on Box(0, 1) must apply 0.0 (not 0.5 from double scaling)
    np.testing.assert_allclose(applied[0], np.zeros_like(applied[0]), atol=1e-6)


@pytest.mark.tier2
def test_mimic_eval_starts_do_not_depend_on_the_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Evaluation episode ``i`` starts where a fresh env reset with its seed starts.

    ``myoMimic-v0`` trains with adaptive start states; an evaluator that kept them
    let each policy's earlier episodes move its later starts.
    """
    from myosuite import make_env
    from myosuite_sac.networks import SACActor
    from myosuite_sac.train import evaluate_actor

    _use_synthetic_mimic_clip(tmp_path, monkeypatch, seconds=6.0)
    episodes, seed = 4, 1
    fresh = []
    for ep in range(episodes):
        env = make_env("myoMimic-v0", backend="cpu")
        fresh.append(np.asarray(env.reset(seed=seed + 10_000 + ep)[0]))
        env.close()
    n_obs, n_act = fresh[0].shape[0], int(env.action_space.shape[0])

    starts: list[np.ndarray] = []
    env_cls = type(env.unwrapped)
    orig_reset = env_cls.reset

    def _recording_reset(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        out = orig_reset(self, *args, **kwargs)
        starts.append(np.asarray(out[0]).copy())
        return out

    monkeypatch.setattr(env_cls, "reset", _recording_reset)
    for bias in (-5.0, 5.0):  # all muscles off, then all on
        actor = SACActor(n_obs=n_obs, n_act=n_act, num_envs=1, hidden_dim=32)
        with torch.no_grad():
            actor.fc_out.weight.zero_()
            actor.fc_out.bias[:n_act].fill_(bias)
        starts.clear()
        evaluate_actor(
            env_id="myoMimic-v0",
            actor=actor,
            obs_normalizer=None,
            action_low=torch.zeros(n_act),
            action_high=torch.ones(n_act),
            episodes=episodes,
            seed=seed,
            device=torch.device("cpu"),
        )
        assert len(starts) == episodes
        for ep in range(episodes):
            np.testing.assert_array_equal(
                starts[ep], fresh[ep], err_msg=f"episode {ep}"
            )


@pytest.mark.mjlab
def test_mjlab_gpu_smoke(tmp_path: Path) -> None:
    """Adapter bounds and partial resets are covered in training/common/tests."""
    pytest.importorskip("mjlab")
    from myosuite_sac.train import SACConfig, train_sac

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


def test_actor_and_critic_heads_return_float32_under_bfloat16_autocast() -> None:
    """Actor log-probs and critic Q-distributions must stay float32 under bf16 autocast."""
    from myosuite_sac.networks import GaussianDistCritic, SACActor

    torch.manual_seed(0)
    actor = SACActor(n_obs=12, n_act=6, num_envs=4, hidden_dim=64, init_std=0.003)
    critic = GaussianDistCritic(n_obs=12, n_act=6, hidden_dim=64)
    with torch.no_grad():
        actor.fc_out.weight.zero_()
        actor.fc_out.bias[:6].fill_(1.0037)
        critic.fc_out.weight.zero_()
        critic.fc_out.bias[:, :, 0] = -701.3
    obs = torch.randn(4, 12)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mean, std = actor.get_mean_and_std(obs)
        act, logp = actor(obs)
        det = actor.deterministic_action(obs)
        q_means, q_stds = critic.forward_stacked(obs, act)
    assert mean.dtype == torch.float32 and std.dtype == torch.float32
    assert act.dtype == torch.float32 and logp.dtype == torch.float32
    assert det.dtype == torch.float32
    assert q_means.dtype == torch.float32 and q_stds.dtype == torch.float32
    np.testing.assert_allclose(mean.detach().numpy(), 1.0037, atol=1e-5)
    np.testing.assert_allclose(q_means.detach().numpy(), -701.3, atol=1e-4)
    assert torch.isfinite(logp).all() and torch.isfinite(q_means).all()


def test_benchmark_script_runs_the_sac_arm(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "sac_benchmark_ppo", _SAC_ROOT / "scripts" / "benchmark_ppo.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    elbow = "myoElbowPose1D6MRandom-v0"
    mod.main(
        [
            "--backend", "cpu", "--env-id", elbow, "--num-envs", "2",
            "--env-steps", "40", "--batch-size", "8", "--eval-episodes", "1",
            "--out-dir", str(tmp_path),
        ]
    )  # fmt: skip
    summary = json.loads(
        (tmp_path / "cpu" / elbow / "sac_s1" / "summary.json").read_text()
    )
    assert summary["env_steps"] == 40 and summary["eval_return"] is not None


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("done", "timeout", "n_steps", "expected"),
    [
        (1, 0, 3, 1.0),  # terminal: the reward alone
        (1, 1, 3, 1.0 + 0.5**3 * 2.5),  # time-out: bootstraps
        (0, 0, 2, 1.0 + 0.5**2 * 2.5),  # window shortened to 2 steps
    ],
)
def test_soft_critic_target(
    done: int, timeout: int, n_steps: int, expected: float
) -> None:
    """Next value 2 and entropy term -0.25 * -2 = 0.5, at gamma 0.5 and reward 1."""
    from myosuite_sac.train import soft_critic_target
    from myosuite_training.buffer import bootstrap_discount

    batch = {
        "dones": torch.tensor([done]),
        "truncations": torch.tensor([timeout]),
        "effective_n_steps": torch.tensor([float(n_steps)]),
    }
    target = soft_critic_target(
        torch.tensor([1.0]),
        *bootstrap_discount(batch, 0.5),
        torch.tensor([2.0]),
        torch.tensor([-2.0]),
        torch.tensor(0.25),
    )
    torch.testing.assert_close(target, torch.tensor([expected]))


def test_rejected_request_keeps_the_previous_summary(tmp_path: Path) -> None:
    """A request refused before training must not remove an earlier result."""
    from myosuite_sac.train import SACConfig, train_sac

    (tmp_path / "summary.json").write_text('{"method": "sac"}')
    with pytest.raises(ValueError, match="init_std"):
        train_sac(SACConfig(run_dir=tmp_path, export_onnx=False, init_std=100.0))
    assert (tmp_path / "summary.json").exists()


def test_failed_rerun_leaves_no_stale_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rerun that crashes must not leave the previous run's results behind."""
    import myosuite_sac.train as sac_train
    from myosuite_training.training_state import RUN_OUTPUTS

    def _boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("env step failed")

    monkeypatch.setattr(sac_train.VecEnvAdapter, "step", _boom)
    (tmp_path / "summary.json").write_text('{"method": "sac"}')
    for name in RUN_OUTPUTS:
        (tmp_path / name).write_text("older run")
    with pytest.raises(RuntimeError, match="env step failed"):
        sac_train.train_sac(sac_train.SACConfig(run_dir=tmp_path, export_onnx=False))
    assert not (tmp_path / "summary.json").exists()
    assert not any((tmp_path / name).exists() for name in RUN_OUTPUTS)

    (tmp_path / "summary.json").write_text('{"method": "ppo"}')
    with pytest.raises(FileExistsError):
        sac_train.train_sac(sac_train.SACConfig(run_dir=tmp_path, export_onnx=False))
    assert (tmp_path / "summary.json").exists()


@pytest.mark.tier2
def test_overlap_is_the_default_on_cuda_only(tmp_path: Path) -> None:
    from myosuite_sac.train import SACConfig, use_overlap

    cfg = SACConfig(run_dir=tmp_path, export_onnx=False)
    assert cfg.overlap
    assert use_overlap(cfg, torch.device("cuda"))
    assert not use_overlap(cfg, torch.device("cpu"))
    assert not use_overlap(SACConfig(overlap=False), torch.device("cuda"))
    with pytest.raises(ValueError, match="learning_starts >= 1"):
        use_overlap(SACConfig(learning_starts=0), torch.device("cuda"))
    assert not use_overlap(SACConfig(learning_starts=0), torch.device("cpu"))


@pytest.mark.tier2
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_overlapped_updates_do_not_race_with_the_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Updates in a second thread and stream train to the weights they reach in the same order
    run one after the other in one thread and one stream."""
    from collections.abc import Callable
    from concurrent.futures import Future
    from contextlib import nullcontext

    import myosuite_training.overlap as overlap_mod
    from myosuite_sac.train import SACConfig, train_sac

    class _Inline:
        """Runs each submitted call at once, in the caller's thread."""

        def __init__(self, max_workers: int) -> None:
            del max_workers

        def submit(self, fn: Callable[[], None]) -> Future:
            done: Future = Future()
            done.set_result(fn())
            return done

        def shutdown(self) -> None:
            pass

    def weights(name: str) -> dict[str, torch.Tensor]:
        run_dir = tmp_path / name
        summary = train_sac(
            SACConfig(
                env_id="myoElbowPose1D6MRandom-v0",
                backend="cpu",
                device="cuda:0",
                run_dir=run_dir,
                seed=3,
                num_envs=2,
                max_global_steps=30,
                learning_starts=10,
                buffer_size=16,
                batch_size=32,
                num_updates=2,
                actor_hidden_dim=64,
                critic_hidden_dim=64,
                eval_episodes=0,
                log_every=0,
                export_onnx=False,
                overlap=True,
            )
        )
        assert summary["updates"] == 2 * 20
        ckpt = torch.load(run_dir / "model_final.pt", weights_only=False)
        return {**ckpt["actor"], **{f"q.{k}": v for k, v in ckpt["qnet"].items()}}

    overlapped = weights("overlapped")
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: nullcontext())
    monkeypatch.setattr(overlap_mod, "ThreadPoolExecutor", _Inline)
    one_stream = weights("one_stream")
    for name, value in one_stream.items():
        torch.testing.assert_close(overlapped[name], value, atol=1e-4, rtol=1e-4)


@pytest.mark.tier2
def test_resume_continues_the_run_and_the_wall_cap_stops_it(tmp_path: Path) -> None:
    from myosuite_sac.train import SACConfig, train_sac

    def config(steps: int, **kwargs: object) -> SACConfig:
        return SACConfig(
            run_dir=tmp_path,
            num_envs=2,
            max_global_steps=steps,
            batch_size=32,
            learning_starts=4,
            actor_hidden_dim=32,
            critic_hidden_dim=32,
            eval_episodes=0,
            export_onnx=False,
            max_grad_norm=5.0,
            **kwargs,
        )

    first = train_sac(config(20))
    weights = torch.load(tmp_path / "training_state.pt", weights_only=False)
    assert weights["counters"]["global_step"] == 20

    # Already past the budget: nothing is trained, the restored weights are unchanged.
    same = train_sac(config(20, resume=tmp_path))
    state = torch.load(tmp_path / "training_state.pt", weights_only=False)
    assert same["updates"] == first["updates"]
    for name, value in weights["components"]["actor"].items():
        torch.testing.assert_close(state["components"]["actor"][name], value)

    second = train_sac(config(30, resume=tmp_path))
    assert second["env_steps"] == 60
    # 10 more steps, the first 4 of which only refill the buffer.
    assert second["updates"] == first["updates"] + 6 * 2

    with pytest.raises(ValueError, match="gamma: None -> 0.5"):
        train_sac(config(40, resume=tmp_path, gamma=0.5))
    assert (tmp_path / "summary.json").is_file()

    capped = train_sac(
        dataclasses.replace(config(10_000, max_wall_minutes=1e-6), eval_episodes=1)
    )
    assert capped["stopped_by_wall"]
    assert capped["env_steps"] == 2
    curve = capped["learning_curve"]
    assert [p["global_step"] for p in curve] == [1]
    assert curve[0]["mean_return"] == capped["eval_return"]
    state = torch.load(tmp_path / "training_state.pt", weights_only=False)
    assert state["counters"]["learning_curve"] == curve

    # Nothing left to train, but more evaluation episodes: scored again, not reused.
    again = train_sac(dataclasses.replace(config(1, resume=tmp_path), eval_episodes=3))
    assert again["eval_episodes"] == 3
    assert [p["global_step"] for p in again["learning_curve"]] == [1]
    assert again["eval_return"] != capped["eval_return"]

    train_sac(config(5, lr_end_factor=0.1))
    with pytest.raises(ValueError, match="max_global_steps: 5 -> 10"):
        train_sac(config(10, resume=tmp_path, lr_end_factor=0.1))


@pytest.mark.tier2
def test_resume_writes_into_the_resumed_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import myosuite_sac.train as sac_train

    def config(**kwargs: object) -> sac_train.SACConfig:
        kwargs.setdefault("max_global_steps", 4)
        return sac_train.SACConfig(
            num_envs=2,
            batch_size=16,
            learning_starts=2,
            actor_hidden_dim=32,
            critic_hidden_dim=32,
            eval_episodes=0,
            export_onnx=False,
            **kwargs,
        )

    monkeypatch.chdir(tmp_path)
    first, other = tmp_path / "first", tmp_path / "other"
    sac_train.train_sac(config(run_dir=first))
    for resume in (first, first / "training_state.pt"):
        sac_train.train_sac(config(resume=resume))
    assert not (tmp_path / "logs").exists()

    # Another target folder: its old files go, but only once the state has loaded.
    other.mkdir()
    old = [other / "training_state.pt", other / "model_final.onnx"]
    for path in old:
        path.write_text("older run")
    with pytest.raises(ValueError, match="gamma"):
        sac_train.train_sac(config(run_dir=other, resume=first, gamma=0.5))
    assert all(path.read_text() == "older run" for path in old)

    def _boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("env step failed")

    monkeypatch.setattr(sac_train.VecEnvAdapter, "step", _boom)
    with pytest.raises(RuntimeError, match="env step failed"):
        sac_train.train_sac(config(run_dir=other, resume=first, max_global_steps=8))
    assert not any(path.exists() for path in old)
    assert (first / "training_state.pt").is_file()
    assert (first / "model_final.pt").is_file()
