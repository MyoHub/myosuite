# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Network, CPU smoke, ONNX and CLI tests for ``myosuite_td3``."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch

from myosuite_td3.networks import Actor, Critic
from myosuite_td3.reward import RewardNormalizer
from myosuite_td3.train import (
    TD3Config,
    cli,
    critic_target,
    train_td3,
    use_cuda_graph,
)
from myosuite_training.buffer import bootstrap_discount

ELBOW = "myoElbowPose1D6MRandom-v0"


@pytest.mark.tier1
def test_actor_bounds_and_per_env_noise_redraw() -> None:
    torch.manual_seed(0)
    actor = Actor(n_obs=5, n_act=3, num_envs=4, hidden_dim=32, std_min=0.1, std_max=0.3)
    obs = torch.randn(4, 5)
    assert actor(obs).shape == (4, 3)
    scales = actor.noise_scales.clone()
    assert bool(((scales >= 0.1) & (scales <= 0.3)).all())
    act = actor.explore(obs, dones=torch.tensor([1, 0, 0, 0]))
    assert bool((act.abs() <= 1.0).all())
    assert torch.equal(actor.noise_scales[1:], scales[1:])  # only env 0 redraws


@pytest.mark.tier1
def test_projection_is_a_distribution_and_shifts_by_reward() -> None:
    torch.manual_seed(0)
    critic = Critic(
        n_obs=4, n_act=2, num_atoms=11, v_min=-5.0, v_max=5.0, hidden_dim=32
    )
    obs, act = torch.randn(3, 4), torch.rand(3, 2) * 2 - 1
    rewards = torch.tensor([1.0, -2.0, 100.0])
    q1, q2 = critic.projection(
        obs, act, rewards, bootstrap=torch.zeros(3), discount=torch.ones(3)
    )
    for proj in (q1, q2):
        torch.testing.assert_close(proj.sum(dim=1), torch.ones(3))
        # No bootstrap: all mass at the (clamped) reward.
        torch.testing.assert_close(
            critic.get_value(proj), torch.tensor([1.0, -2.0, 5.0])
        )
    # With bootstrap the expected value is r + discount * E[Z].
    q1b, _ = critic.projection(
        obs,
        act,
        torch.zeros(3),
        bootstrap=torch.ones(3),
        discount=torch.full((3,), 0.5),
    )
    expected = 0.5 * critic.get_value(torch.softmax(critic.qnet1(obs, act), dim=1))
    torch.testing.assert_close(critic.get_value(q1b), expected, atol=1e-5, rtol=1e-5)


@pytest.mark.tier1
def test_reward_normalizer_bounds_scaled_returns() -> None:
    norm = RewardNormalizer(num_envs=2, gamma=0.9, g_max=10.0)
    for _ in range(200):
        norm.update_stats(torch.tensor([-50.0, -30.0]), torch.zeros(2))
    # |G| <= 500, so scaled returns stay within g_max = 10.
    scaled_return = norm(torch.tensor(-50.0)) / (1.0 - 0.9)
    assert abs(float(scaled_return)) <= 10.0 + 1e-4


@pytest.mark.tier1
def test_config_validation() -> None:
    with pytest.raises(ValueError, match="v_min < 0 < v_max"):
        train_td3(TD3Config(v_min=1.0, export_onnx=False))
    with pytest.raises(ValueError, match="policy_frequency"):
        train_td3(TD3Config(policy_frequency=0, export_onnx=False))


@pytest.mark.tier1
def test_overlap_is_the_default_on_cuda_only() -> None:
    from myosuite_td3.train import use_overlap

    assert TD3Config().overlap
    assert use_overlap(TD3Config(), torch.device("cuda"))
    assert not use_overlap(TD3Config(), torch.device("cpu"))
    assert not use_overlap(TD3Config(overlap=False), torch.device("cuda"))
    with pytest.raises(ValueError, match="learning_starts >= 1"):
        use_overlap(TD3Config(learning_starts=0), torch.device("cuda"))
    assert not use_overlap(TD3Config(learning_starts=0), torch.device("cpu"))


@pytest.mark.tier2
def test_cpu_smoke_writes_artifacts_and_onnx(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    run_dir = tmp_path / "run"
    summary = train_td3(
        TD3Config(
            env_id=ELBOW,
            run_dir=run_dir,
            num_envs=2,
            max_global_steps=60,
            learning_starts=10,
            batch_size=32,
            buffer_size=64,
            eval_episodes=1,
            eval_every=30,
            log_every=0,
        )
    )
    assert summary["env_steps"] == 120
    assert summary["updates"] == 2 * 50
    assert [p["env_steps"] for p in summary["learning_curve"]] == [60, 120]
    assert summary["eval_return"] is not None
    for name in ("model_final.pt", "model_final.onnx", "summary.json", "manifest.json"):
        assert (run_dir / name).is_file(), name
    assert json.loads((run_dir / "summary.json").read_text())["method"] == "td3"

    ckpt = torch.load(run_dir / "model_final.pt", weights_only=False)
    actor = Actor(
        n_obs=ckpt["obs_dim"], n_act=ckpt["act_dim"], num_envs=2, hidden_dim=256
    )
    actor.load_state_dict(ckpt["actor"])
    assert ckpt["reward_normalizer"] is not None

    obs = np.random.default_rng(0).normal(size=(4, ckpt["obs_dim"])).astype(np.float32)
    onnx_act = ort.InferenceSession(str(run_dir / "model_final.onnx")).run(
        None, {"obs": obs}
    )[0]
    assert onnx_act.shape == (4, 6)
    assert bool((np.abs(onnx_act) <= 1.0 + 1e-6).all())


@pytest.mark.tier2
def test_compiled_losses_train_like_eager(tmp_path: Path) -> None:
    def weights(compile_losses: bool) -> dict[str, torch.Tensor]:
        run_dir = tmp_path / str(compile_losses)
        summary = train_td3(
            TD3Config(
                env_id=ELBOW,
                device="cpu",
                run_dir=run_dir,
                num_envs=2,
                max_global_steps=16,
                learning_starts=10,
                batch_size=32,
                buffer_size=64,
                eval_episodes=0,
                export_onnx=False,
                log_every=0,
                compile=compile_losses,
            )
        )
        assert summary["updates"] > 0
        ckpt = torch.load(run_dir / "model_final.pt", weights_only=False)
        return {**ckpt["actor"], **{f"q.{k}": v for k, v in ckpt["qnet"].items()}}

    eager, compiled = weights(False), weights(True)
    assert eager.keys() == compiled.keys()
    for name, value in eager.items():
        torch.testing.assert_close(compiled[name], value, atol=1e-4, rtol=1e-4)


@pytest.mark.tier2
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("max_grad_norm", [0.0, 5.0])
def test_cuda_graph_updates_train_like_eager(
    tmp_path: Path, max_grad_norm: float
) -> None:
    def weights(graph: bool) -> dict[str, torch.Tensor]:
        run_dir = tmp_path / str(graph)
        summary = train_td3(
            TD3Config(
                env_id=ELBOW,
                device="cuda:0",
                run_dir=run_dir,
                num_envs=2,
                max_global_steps=40,
                learning_starts=10,
                batch_size=32,
                buffer_size=64,
                eval_episodes=0,
                export_onnx=False,
                log_every=0,
                overlap=False,
                cuda_graph=graph,
                max_grad_norm=max_grad_norm,
            )
        )
        assert summary["updates"] == 2 * 30
        ckpt = torch.load(run_dir / "model_final.pt", weights_only=False)
        return {**ckpt["actor"], **{f"q.{k}": v for k, v in ckpt["qnet"].items()}}

    eager, graphed = weights(False), weights(True)
    for name, value in eager.items():
        torch.testing.assert_close(
            graphed[name].cpu(), value.cpu(), atol=2e-3, rtol=2e-3
        )


@pytest.mark.tier1
def test_cuda_graph_needs_cuda_and_no_compile() -> None:
    with pytest.raises(ValueError, match="needs a CUDA device"):
        use_cuda_graph(TD3Config(cuda_graph=True), torch.device("cpu"))
    with pytest.raises(ValueError, match="--compile"):
        use_cuda_graph(TD3Config(cuda_graph=True, compile=True), torch.device("cuda:0"))
    assert not use_cuda_graph(TD3Config(), torch.device("cpu"))


@pytest.mark.tier2
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_overlapped_updates_do_not_race_with_the_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Updates in a second thread and stream train to the weights they reach in the same order
    run one after the other in one thread and one stream."""
    from concurrent.futures import Future
    from contextlib import nullcontext

    import myosuite_training.overlap as overlap_mod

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
        summary = train_td3(
            TD3Config(
                env_id=ELBOW,
                device="cuda:0",
                run_dir=run_dir,
                num_envs=2,
                max_global_steps=30,
                learning_starts=10,
                batch_size=32,
                buffer_size=16,
                eval_episodes=0,
                export_onnx=False,
                log_every=0,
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
def test_cli_and_benchmark_harness(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        cli(
            [
                "--run-dir",
                str(tmp_path / "cli"),
                "--max-global-steps",
                "20",
                "--learning-starts",
                "5",
                "--eval-episodes",
                "0",
                "--no-export-onnx",
                "--log-every",
                "0",
            ]
        )
        == 0
    )
    assert (tmp_path / "cli" / "summary.json").is_file()
    assert not (tmp_path / "cli" / "model_final.onnx").exists()

    import importlib.util

    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_ppo.py"
    spec = importlib.util.spec_from_file_location("td3_benchmark_ppo", script)
    assert spec is not None and spec.loader is not None
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    out = tmp_path / "bench"
    bench.main(
        [
            "--backend", "cpu", "--env-id", ELBOW,
            "--num-envs", "2", "--env-steps", "40", "--eval-episodes", "1",
            "--out-dir", str(out), "--learning-starts", "5", "--no-export-onnx",
        ]
    )  # fmt: skip
    summary = json.loads((out / "cpu" / ELBOW / "td3_s1" / "summary.json").read_text())
    assert summary["env_steps"] == 40
    assert summary["eval_return"] is not None
    # Harness-owned TD3 flags are refused in both spellings tyro accepts.
    for extra in (
        ["--max-global-steps", "10"],
        ["--max_global_steps", "10"],
        ["--num_envs=8"],
    ):
        with pytest.raises(SystemExit):
            bench.main(
                [
                    "--backend", "cpu", "--env-id", ELBOW,
                    "--env-steps", "40", "--out-dir", str(out), *extra,
                ]
            )  # fmt: skip
        assert "is set by the harness" in capsys.readouterr().err


@pytest.mark.tier1
def test_projection_keeps_mass_at_the_support_edges() -> None:
    """Targets at or beyond ``v_min``/``v_max`` stay on the last atoms without losing mass."""
    critic = Critic(
        n_obs=2, n_act=1, num_atoms=101, v_min=-10.0, v_max=10.0, hidden_dim=16
    )
    obs, act = torch.zeros(2, 2), torch.zeros(2, 1)
    q1, _ = critic.projection(
        obs, act, torch.tensor([10.0, -1e6]), torch.zeros(2), torch.ones(2)
    )
    torch.testing.assert_close(q1.sum(dim=1), torch.ones(2))
    torch.testing.assert_close(critic.get_value(q1), torch.tensor([10.0, -10.0]))


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("done", "timeout", "n_steps", "expected"),
    [
        (1, 0, 3, 1.0),  # terminal: the reward alone
        (1, 1, 3, 1.0 + 0.5**3 * 2.0),  # time-out: bootstraps
        (0, 0, 2, 1.0 + 0.5**2 * 2.0),  # window shortened to 2 steps
    ],
)
def test_critic_target(done: int, timeout: int, n_steps: int, expected: float) -> None:
    """Next values of 2 and 4: the target takes the smaller critic."""
    critic = Critic(
        n_obs=2, n_act=1, num_atoms=101, v_min=-10.0, v_max=10.0, hidden_dim=16
    )
    with torch.no_grad():
        for net, value in ((critic.qnet1, 4.0), (critic.qnet2, 2.0)):
            net.net[-1].weight.zero_()
            net.net[-1].bias.fill_(-100.0)
            net.net[-1].bias[int(round((value + 10.0) / 0.2))] = 100.0
    batch = {
        "dones": torch.tensor([done]),
        "truncations": torch.tensor([timeout]),
        "effective_n_steps": torch.tensor([float(n_steps)]),
    }
    target = critic_target(
        critic,
        torch.zeros(1, 2),
        torch.zeros(1, 1),
        torch.tensor([1.0]),
        *bootstrap_discount(batch, 0.5),
    )
    torch.testing.assert_close(target.sum(dim=1), torch.ones(1))
    torch.testing.assert_close(critic.get_value(target), torch.tensor([expected]))


def test_rejected_request_keeps_the_previous_summary(tmp_path: Path) -> None:
    """A request refused before training must not remove an earlier result."""
    from myosuite_td3.mirror import MirrorMap
    from myosuite_td3.train import TD3Config, train_td3

    MirrorMap(np.arange(2), np.ones(2), np.arange(1)).save(tmp_path / "map.npz")
    (tmp_path / "summary.json").write_text('{"method": "td3"}')
    with pytest.raises(ValueError, match="mirror_map is for 2 observations"):
        train_td3(
            TD3Config(
                run_dir=tmp_path, export_onnx=False, mirror_map=tmp_path / "map.npz"
            )
        )
    assert (tmp_path / "summary.json").exists()


def test_failed_rerun_leaves_no_stale_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rerun that crashes must not leave the previous run's results behind."""
    import myosuite_td3.train as td3_train
    from myosuite_training.training_state import RUN_OUTPUTS

    def _boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("env step failed")

    monkeypatch.setattr(td3_train.VecEnvAdapter, "step", _boom)
    (tmp_path / "summary.json").write_text('{"method": "td3"}')
    for name in RUN_OUTPUTS:
        (tmp_path / name).write_text("older run")
    with pytest.raises(RuntimeError, match="env step failed"):
        td3_train.train_td3(td3_train.TD3Config(run_dir=tmp_path, export_onnx=False))
    assert not (tmp_path / "summary.json").exists()
    assert not any((tmp_path / name).exists() for name in RUN_OUTPUTS)

    (tmp_path / "summary.json").write_text('{"method": "ppo"}')
    with pytest.raises(FileExistsError):
        td3_train.train_td3(td3_train.TD3Config(run_dir=tmp_path, export_onnx=False))
    assert (tmp_path / "summary.json").exists()


@pytest.mark.tier2
def test_zero_eval_episodes_still_scores_mimic_clips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from myosuite.envs.myo.tasks.mimic.tracking.models import compiled_body
    from myosuite.envs.myo.tasks.mimic.tracking.motion import write_synthetic_clip

    write_synthetic_clip(
        tmp_path / "walk.npz", compiled_body("myofullbody"), 1.5, 1.0, 0.3, 0
    )
    (tmp_path / "kit_train.txt").write_text("walk.npz\n", encoding="utf-8")
    monkeypatch.setenv("MYOSUITE_KIT_ROOT", str(tmp_path))
    monkeypatch.setattr(
        "myosuite.envs.myo.tasks.mimic.tracking.kit_split",
        lambda _split: tmp_path / "kit_train.txt",
    )
    summary = train_td3(
        TD3Config(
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
def test_resume_continues_the_run_and_the_wall_cap_stops_it(tmp_path: Path) -> None:
    from myosuite_td3.train import TD3Config, train_td3

    def config(steps: int, **kwargs: object) -> TD3Config:
        return TD3Config(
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

    first = train_td3(config(20))
    weights = torch.load(tmp_path / "training_state.pt", weights_only=False)
    assert weights["counters"]["global_step"] == 20

    # Already past the budget: nothing is trained, the restored weights are unchanged.
    same = train_td3(config(20, resume=tmp_path))
    state = torch.load(tmp_path / "training_state.pt", weights_only=False)
    assert same["updates"] == first["updates"]
    for name, value in weights["components"]["actor"].items():
        torch.testing.assert_close(state["components"]["actor"][name], value)

    second = train_td3(config(30, resume=tmp_path))
    assert second["env_steps"] == 60
    # 10 more steps, the first 4 of which only refill the buffer.
    assert second["updates"] == first["updates"] + 6 * 2

    with pytest.raises(ValueError, match="gamma: None -> 0.5"):
        train_td3(config(40, resume=tmp_path, gamma=0.5))
    assert (tmp_path / "summary.json").is_file()

    capped = train_td3(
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
    again = train_td3(dataclasses.replace(config(1, resume=tmp_path), eval_episodes=3))
    assert again["eval_episodes"] == 3
    assert [p["global_step"] for p in again["learning_curve"]] == [1]
    assert again["eval_return"] != capped["eval_return"]


@pytest.mark.mjlab
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("cuda_graph", [False, True])
def test_mjlab_run_with_overlapped_updates(tmp_path: Path, cuda_graph: bool) -> None:
    """The default GPU setup: Warp physics step while the updates run."""
    pytest.importorskip("mjlab")
    summary = train_td3(
        TD3Config(
            env_id=ELBOW,
            backend="mjlab",
            run_dir=tmp_path,
            num_envs=16,
            max_global_steps=60,
            learning_starts=10,
            batch_size=64,
            buffer_size=64,
            eval_episodes=1,
            log_every=0,
            cuda_graph=cuda_graph,
        )
    )
    assert summary["overlap"]
    assert summary["updates"] == 2 * 50
    assert np.isfinite(summary["last_qf_loss"])


@pytest.mark.tier2
def test_resume_writes_into_the_resumed_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import myosuite_td3.train as td3_train

    def config(**kwargs: object) -> td3_train.TD3Config:
        kwargs.setdefault("max_global_steps", 4)
        return td3_train.TD3Config(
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
    td3_train.train_td3(config(run_dir=first))
    for resume in (first, first / "training_state.pt"):
        td3_train.train_td3(config(resume=resume))
    assert not (tmp_path / "logs").exists()

    # Another target folder: its old files go, but only once the state has loaded.
    other.mkdir()
    old = [other / "training_state.pt", other / "model_final.onnx"]
    for path in old:
        path.write_text("older run")
    with pytest.raises(ValueError, match="gamma"):
        td3_train.train_td3(config(run_dir=other, resume=first, gamma=0.5))
    assert all(path.read_text() == "older run" for path in old)

    def _boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("env step failed")

    monkeypatch.setattr(td3_train.VecEnvAdapter, "step", _boom)
    with pytest.raises(RuntimeError, match="env step failed"):
        td3_train.train_td3(config(run_dir=other, resume=first, max_global_steps=8))
    assert not any(path.exists() for path in old)
    assert (first / "training_state.pt").is_file()
    assert (first / "model_final.pt").is_file()
