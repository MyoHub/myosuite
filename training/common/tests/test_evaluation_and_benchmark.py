# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Evaluation, export and result-table contracts."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from myosuite_training.benchmark import (
    results_table,
    run_method_arm,
    run_ppo_baseline,
)
from myosuite_training.evaluation import evaluate_policy_cpu, has_cpu_registration

ELBOW = "myoElbowPose1D6MRandom-v0"


@pytest.mark.tier2
def test_evaluate_policy_cpu_is_seeded_and_reports_both_success_rates() -> None:
    assert has_cpu_registration(ELBOW)
    assert not has_cpu_registration("NotAnEnv-v0")
    zero = lambda obs: np.zeros(6, dtype=np.float32)  # noqa: E731
    first = evaluate_policy_cpu(ELBOW, zero, episodes=2, seed=5)
    again = evaluate_policy_cpu(ELBOW, zero, episodes=2, seed=5)
    assert first == again
    assert first["mean_episode_length"] == 100.0
    assert 0.0 <= first["final_solved_rate"] <= first["any_step_solved_rate"] <= 1.0


@pytest.mark.tier2
def test_deterministic_policy_onnx_bundle_matches_torch(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from myosuite_training.artifacts import DeterministicPolicy, export_onnx_bundle
    from myosuite_training.buffer import EmpiricalNormalization

    norm = EmpiricalNormalization(shape=3)
    norm.update(torch.randn(64, 3) * 2.0 + 1.0)
    actor = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.Tanh())
    policy = DeterministicPolicy(
        actor, norm, torch.tensor([0.0, -1.0]), torch.tensor([1.0, 1.0])
    )
    ckpt = tmp_path / "model.pt"
    torch.save({"actor": actor.state_dict()}, ckpt)
    out = export_onnx_bundle(
        policy=policy,
        obs_dim=3,
        act_dim=2,
        checkpoint_path=ckpt,
        output_path=tmp_path / "model.onnx",
        framework="test",
        task_id=ELBOW,
        global_step=1,
    )
    obs = np.random.default_rng(0).normal(size=(5, 3)).astype(np.float32)
    got = ort.InferenceSession(str(out)).run(None, {"obs": obs})[0]
    with torch.no_grad():
        want = policy(torch.from_numpy(obs)).numpy()
    np.testing.assert_allclose(got, want, atol=1e-5)
    assert not list(tmp_path.glob(".test-onnx-*"))  # staging removed


@pytest.mark.tier1
def test_results_table_aggregates_seeds(tmp_path: Path) -> None:
    runs = [("td3", 1, 10.0), ("td3", 2, 20.0), ("ppo", 1, 5.0), ("ppo", 2, 7.0)]
    for method, seed, ret in runs:
        run = tmp_path / "cpu" / ELBOW / f"{method}_s{seed}"
        run.mkdir(parents=True)
        (run / "summary.json").write_text(
            json.dumps(
                {
                    "env_steps": 1000,
                    "eval_return": ret,
                    "eval_solved_rate": 0.5,
                    "eval_any_step_solved_rate": 1.0,
                    "eval_episode_length": 10.0 * seed,
                    "train_wall_s": 2.0,
                    "steps_per_sec": 500.0,
                    "peak_rss_mb": 100.0,
                    "peak_torch_cuda_mb": 0.0,
                }
            )
        )
    table = results_table(tmp_path)
    assert f"| cpu | `{ELBOW}` | td3 | 2 | 1,000 | 15.00 ± 7.07 | 50.00 ± 0.00" in table
    assert f"| cpu | `{ELBOW}` | ppo | 2 | 1,000 | 6.00 ± 1.41 |" in table
    assert table.count("| 100.00 ± 0.00 | 15.00 ± 7.07 | n/a |") == 2  # episode steps
    (tmp_path / "cpu" / ELBOW / "ppo_s2" / "summary.json").unlink()
    with pytest.raises(ValueError, match="methods differ in seeds"):
        results_table(tmp_path)


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("field", "recorded"),
    [("method", "ppo"), ("env_id", "otherEnv-v0"), ("backend", "mjlab"), ("seed", 7)],
)
def test_results_table_refuses_mislabeled_run(
    tmp_path: Path, field: str, recorded: object
) -> None:
    """A summary recorded for another run must not be reported under its folder."""
    run = tmp_path / "cpu" / ELBOW / "sac_s1"
    run.mkdir(parents=True)
    summary = {
        "method": "sac",
        "backend": "cpu",
        "env_id": ELBOW,
        "seed": 1,
        "env_steps": 1000,
        field: recorded,
    }
    (run / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match=rf"sac_s1.summary\.json.*{field}"):
        results_table(tmp_path)


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("other", "field"),
    [("td3_s2", "env_steps"), ("ppo_s1", "env_steps")],
)
def test_results_table_refuses_mismatched_budgets(
    tmp_path: Path, other: str, field: str
) -> None:
    """A smoke run left in the output folder must not be averaged into a row."""
    for name, steps in [("td3_s1", 196_608), (other, 1_000)]:
        run = tmp_path / "cpu" / ELBOW / name
        run.mkdir(parents=True)
        (run / "summary.json").write_text(
            json.dumps({"env_steps": steps, "num_envs": 4, "eval_return": 1.0})
        )
    with pytest.raises(ValueError, match=field):
        results_table(tmp_path)


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("changed", "match"),
    [
        ({"eval_episodes": 5}, "eval_episodes"),
        ({"mimic_eval": {"n_clips": 2, "mpjpe_mm": 20.0}}, "Mimic clips"),
    ],
)
def test_results_table_refuses_methods_scored_differently(
    tmp_path: Path, changed: dict, match: str
) -> None:
    summary = {
        "env_steps": 1000,
        "eval_episodes": 20,
        "mimic_eval": {"n_clips": 10, "mpjpe_mm": 20.0},
    }
    for name, extra in [("ppo_s1", {}), ("td3_s1", changed)]:
        run = tmp_path / "cpu" / "myoMimic-v0" / name
        run.mkdir(parents=True)
        (run / "summary.json").write_text(json.dumps({**summary, **extra}))
    with pytest.raises(ValueError, match=f"methods differ in {match}"):
        results_table(tmp_path)


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("second", "match"),
    [
        ({"seed": 1, "eval_return": 2.0}, "repeated seeds"),
        ({"seed": 2, "eval_return": None}, "only 1 of 2 seeds"),
    ],
)
def test_results_table_refuses_duplicate_seeds_and_partial_metrics(
    tmp_path: Path, second: dict, match: str
) -> None:
    for name, extra in [
        ("ppo_s1", {"seed": 1, "eval_return": 1.0}),
        ("ppo_s1_old", second),
    ]:
        run = tmp_path / "cpu" / ELBOW / name
        run.mkdir(parents=True)
        (run / "summary.json").write_text(json.dumps({"env_steps": 1000, **extra}))
    with pytest.raises(ValueError, match=match):
        results_table(tmp_path)


@pytest.mark.tier1
def test_results_table_refuses_partial_mimic_metrics(tmp_path: Path) -> None:
    mimic = {"n_clips": 10, "mpjpe_mm": 20.0}
    for seed, ev in [(1, mimic), (2, None)]:
        run = tmp_path / "cpu" / "myoMimic-v0" / f"ppo_s{seed}"
        run.mkdir(parents=True)
        (run / "summary.json").write_text(
            json.dumps({"seed": seed, "env_steps": 1000, "mimic_eval": ev})
        )
    with pytest.raises(ValueError, match="Mimic clip evaluation"):
        results_table(tmp_path)


@pytest.mark.tier1
def test_results_table_refuses_a_run_without_a_seed(tmp_path: Path) -> None:
    for name, summary in (("ppo_s1", {"seed": 1}), ("ppo_s1_copy", {})):
        run = tmp_path / "cpu" / ELBOW / name
        run.mkdir(parents=True)
        (run / "summary.json").write_text(json.dumps({**summary, "env_steps": 1000}))
    with pytest.raises(ValueError, match="names a seed"):
        results_table(tmp_path)


@pytest.mark.tier2
@pytest.mark.parametrize("backend", ["cpu", "mjlab"])
def test_ppo_arm_never_deletes_another_method_s_summary(
    tmp_path: Path, backend: str
) -> None:
    pytest.importorskip("stable_baselines3" if backend == "cpu" else "mjlab")
    from myosuite_training.benchmark import run_ppo_baseline

    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"method": "td3", "env_steps": 2048}))
    with pytest.raises(FileExistsError):
        run_ppo_baseline(ELBOW, backend, seed=1, env_steps=2048, run_dir=tmp_path)
    assert summary.is_file()
    with pytest.raises(ValueError, match="backend"):
        run_ppo_baseline(ELBOW, "gpu", seed=1, env_steps=2048, run_dir=tmp_path)
    assert summary.is_file()


@pytest.mark.tier1
def test_gpu_ppo_arm_exposes_a_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """``run_train`` falls back to the CPU without ``CUDA_VISIBLE_DEVICES``."""
    import os

    from myosuite_training.benchmark import _ensure_cuda_visible

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    _ensure_cuda_visible()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    _ensure_cuda_visible()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"


@pytest.mark.tier2
def test_ppo_cpu_rejects_budgets_sb3_would_round(tmp_path: Path) -> None:
    pytest.importorskip("stable_baselines3")
    from myosuite_training.benchmark import run_ppo_baseline

    earlier = tmp_path / "summary.json"
    earlier.write_text(json.dumps({"method": "ppo"}))
    with pytest.raises(ValueError, match="multiple of PPO's rollout"):
        run_ppo_baseline(ELBOW, "cpu", seed=1, env_steps=3000, run_dir=tmp_path)
    assert earlier.is_file()  # a rejected request keeps the earlier result


@pytest.mark.tier1
def test_cpu_ppo_arm_rejects_more_than_one_env(tmp_path: Path) -> None:
    from myosuite_training.benchmark import run_ppo_baseline

    with pytest.raises(ValueError, match="num_envs=4"):
        run_ppo_baseline(
            ELBOW, "cpu", seed=1, env_steps=2048, run_dir=tmp_path / "run", num_envs=4
        )
    assert not (tmp_path / "run").exists()


@pytest.mark.tier1
def test_installed_myosuite_has_the_required_apis() -> None:
    pytest.importorskip("torch")
    from myosuite_training.artifacts import require_myosuite_apis

    require_myosuite_apis()


@pytest.mark.tier1
def test_api_check_without_rsl_rl() -> None:
    """CPU installs have no rsl-rl-lib; only the GPU PPO arm needs it."""
    pytest.importorskip("torch")
    code = """
import sys
sys.modules["rsl_rl"] = None
from myosuite_training.artifacts import require_myosuite_apis
require_myosuite_apis()
try:
    require_myosuite_apis(rsl_rl=True)
except ModuleNotFoundError as e:
    assert e.name.startswith("rsl_rl"), e
else:
    raise AssertionError("rsl_rl was not checked")
"""
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.tier2
def test_clip_evaluation_has_no_time_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Episodes keep the registered time limit; the clip metrics run without one."""
    from myosuite.envs.myo.tasks.mimic.tracking import metrics

    _use_synthetic_clip(tmp_path, monkeypatch)
    seen = []

    def _record(_policy: object, env: object, clips: range) -> dict[str, float]:
        seen.append(env.unwrapped.task)
        return {"norm_return": 0.0, "tracked_to_end": 0.0, "mpjpe_mm": 0.0}

    monkeypatch.setattr(metrics, "evaluate", _record)
    out = evaluate_policy_cpu(
        "myoMimic-v0",
        lambda _obs: np.zeros(1, dtype=np.float32),
        episodes=0,
        seed=1,
        mimic_clips=-1,
        task_kwargs={"overrides": {"reset.gamma": 0.5}},
    )
    assert out["mimic_eval"]["n_clips"] == 1
    assert seen[0].episode_length_s is None
    assert seen[0].reset.gamma == 0.5


def _use_synthetic_clip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from myosuite.envs.myo.tasks.mimic.tracking.models import compiled_body
    from myosuite.envs.myo.tasks.mimic.tracking.motion import write_synthetic_clip

    root = tmp_path / "kit"
    root.mkdir()
    write_synthetic_clip(
        root / "walk.npz", compiled_body("myofullbody"), 6.0, 1.0, 0.3, 0
    )
    (root / "kit_train.txt").write_text("walk.npz\n", encoding="utf-8")
    monkeypatch.setenv("MYOSUITE_KIT_ROOT", str(root))
    monkeypatch.setattr(
        "myosuite.envs.myo.tasks.mimic.tracking.kit_split",
        lambda _split: root / "kit_train.txt",
    )


@pytest.mark.tier2
def test_mimic_task_has_no_success_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``myoMimic-v0`` has no success criterion for a step, so 0 % would be wrong."""
    _use_synthetic_clip(tmp_path, monkeypatch)
    out = evaluate_policy_cpu(
        "myoMimic-v0", lambda _obs: np.zeros(354, np.float32), episodes=1, seed=1
    )
    assert out["final_solved_rate"] is out["any_step_solved_rate"] is None
    assert out["mean_episode_length"] > 0


@pytest.mark.tier2
def test_mimic_eval_starts_do_not_depend_on_the_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A seeded reset of a used env starts like a fresh one, despite adaptive starts."""
    from myosuite_training.evaluation import make_eval_env

    _use_synthetic_clip(tmp_path, monkeypatch)
    seeds = range(10_001, 10_013)
    fresh = []
    for seed in seeds:
        env = make_eval_env("myoMimic-v0")
        fresh.append(env.reset(seed=seed)[0])
        env.close()

    used = make_eval_env("myoMimic-v0")
    try:
        for _ in range(4):  # unseeded episodes adapt the start distribution
            used.reset()
            done = False
            while not done:
                _, _, term, trunc, _ = used.step(np.ones(used.action_space.shape))
                done = term or trunc
        used.reset()
        for seed, obs in zip(seeds, fresh, strict=True):
            np.testing.assert_array_equal(used.reset(seed=seed)[0], obs)
    finally:
        used.close()


@pytest.mark.tier1
def test_ppo_eval_iterations_are_the_evaluated_checkpoints() -> None:
    from myosuite_training.benchmark import _ppo_eval_iterations

    # 2M-step myoMimic-v0 arm: 256 envs x 24 steps, evaluated every 491,520 steps.
    assert _ppo_eval_iterations(320, 80) == [79, 159, 239, 319]
    # The last iteration is evaluated even off the interval.
    assert _ppo_eval_iterations(10, 4) == [3, 7, 9]


@pytest.mark.tier1
def test_save_only_writes_the_named_checkpoints(tmp_path: Path) -> None:
    from myosuite_training.benchmark import _save_only

    class Base:
        def save(self, path: str, infos: dict | None = None) -> None:
            Path(path).write_text("ckpt")

    class Runner(Base):
        pass

    class OwnSave(Base):
        def save(self, path: str, infos: dict | None = None) -> None:
            Path(path).write_text("own")

    with _save_only(Runner, {"model_3.pt", "model_9.pt"}):
        for it in range(10):
            Runner().save(str(tmp_path / f"model_{it}.pt"))
    assert sorted(p.name for p in tmp_path.glob("model_*.pt")) == [
        "model_3.pt",
        "model_9.pt",
    ]
    # The class is restored: no own save left on the subclass, the base saves again.
    assert "save" not in Runner.__dict__
    Runner().save(str(tmp_path / "model_0.pt"))
    assert (tmp_path / "model_0.pt").read_text() == "ckpt"

    own = OwnSave.__dict__["save"]
    with _save_only(OwnSave, {"model_1.pt"}):
        OwnSave().save(str(tmp_path / "model_1.pt"))
        OwnSave().save(str(tmp_path / "model_2.pt"))
    assert (tmp_path / "model_1.pt").read_text() == "own"
    assert not (tmp_path / "model_2.pt").exists()
    assert OwnSave.__dict__["save"] is own


@dataclass
class _ArmConfig:
    env_id: str = ""
    backend: str = "cpu"
    run_dir: Path | None = None
    seed: int = 1
    num_envs: int = 1
    max_global_steps: int = 1
    eval_episodes: int = 1
    eval_every: int = 0
    eval_mimic_clips: int = 1
    batch_size: int | None = None
    log_every: int = 100


@pytest.mark.tier1
def test_method_arm_sets_the_protocol_and_passes_other_flags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("tyro")
    seen: list[_ArmConfig] = []

    def train(cfg: _ArmConfig) -> dict[str, Any]:
        seen.append(cfg)
        return {"eval_return": 1.0}

    def run(*extra: str) -> int:
        base = ["--backend", "cpu", "--env-id", ELBOW, "--env-steps", "400"]
        return run_method_arm(
            "sac",
            _ArmConfig,
            train,
            [*base, "--out-dir", str(tmp_path), *extra],
            defaults=lambda backend, steps: {"log_every": steps // 50},
        )

    assert run("--eval-every-steps", "40", "--batch-size", "8") == 0
    assert seen == [
        _ArmConfig(
            env_id=ELBOW,
            run_dir=tmp_path / "cpu" / ELBOW / "sac_s1",
            num_envs=4,
            max_global_steps=100,
            eval_episodes=20,
            eval_every=10,
            eval_mimic_clips=10,
            batch_size=8,
            log_every=2,
        )
    ]
    assert run("--log-every", "7") == 0
    assert (seen[1].log_every, seen[1].eval_every) == (7, 0)

    capsys.readouterr()
    # Harness-owned fields are refused in both spellings tyro accepts, like uneven budgets.
    for extra, message in (
        (["--max-global-steps", "10"], "is set by the harness"),
        (["--max_global_steps", "10"], "is set by the harness"),
        (["--run-dir=x"], "is set by the harness"),
        (["--num-envs", "3"], "must be a positive multiple"),
        (["--env-steps", "0"], "must be a positive multiple"),
    ):
        with pytest.raises(SystemExit):
            run(*extra)
        assert message in capsys.readouterr().err
    assert len(seen) == 2


@pytest.mark.tier1
@pytest.mark.parametrize("backend", ["cpu", "mjlab"])
def test_ppo_arm_refuses_an_empty_budget(tmp_path: Path, backend: str) -> None:
    """Before anything of an earlier run is replaced."""
    (tmp_path / "summary.json").write_text('{"method": "ppo"}')
    with pytest.raises(ValueError, match="must be positive"):
        run_ppo_baseline(ELBOW, backend, seed=1, env_steps=0, run_dir=tmp_path)
    assert (tmp_path / "summary.json").read_text() == '{"method": "ppo"}'
