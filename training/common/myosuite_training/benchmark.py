# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""PPO reference runs, the command line of a method's runs and result tables for the four-task benchmark.

The PPO runner builds the same PPO as ``scripts/train_sb3.py --algo ppo`` (CPU) and ``scripts/train_mjlab.py``
with the registered runner (GPU) by loading those scripts from a MyoSuite checkout,
and scores every checkpoint with :func:`evaluate_policy_cpu`.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import ModuleType
from collections.abc import Callable, Iterator
from typing import Any

from myosuite_training.evaluation import evaluate_policy_cpu

try:
    import resource
except ImportError:  # pragma: no cover - unavailable on Windows
    resource = None  # type: ignore[assignment]

#: The required benchmark tasks of ``docs/source/developer/training-guidelines.md``.
FOUR_BENCHMARK_TASKS: tuple[str, ...] = (
    "myoElbowPose1D6MRandom-v0",
    "myoChallengeRelocateP1-v0",
    "myoFullBodyDirectional-v0",
    "myoMimic-v0",
)

#: Config fields :func:`run_method_arm` sets from its own flags, so the protocol stays equal.
HARNESS_FIELDS = (
    "env-id",
    "backend",
    "run-dir",
    "seed",
    "num-envs",
    "max-global-steps",
    "eval-episodes",
    "eval-every",
    "eval-mimic-clips",
)


def peak_rss_mb() -> float | None:
    """Return this process's peak resident memory in MB (``None`` on Windows)."""
    if resource is None:
        return None
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return round(rss / divisor, 2)


def load_repo_script(name: str, myosuite_root: Path | None = None) -> ModuleType:
    """Import ``scripts/<name>.py`` of a MyoSuite checkout without changing ``sys.path``.

    Args:
        name: Script module name, e.g. ``"train_sb3"``.
        myosuite_root: Checkout root. Defaults to ``$MYOSUITE_ROOT``, then to the parent
            of the imported ``myosuite`` package (an editable install).

    Returns:
        The imported script module.

    Raises:
        FileNotFoundError: If the script is not found.
    """
    if myosuite_root is None:
        env_root = os.environ.get("MYOSUITE_ROOT")
        if env_root:
            myosuite_root = Path(env_root)
        else:
            import myosuite

            myosuite_root = Path(myosuite.__file__).resolve().parents[1]
    path = Path(myosuite_root) / "scripts" / f"{name}.py"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found: pass --myosuite-root or set MYOSUITE_ROOT to a MyoSuite checkout."
        )
    module_name = f"_myosuite_scripts_{name}"
    cached = sys.modules.get(module_name)
    if cached is not None and Path(cached.__file__ or "") == path:
        return cached
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module


def _ensure_cuda_visible() -> None:
    """Expose GPU 0 unless a GPU is already selected.

    ``scripts/train_mjlab.py::run_train`` trains on the CPU when ``CUDA_VISIBLE_DEVICES``
    is unset or empty; only its ``launch_training`` sets it.
    """
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"


def claim_summary(run_dir: Path, method: str, remove: bool = True) -> None:
    """Remove the ``summary.json`` of an earlier run, so a crashed rerun leaves no stale result.

    Args:
        run_dir: Run folder.
        method: Method about to write there.
        remove: ``False`` only checks the method.

    Raises:
        FileExistsError: If ``run_dir`` holds another method's summary.
    """
    path = run_dir / "summary.json"
    if path.is_file():
        recorded = json.loads(path.read_text(encoding="utf-8")).get("method")
        if recorded != method:
            raise FileExistsError(
                f"{path} belongs to method {recorded!r}; use a separate folder."
            )
        if remove:
            path.unlink()


def _write_summary(run_dir: Path, out: dict[str, Any]) -> dict[str, Any]:
    (run_dir / "summary.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8"
    )
    return out


def _final_metrics(ev: dict[str, Any], episodes: int) -> dict[str, Any]:
    if episodes <= 0:  # nothing was measured; report n/a, not zeros
        return {
            "eval_return": None,
            "eval_solved_rate": None,
            "eval_any_step_solved_rate": None,
            "eval_episode_length": None,
            "mimic_eval": ev.get("mimic_eval"),
        }
    return {
        "eval_return": ev["mean_return"],
        "eval_solved_rate": ev["final_solved_rate"],
        "eval_any_step_solved_rate": ev["any_step_solved_rate"],
        "eval_episode_length": ev["mean_episode_length"],
        "mimic_eval": ev.get("mimic_eval"),
    }


def _run_ppo_cpu(
    env_id: str,
    seed: int,
    env_steps: int,
    eval_every_steps: int,
    eval_episodes: int,
    mimic_clips: int,
    run_dir: Path,
    myosuite_root: Path | None,
) -> dict[str, Any]:
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.utils import set_random_seed

    train_sb3 = load_repo_script("train_sb3", myosuite_root)
    claim_summary(run_dir, "ppo", remove=False)
    set_random_seed(seed)
    vec_env = train_sb3.make_vec_env(env_id, n_envs=1, seed=seed, vec_env="dummy")
    curve: list[dict[str, Any]] = []
    eval_wall = 0.0
    t0 = time.perf_counter()

    class _CurveCallback(BaseCallback):
        """Scores the policy at rollout boundaries; evaluation time is not training time."""

        def __init__(self) -> None:
            super().__init__()
            self.next_eval = eval_every_steps

        def _on_rollout_start(self) -> None:
            nonlocal eval_wall
            if (
                eval_every_steps > 0
                and eval_episodes > 0
                and self.num_timesteps >= self.next_eval
            ):
                t_ev = time.perf_counter()
                train_wall = t_ev - t0 - eval_wall
                ev = evaluate_policy_cpu(
                    env_id,
                    lambda o: self.model.predict(o, deterministic=True)[0],
                    episodes=eval_episodes,
                    seed=seed,
                )
                eval_wall += time.perf_counter() - t_ev
                curve.append(
                    {
                        "env_steps": int(self.num_timesteps),
                        "train_wall_s": round(train_wall, 4),
                        **ev,
                    }
                )
                while self.next_eval <= self.num_timesteps:
                    self.next_eval += eval_every_steps

        def _on_step(self) -> bool:
            return True

    try:
        model = train_sb3.build_model("ppo", vec_env, seed=seed, device="cpu")
        if env_steps % model.n_steps:
            raise ValueError(
                f"env_steps={env_steps} is not a multiple of PPO's rollout of "
                f"{model.n_steps} steps; SB3 would round the budget up."
            )
        claim_summary(run_dir, "ppo")
        model.learn(total_timesteps=env_steps, callback=_CurveCallback())
        train_wall_s = time.perf_counter() - t0 - eval_wall
        actual_steps = int(model.num_timesteps)
        model.save(str(run_dir / "model"))
        final_ev = evaluate_policy_cpu(
            env_id,
            lambda o: model.predict(o, deterministic=True)[0],
            episodes=eval_episodes,
            seed=seed,
            mimic_clips=mimic_clips if env_id == "myoMimic-v0" else 0,
        )
    finally:
        vec_env.close()
    if eval_episodes > 0:
        curve.append(
            {
                "env_steps": actual_steps,
                "train_wall_s": round(train_wall_s, 4),
                **{k: v for k, v in final_ev.items() if k != "mimic_eval"},
            }
        )
    return _write_summary(
        run_dir,
        {
            "method": "ppo",
            "backend": "cpu",
            "env_id": env_id,
            "seed": seed,
            "num_envs": 1,
            "eval_episodes": eval_episodes,
            "env_steps": actual_steps,
            "train_wall_s": train_wall_s,
            "steps_per_sec": actual_steps / max(train_wall_s, 1e-8),
            "peak_torch_cuda_mb": 0.0,
            "peak_rss_mb": peak_rss_mb(),
            **_final_metrics(final_ev, eval_episodes),
            "learning_curve": curve,
        },
    )


def _ppo_eval_iterations(total_iters: int, eval_iters: int) -> list[int]:
    """RSL-RL iterations whose checkpoint the mjlab PPO arm evaluates.

    ``model_{it}.pt`` holds the policy after ``it + 1`` updates, so iteration ``it`` is
    evaluated when ``(it + 1) * steps_per_iter`` reaches a multiple of the evaluation
    interval, and the last iteration always is.
    """
    return [
        it
        for it in range(total_iters)
        if (it + 1) % eval_iters == 0 or it == total_iters - 1
    ]


@contextlib.contextmanager
def _save_only(runner_cls: type, names: set[str]) -> Iterator[None]:
    """Let ``runner_cls.save`` write only the checkpoint files named in ``names``.

    RSL-RL saves at ``it % save_interval == 0``, one iteration off the evaluated
    ``(it + 1) % eval_iters == 0``, so the arm keeps ``save_interval = 1`` and skips the
    other saves here instead of writing every iteration's checkpoint (about 15 GB for a
    2M-step ``myoMimic-v0`` run) and deleting them afterwards. The class is restored on exit.
    """
    own = runner_cls.__dict__.get("save")
    inherited = runner_cls.save

    def save(self: Any, path: str, *args: Any, **kwargs: Any) -> Any:
        if Path(path).name in names:
            return inherited(self, path, *args, **kwargs)
        return None

    runner_cls.save = save  # type: ignore[attr-defined]
    try:
        yield
    finally:
        if own is None:
            del runner_cls.save  # type: ignore[attr-defined]
        else:
            runner_cls.save = own  # type: ignore[attr-defined]


def _run_ppo_mjlab(
    env_id: str,
    seed: int,
    num_envs: int,
    env_steps: int,
    eval_every_steps: int,
    eval_episodes: int,
    mimic_clips: int,
    run_dir: Path,
    myosuite_root: Path | None,
) -> dict[str, Any]:
    import torch
    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator,
    )

    from myosuite import make_env
    from myosuite.utils.rslrl_policy import load_rslrl_policy

    from myosuite_training.evaluation import has_cpu_registration

    if not has_cpu_registration(env_id):
        raise ValueError(
            f"{env_id!r} has no CPU registration; the PPO arm scores checkpoints on CPU."
        )
    train_mjlab = load_repo_script("train_mjlab", myosuite_root)
    # Only clear a folder this function created: empty, or marked as a GPU PPO arm.
    marker = run_dir / ".ppo_mjlab_arm"
    if any(run_dir.iterdir()) and not marker.exists():
        raise FileExistsError(
            f"{run_dir} is not empty and was not written by run_ppo_baseline; "
            "use a separate folder."
        )
    claim_summary(run_dir, "ppo", remove=False)

    _ensure_cuda_visible()
    device = "cuda:0"
    torch.empty(0, device=device)
    torch.cuda.reset_peak_memory_stats(device)

    # The registered default runner (myo_ppo_runner_cfg), only resized and seeded.
    cfg = train_mjlab.TrainConfig.from_task(env_id)
    cfg.env.scene.num_envs = num_envs
    steps_per_iter = num_envs * int(cfg.agent.num_steps_per_env)
    if env_steps % steps_per_iter:
        raise ValueError(
            f"env_steps={env_steps} is not a multiple of {steps_per_iter} "
            f"({num_envs} envs x {cfg.agent.num_steps_per_env} steps per iteration)."
        )
    # The request is valid: only now remove the results of an earlier run.
    claim_summary(run_dir, "ppo")
    marker.touch()
    for stale in [*run_dir.glob("model_*.pt"), *run_dir.glob("events.out.tfevents.*")]:
        stale.unlink()
    total_iters = env_steps // steps_per_iter
    eval_iters = (
        max(1, eval_every_steps // steps_per_iter)
        if eval_every_steps > 0
        else total_iters
    )
    cfg.agent.seed = seed
    cfg.agent.max_iterations = total_iters
    cfg.agent.save_interval = 1
    cfg.agent.logger = "tensorboard"
    cfg = dataclasses.replace(cfg, stop_on_success=False)
    eval_its = _ppo_eval_iterations(total_iters, eval_iters)

    # The runner class train_mjlab.run_train builds for this task.
    from mjlab.rl import MjlabOnPolicyRunner
    from mjlab.tasks.registry import load_runner_cls

    runner_cls = load_runner_cls(env_id) or MjlabOnPolicyRunner

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with _save_only(runner_cls, {f"model_{it}.pt" for it in eval_its}):
        train_mjlab.run_train(env_id, cfg, run_dir)
    torch.cuda.synchronize()
    run_train_total_wall_s = time.perf_counter() - t0
    peak_cuda_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)

    # Training wall time excludes setup: sum RSL-RL's per-iteration collection and learning times.
    ea = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    ea.Reload()
    collect = {s.step: float(s.value) for s in ea.Scalars("Perf/collection_time")}
    learn = {s.step: float(s.value) for s in ea.Scalars("Perf/learning_time")}
    cum_wall: dict[int, float] = {}
    running = 0.0
    for it in range(total_iters):
        if it not in collect or it not in learn:
            raise RuntimeError(
                f"Missing TensorBoard timing for iteration {it} in {run_dir}"
            )
        running += collect[it] + learn[it]
        cum_wall[it] = running

    probe = make_env(env_id, backend="cpu")
    act_dim = int(probe.action_space.shape[0])
    probe.close()

    # Nothing else is saved now; this only matters if run_train builds another runner class.
    keep = set(eval_its)
    for ckpt in run_dir.glob("model_*.pt"):
        suffix = ckpt.stem.split("_")[1]
        if suffix.isdigit() and int(suffix) not in keep:
            ckpt.unlink()
    curve: list[dict[str, Any]] = []
    final_ev: dict[str, Any] = {}
    for idx, it in enumerate(eval_its):
        ckpt = run_dir / f"model_{it}.pt"
        if not ckpt.is_file():
            raise FileNotFoundError(f"Expected PPO checkpoint not found: {ckpt}")
        is_last = idx == len(eval_its) - 1
        policy = load_rslrl_policy(ckpt, act_dim)
        ev = evaluate_policy_cpu(
            env_id,
            lambda o, p=policy: p.act(o[None, :], stochastic=False)[0],
            episodes=eval_episodes,
            seed=seed,
            mimic_clips=mimic_clips if is_last and env_id == "myoMimic-v0" else 0,
        )
        if eval_episodes > 0:
            curve.append(
                {
                    "env_steps": (it + 1) * steps_per_iter,
                    "train_wall_s": round(cum_wall[it], 4),
                    **{k: v for k, v in ev.items() if k != "mimic_eval"},
                }
            )
        if is_last:
            final_ev = ev

    actual_steps = total_iters * steps_per_iter
    train_wall_s = cum_wall[total_iters - 1]
    return _write_summary(
        run_dir,
        {
            "method": "ppo",
            "backend": "mjlab",
            "env_id": env_id,
            "seed": seed,
            "num_envs": num_envs,
            "eval_episodes": eval_episodes,
            "env_steps": actual_steps,
            "train_wall_s": train_wall_s,
            "run_train_total_wall_s": run_train_total_wall_s,
            "steps_per_sec": actual_steps / max(train_wall_s, 1e-8),
            "peak_torch_cuda_mb": peak_cuda_mb,
            "peak_rss_mb": peak_rss_mb(),
            **_final_metrics(final_ev, eval_episodes),
            "learning_curve": curve,
        },
    )


def run_ppo_baseline(
    env_id: str,
    backend: str,
    *,
    seed: int,
    env_steps: int,
    run_dir: Path,
    num_envs: int = 1,
    eval_every_steps: int = 0,
    eval_episodes: int = 20,
    mimic_clips: int = 10,
    myosuite_root: Path | None = None,
) -> dict[str, Any]:
    """Train and score the PPO reference arm for one task, backend and seed.

    CPU: Stable-Baselines3 ``PPO("MlpPolicy")`` with default hyperparameters on one
    environment, as ``scripts/train_sb3.py --algo ppo`` builds it. GPU: RSL-RL through
    ``scripts/train_mjlab.py`` with the registered runner config, resized to
    ``num_envs`` and stopped after ``env_steps``. Every scored checkpoint is evaluated
    on the CPU environment with :func:`evaluate_policy_cpu`.

    Args:
        env_id: Registered environment id.
        backend: ``"cpu"`` or ``"mjlab"``.
        seed: Seed of the run.
        env_steps: Environment-step budget.
        run_dir: Output folder; receives ``summary.json`` and checkpoints. On ``mjlab``,
            earlier ``model_*.pt`` and TensorBoard files in it are deleted first; a
            non-empty folder not written by this function is refused.
        num_envs: Parallel environments (``mjlab``; the CPU arm takes only 1).
        eval_every_steps: Learning-curve evaluation period in environment steps (``0``: final only).
        eval_episodes: Episodes per evaluation.
        mimic_clips: Clips for the final ``myoMimic-v0`` tracking evaluation.
        myosuite_root: MyoSuite checkout holding ``scripts/``; see :func:`load_repo_script`.

    Returns:
        The summary also written to ``run_dir / "summary.json"``.
    """
    from myosuite_training.artifacts import require_myosuite_apis

    if env_steps < 1:
        raise ValueError(f"env_steps must be positive, got {env_steps}")
    if backend not in ("cpu", "mjlab"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'cpu' or 'mjlab'")
    if backend == "cpu" and num_envs != 1:
        raise ValueError(
            "CPU PPO trains on one environment, as scripts/train_sb3.py does by "
            f"default; got num_envs={num_envs}."
        )
    require_myosuite_apis(rsl_rl=backend == "mjlab")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if backend == "cpu":
        return _run_ppo_cpu(
            env_id,
            seed,
            env_steps,
            eval_every_steps,
            eval_episodes,
            mimic_clips,
            run_dir,
            myosuite_root,
        )
    return _run_ppo_mjlab(
        env_id,
        seed,
        num_envs,
        env_steps,
        eval_every_steps,
        eval_episodes,
        mimic_clips,
        run_dir,
        myosuite_root,
    )


def _mean_std(values: list[float]) -> str:
    if not values:
        return "n/a"
    if len(values) == 1:
        return f"{values[0]:.2f}"
    return f"{statistics.mean(values):.2f} ± {statistics.stdev(values):.2f}"


def results_table(out_dir: Path) -> str:
    """Aggregate ``<out_dir>/<backend>/<env_id>/<method>_s<seed>/summary.json`` into Markdown.

    Args:
        out_dir: Benchmark output root.

    Returns:
        One Markdown table row per backend, task and method, with mean ± std over seeds.

    Raises:
        ValueError: If neither summary nor folder names a seed; if a summary records a method,
            env_id, backend or seed that differs from its path; if one row repeats a seed, its seeds differ in ``env_steps``,
            ``num_envs``, ``eval_episodes`` or Mimic clips, or only some of them report a
            metric; or if the methods of one backend and task differ in seeds, ``env_steps``,
            ``eval_episodes`` or Mimic clips.
    """
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for path in sorted(Path(out_dir).glob("*/*/*_s*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        method, _, seed = path.parent.name.rpartition("_s")
        if summary.get("seed") is None and not seed.isdigit():
            raise ValueError(
                f"{path}: neither the summary nor the folder names a seed, so it "
                "cannot be counted as a run."
            )
        key = (path.parents[2].name, path.parents[1].name, method)
        for field, expected in zip(
            ("backend", "env_id", "method", "seed"), (*key, seed), strict=True
        ):
            recorded = summary.get(field)
            if field == "seed" and not expected.isdigit():
                continue
            if recorded is not None and str(recorded) != expected:
                raise ValueError(
                    f"{path}: records {field}={recorded!r}, but its path says {expected!r}."
                )
        if summary.get("seed") is None:
            summary["seed"] = int(seed)
        groups.setdefault(key, []).append(summary)
    protocols: dict[tuple[str, str, str], set[Any]] = {}
    for (backend, env_id, method), runs in groups.items():
        seeds = [r["seed"] for r in runs]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"{backend}/{env_id}/{method}: repeated seeds {seeds}.")
        for field in ("env_steps", "num_envs", "eval_episodes"):
            values = {r.get(field) for r in runs}
            if len(values) > 1:
                raise ValueError(
                    f"{backend}/{env_id}/{method}: seeds differ in {field} "
                    f"{sorted(values, key=str)}; use a separate --out-dir per protocol."
                )
        first = runs[0]
        for field, value in (
            ("seeds", tuple(sorted(seeds))),
            ("env_steps", first.get("env_steps")),
            ("eval_episodes", first.get("eval_episodes")),
            ("Mimic clips", (first.get("mimic_eval") or {}).get("n_clips")),
        ):
            protocols.setdefault((backend, env_id, field), set()).add(value)
    for (backend, env_id, field), values in protocols.items():
        if len(values) > 1:
            raise ValueError(
                f"{backend}/{env_id}: methods differ in {field} {sorted(values, key=str)}."
            )
    lines = [
        "| Backend | Task | Method | Seeds | Env steps | Return | Final solved % "
        "| Any-step solved % | Episode steps | MPJPE (mm) | Train wall (s) | Steps/s "
        "| Peak RSS, main process (MB) | Peak torch CUDA (MB) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: "
        "| ---: | ---: | ---: |",
    ]
    for (backend, env_id, method), runs in sorted(groups.items()):

        def col(key: str, scale: float = 1.0, runs: list[dict[str, Any]] = runs) -> str:
            vals = [float(r[key]) * scale for r in runs if r.get(key) is not None]
            if 0 < len(vals) < len(runs):
                raise ValueError(
                    f"{backend}/{env_id}/{method}: only {len(vals)} of {len(runs)} "
                    f"seeds report {key}."
                )
            return _mean_std(vals)

        mimic = [r["mimic_eval"] for r in runs if r.get("mimic_eval")]
        if 0 < len(mimic) < len(runs) or len({m.get("n_clips") for m in mimic}) > 1:
            raise ValueError(
                f"{backend}/{env_id}/{method}: seeds differ in their Mimic clip evaluation."
            )
        mpjpe = [float(m["mpjpe_mm"]) for m in mimic]
        lines.append(
            f"| {backend} | `{env_id}` | {method} | {len(runs)} "
            f"| {int(statistics.mean(r['env_steps'] for r in runs)):,} "
            f"| {col('eval_return')} | {col('eval_solved_rate', 100.0)} "
            f"| {col('eval_any_step_solved_rate', 100.0)} | {col('eval_episode_length')} "
            f"| {_mean_std(mpjpe)} "
            f"| {col('train_wall_s')} | {col('steps_per_sec')} | {col('peak_rss_mb')} "
            f"| {col('peak_torch_cuda_mb')} |"
        )
    return "\n".join(lines) + "\n"


def _add_protocol_flags(
    parser: argparse.ArgumentParser, num_envs: int, out_dir: str
) -> None:
    """Add the flags that every arm of the benchmark shares."""
    parser.add_argument("--backend", required=True, choices=["cpu", "mjlab"])
    parser.add_argument("--env-id", required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--num-envs", type=int, default=num_envs)
    parser.add_argument("--env-steps", type=int, required=True)
    parser.add_argument("--eval-every-steps", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--eval-mimic-clips", type=int, default=10)
    parser.add_argument("--out-dir", type=Path, default=Path(out_dir))


def run_method_arm(
    method: str,
    config_cls: type,
    train: Callable[[Any], dict[str, Any]],
    argv: list[str] | None = None,
    *,
    defaults: Callable[[str, int], dict[str, Any]] | None = None,
) -> int:
    """Command line of one method's benchmark arm, scored like the PPO arm.

    Writes ``<out-dir>/<backend>/<env-id>/<method>_s<seed>/summary.json``. Arguments after
    the harness flags set the method's own config fields (e.g. ``--batch-size 256``).

    Args:
        method: Short method name, e.g. ``"sac"``.
        config_cls: The method's config dataclass, with the fields of ``HARNESS_FIELDS``.
        train: Trains one config and returns its summary.
        argv: Arguments (default: ``sys.argv[1:]``).
        defaults: ``(backend, vector steps) -> config fields`` that differ from the
            config's own defaults; flags override them.

    Returns:
        The process exit code.
    """
    import tyro

    parser = argparse.ArgumentParser(
        description=f"Run the {method.upper()} arm of the benchmark. Other flags are "
        f"passed to the {method.upper()} config.",
        allow_abbrev=False,
    )
    _add_protocol_flags(parser, num_envs=4, out_dir=f"logs/{method}_bench")
    args, method_args = parser.parse_known_args(argv)
    owned = {f"--{f}" for f in HARNESS_FIELDS}
    # tyro also accepts --flag_name for --flag-name, so compare both spellings.
    clash = [a for a in method_args if a.split("=", 1)[0].replace("_", "-") in owned]
    if clash:
        parser.error(f"{', '.join(clash)} is set by the harness; use its own flags")
    # Equal budgets: the PPO arm refuses budgets it would round, so this one does too.
    if args.env_steps < 1 or args.env_steps % args.num_envs:
        parser.error(
            f"--env-steps must be a positive multiple of --num-envs ({args.num_envs})"
        )

    run_dir = args.out_dir / args.backend / args.env_id / f"{method}_s{args.seed}"
    steps = args.env_steps // args.num_envs
    every = args.eval_every_steps
    base = config_cls(
        env_id=args.env_id,
        backend=args.backend,
        run_dir=run_dir,
        seed=args.seed,
        num_envs=args.num_envs,
        max_global_steps=steps,
        eval_episodes=args.eval_episodes,
        eval_every=max(1, every // args.num_envs) if every > 0 else 0,
        eval_mimic_clips=args.eval_mimic_clips,
        **(defaults(args.backend, steps) if defaults else {}),
    )
    res = train(tyro.cli(config_cls, args=method_args, default=base))
    print(json.dumps({"run_dir": str(run_dir), "eval_return": res["eval_return"]}))
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI: ``myosuite-training-bench {ppo,table} ...``."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ppo = sub.add_parser("ppo", help="Run the PPO reference arm.")
    _add_protocol_flags(ppo, num_envs=1, out_dir="logs/bench")
    ppo.add_argument("--myosuite-root", type=Path, default=None)
    table = sub.add_parser("table", help="Print the Markdown results table.")
    table.add_argument("out_dir", type=Path)
    args = parser.parse_args(argv)

    if args.command == "table":
        print(results_table(args.out_dir), end="")
        return 0
    run_dir = args.out_dir / args.backend / args.env_id / f"ppo_s{args.seed}"
    res = run_ppo_baseline(
        args.env_id,
        args.backend,
        seed=args.seed,
        env_steps=args.env_steps,
        run_dir=run_dir,
        num_envs=args.num_envs,
        eval_every_steps=args.eval_every_steps,
        eval_episodes=args.eval_episodes,
        mimic_clips=args.eval_mimic_clips,
        myosuite_root=args.myosuite_root,
    )
    print(json.dumps({"run_dir": str(run_dir), "eval_return": res["eval_return"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
