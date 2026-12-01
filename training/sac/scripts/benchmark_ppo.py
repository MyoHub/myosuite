#!/usr/bin/env python3
# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Side-by-side 4-task benchmark harness comparing SAC against PPO."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))

from myosuite import make_env  # noqa: E402
from myosuite_sac.train import (  # noqa: E402
    SACConfig,
    evaluate_policy_cpu,
    get_peak_rss_mb,
    train_sac,
)


def run_ppo(
    env_id: str,
    backend: str,
    seed: int,
    num_envs: int,
    env_steps: int,
    eval_every_steps: int,
    eval_episodes: int,
    mimic_clips: int,
    run_dir: Path,
) -> dict[str, Any]:
    """Run PPO through `scripts/train_sb3.py` (CPU) or `scripts/train_mjlab.py` (GPU)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    if backend == "cpu":
        if num_envs != 1:
            raise ValueError(
                f"CPU PPO benchmark baseline uses --num-envs 1 (matching scripts/train_sb3.py default); got --num-envs {num_envs}"
            )
        from scripts.train_sb3 import _make_vec_env
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import BaseCallback
        from stable_baselines3.common.utils import set_random_seed

        set_random_seed(seed)
        vec_env = _make_vec_env(env_id, n_envs=1, seed=seed, vec_env="dummy")
        curve: list[dict[str, Any]] = []
        eval_wall_accum = 0.0
        t0 = time.perf_counter()

        class _RolloutCurveCallback(BaseCallback):
            def __init__(self) -> None:
                super().__init__()
                self.next_eval = eval_every_steps

            def _on_rollout_start(self) -> None:
                nonlocal eval_wall_accum
                if (
                    eval_every_steps > 0
                    and self.num_timesteps > 0
                    and self.num_timesteps >= self.next_eval
                ):
                    t_ev = time.perf_counter()
                    train_w = t_ev - t0 - eval_wall_accum
                    ev = evaluate_policy_cpu(
                        env_id,
                        lambda o: self.model.predict(o, deterministic=True)[0],
                        episodes=eval_episodes,
                        seed=seed,
                    )
                    eval_wall_accum += time.perf_counter() - t_ev
                    curve.append(
                        {
                            "env_steps": int(self.num_timesteps),
                            "train_wall_s": round(train_w, 4),
                            **ev,
                        }
                    )
                    self.next_eval += eval_every_steps

            def _on_step(self) -> bool:
                return True

        try:
            model = PPO("MlpPolicy", vec_env, seed=seed, verbose=0, device="cpu")
            model.learn(total_timesteps=env_steps, callback=_RolloutCurveCallback())
            train_wall_s = time.perf_counter() - t0 - eval_wall_accum
            actual_steps = int(model.num_timesteps)
            model.save(str(run_dir / "model"))
            final_ev = evaluate_policy_cpu(
                env_id,
                lambda o: model.predict(o, deterministic=True)[0],
                episodes=eval_episodes,
                seed=seed,
                mimic_clips=mimic_clips if env_id == "myoMimic-v0" else 0,
            )
            curve.append(
                {
                    "env_steps": actual_steps,
                    "train_wall_s": round(train_wall_s, 4),
                    **{k: v for k, v in final_ev.items() if k != "mimic_eval"},
                }
            )
            out = {
                "method": "ppo",
                "backend": "cpu",
                "env_id": env_id,
                "seed": seed,
                "num_envs": 1,
                "env_steps": actual_steps,
                "train_wall_s": train_wall_s,
                "steps_per_sec": actual_steps / max(train_wall_s, 1e-8),
                "peak_torch_cuda_mb": 0.0,
                "peak_rss_mb": get_peak_rss_mb(),
                "eval_return": final_ev["mean_return"],
                "eval_solved_rate": final_ev["final_solved_rate"],
                "eval_any_step_solved_rate": final_ev["any_step_solved_rate"],
                "eval_episode_length": final_ev["mean_episode_length"],
                "mimic_eval": final_ev.get("mimic_eval"),
                "learning_curve": curve,
            }
            (run_dir / "summary.json").write_text(
                json.dumps(out, indent=2) + "\n", encoding="utf-8"
            )
            return out
        finally:
            vec_env.close()

    from myosuite.utils.rslrl_policy import load_rslrl_policy
    from scripts.train_mjlab import TrainConfig, run_train
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    for stale in list(run_dir.glob("model_*.pt")) + list(
        run_dir.glob("events.out.tfevents.*")
    ):
        stale.unlink()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    device = "cuda:0"
    torch.empty(0, device=device)
    torch.cuda.reset_peak_memory_stats(device)

    cfg = TrainConfig.from_task(env_id)
    cfg.env.scene.num_envs = num_envs
    steps_per_iter = num_envs * int(cfg.agent.num_steps_per_env)
    total_iters = max(1, env_steps // steps_per_iter)
    eval_iters = (
        max(1, eval_every_steps // steps_per_iter)
        if eval_every_steps > 0
        else total_iters
    )
    actual_steps = total_iters * steps_per_iter
    cfg.agent.seed = seed
    cfg.agent.max_iterations = total_iters
    cfg.agent.save_interval = 1
    cfg.agent.logger = "tensorboard"
    cfg = dataclasses.replace(cfg, stop_on_success=False)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    run_train(env_id, cfg, run_dir)
    torch.cuda.synchronize()
    run_train_total_wall_s = time.perf_counter() - t0
    peak_cuda_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)

    ea = EventAccumulator(str(run_dir))
    ea.Reload()
    collect_by_it = {s.step: float(s.value) for s in ea.Scalars("Perf/collection_time")}
    learn_by_it = {s.step: float(s.value) for s in ea.Scalars("Perf/learning_time")}
    cum_wall_by_it: dict[int, float] = {}
    running_wall = 0.0
    for it in range(total_iters):
        if it not in collect_by_it or it not in learn_by_it:
            raise RuntimeError(
                f"Missing TensorBoard timing scalars for iteration {it} in {run_dir}"
            )
        running_wall += collect_by_it[it] + learn_by_it[it]
        cum_wall_by_it[it] = running_wall
    train_wall_s = cum_wall_by_it[total_iters - 1]

    probe = make_env(env_id, backend="cpu")
    act_dim = int(probe.action_space.shape[0])
    probe.close()

    eval_it_list = [
        it
        for it in range(total_iters)
        if ((it + 1) % eval_iters == 0) or (it == total_iters - 1)
    ]
    keep_set = set(eval_it_list)
    for ckpt_f in run_dir.glob("model_*.pt"):
        suffix = ckpt_f.stem.split("_")[1]
        if suffix.isdigit() and int(suffix) not in keep_set:
            ckpt_f.unlink()

    curve = []
    final_ev: dict[str, Any] = {}
    for idx, it in enumerate(eval_it_list):
        ckpt_p = run_dir / f"model_{it}.pt"
        if not ckpt_p.is_file():
            raise FileNotFoundError(f"Expected PPO checkpoint not found: {ckpt_p}")
        is_last = idx == len(eval_it_list) - 1
        step_cnt = (it + 1) * steps_per_iter
        rsl_pol = load_rslrl_policy(ckpt_p, act_dim)
        ev = evaluate_policy_cpu(
            env_id,
            lambda o, p=rsl_pol: p.act(o[None, :], stochastic=False)[0],
            episodes=eval_episodes,
            seed=seed,
            mimic_clips=(mimic_clips if is_last and env_id == "myoMimic-v0" else 0),
        )
        curve.append(
            {
                "env_steps": step_cnt,
                "train_wall_s": round(cum_wall_by_it[it], 4),
                **{k: v for k, v in ev.items() if k != "mimic_eval"},
            }
        )
        if is_last:
            final_ev = ev

    out = {
        "method": "ppo",
        "backend": "mjlab",
        "env_id": env_id,
        "seed": seed,
        "num_envs": num_envs,
        "env_steps": actual_steps,
        "train_wall_s": train_wall_s,
        "run_train_total_wall_s": run_train_total_wall_s,
        "steps_per_sec": actual_steps / max(train_wall_s, 1e-8),
        "peak_torch_cuda_mb": peak_cuda_mb,
        "peak_rss_mb": get_peak_rss_mb(),
        "eval_return": final_ev["mean_return"],
        "eval_solved_rate": final_ev["final_solved_rate"],
        "eval_any_step_solved_rate": final_ev["any_step_solved_rate"],
        "eval_episode_length": final_ev["mean_episode_length"],
        "mimic_eval": final_ev.get("mimic_eval"),
        "learning_curve": curve,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8"
    )
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", required=True, choices=["sac", "ppo"])
    p.add_argument("--backend", required=True, choices=["cpu", "mjlab"])
    p.add_argument("--env-id", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--env-steps", type=int, default=16_384)
    p.add_argument("--eval-every-steps", type=int, default=4_096)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--buffer-size", type=int, default=4_096)
    p.add_argument("--num-updates", type=int, default=None)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--eval-mimic-clips", type=int, default=10)
    p.add_argument("--out-dir", type=Path, default=Path("logs/sac_bench"))
    args = p.parse_args(argv)

    run_dir = args.out_dir / args.backend / args.env_id / f"{args.method}_s{args.seed}"
    if args.method == "ppo":
        res = run_ppo(
            args.env_id,
            args.backend,
            args.seed,
            args.num_envs,
            args.env_steps,
            args.eval_every_steps,
            args.eval_episodes,
            args.eval_mimic_clips,
            run_dir,
        )
    else:
        gsteps = max(1, args.env_steps // args.num_envs)
        eval_g = (
            max(1, args.eval_every_steps // args.num_envs)
            if args.eval_every_steps > 0
            else 0
        )
        res = train_sac(
            SACConfig(
                env_id=args.env_id,
                backend=args.backend,
                run_dir=run_dir,
                seed=args.seed,
                num_envs=args.num_envs,
                max_global_steps=gsteps,
                buffer_size=args.buffer_size,
                batch_size=args.batch_size,
                num_updates=args.num_updates,
                learning_starts=min(16, max(2, gsteps // 4)),
                amp=(args.backend == "mjlab"),
                compile=args.compile,
                eval_episodes=args.eval_episodes,
                eval_every=eval_g,
                eval_mimic_clips=args.eval_mimic_clips,
                log_every=0,
                export_onnx=True,
            )
        )
    print(json.dumps({"run_dir": str(run_dir), "eval_return": res["eval_return"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
