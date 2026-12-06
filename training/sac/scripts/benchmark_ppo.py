#!/usr/bin/env python3
# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Run one arm (SAC or the PPO reference) of the four-task benchmark.

Both arms write ``<out-dir>/<backend>/<env-id>/<method>_s<seed>/summary.json``;
``myosuite-training-bench table <out-dir>`` aggregates them. The PPO arm is
``myosuite_training.benchmark.run_ppo_baseline``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from myosuite_sac.train import SACConfig, train_sac
from myosuite_training.benchmark import run_ppo_baseline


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
    myosuite_root: Path | None = None,
) -> dict[str, Any]:
    """Run the PPO arm; the CPU baseline uses one environment, as ``scripts/train_sb3.py``.

    Raises:
        ValueError: If a CPU run asks for more than one environment.
    """
    if backend == "cpu" and num_envs != 1:
        raise ValueError(
            "CPU PPO benchmark baseline uses --num-envs 1 (matching scripts/train_sb3.py "
            f"default); got --num-envs {num_envs}"
        )
    return run_ppo_baseline(
        env_id,
        backend,
        seed=seed,
        env_steps=env_steps,
        run_dir=run_dir,
        num_envs=num_envs,
        eval_every_steps=eval_every_steps,
        eval_episodes=eval_episodes,
        mimic_clips=mimic_clips,
        myosuite_root=myosuite_root,
    )


def main(argv: list[str] | None = None) -> int:
    """Parse the harness flags and run the selected arm."""
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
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
    p.add_argument(
        "--overlap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="SAC: step while updating (CUDA only; the README tables used --no-overlap)",
    )
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--eval-mimic-clips", type=int, default=10)
    p.add_argument("--out-dir", type=Path, default=Path("logs/sac_bench"))
    p.add_argument("--myosuite-root", type=Path, default=None)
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
            args.myosuite_root,
        )
    else:
        # Equal budgets: the PPO arm refuses budgets it would round, so SAC does too.
        if args.env_steps % args.num_envs:
            p.error(f"--env-steps must be a multiple of --num-envs ({args.num_envs})")
        gsteps = args.env_steps // args.num_envs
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
                overlap=args.overlap,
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
    raise SystemExit(main())
