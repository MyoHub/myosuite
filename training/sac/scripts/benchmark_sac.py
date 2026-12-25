#!/usr/bin/env python3
# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Run the SAC arm of the four-task benchmark.

Writes ``<out-dir>/<backend>/<env-id>/sac_s<seed>/summary.json``, next to the PPO
reference arm of ``myosuite-training-bench ppo``; ``myosuite-training-bench table
<out-dir>`` aggregates both.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from myosuite_sac.train import SACConfig, train_sac


def main(argv: list[str] | None = None) -> int:
    """Parse the harness flags and run SAC."""
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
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
        help="SAC: step while updating (CUDA only)",
    )
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--eval-mimic-clips", type=int, default=10)
    p.add_argument("--out-dir", type=Path, default=Path("logs/sac_bench"))
    args = p.parse_args(argv)

    run_dir = args.out_dir / args.backend / args.env_id / f"sac_s{args.seed}"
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
