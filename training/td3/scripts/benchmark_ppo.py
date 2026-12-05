#!/usr/bin/env python3
# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Run one arm (TD3 or the PPO reference) of the four-task benchmark.

Both arms write ``<out-dir>/<backend>/<env-id>/<method>_s<seed>/summary.json`` with the
same keys; ``myosuite-training-bench table <out-dir>`` aggregates them. Arguments after
the harness flags are passed to ``myosuite-td3`` (e.g. ``--num-steps 8``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import tyro

from myosuite_td3.train import TD3Config, train_td3
from myosuite_training.benchmark import run_ppo_baseline


#: TD3Config fields the harness sets from its own flags, so the protocol stays equal.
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


def main(argv: list[str] | None = None) -> int:
    """Parse the harness flags and run the selected arm."""
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--method", required=True, choices=["td3", "ppo"])
    p.add_argument("--backend", required=True, choices=["cpu", "mjlab"])
    p.add_argument("--env-id", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--env-steps", type=int, required=True)
    p.add_argument("--eval-every-steps", type=int, default=0)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--eval-mimic-clips", type=int, default=10)
    p.add_argument("--out-dir", type=Path, default=Path("logs/td3_bench"))
    p.add_argument("--myosuite-root", type=Path, default=None)
    args, td3_args = p.parse_known_args(argv)
    owned = {f"--{f}" for f in HARNESS_FIELDS}
    # tyro also accepts --flag_name for --flag-name, so compare both spellings.
    clash = [a for a in td3_args if a.split("=", 1)[0].replace("_", "-") in owned]
    if clash:
        p.error(f"{', '.join(clash)} is set by the harness; use its own flags")

    run_dir = args.out_dir / args.backend / args.env_id / f"{args.method}_s{args.seed}"
    if args.method == "ppo":
        if td3_args:
            p.error(f"unrecognized arguments for PPO: {' '.join(td3_args)}")
        res = run_ppo_baseline(
            args.env_id,
            args.backend,
            seed=args.seed,
            env_steps=args.env_steps,
            run_dir=run_dir,
            num_envs=args.num_envs if args.backend == "mjlab" else 1,
            eval_every_steps=args.eval_every_steps,
            eval_episodes=args.eval_episodes,
            mimic_clips=args.eval_mimic_clips,
            myosuite_root=args.myosuite_root,
        )
    else:
        if args.env_steps % args.num_envs:
            p.error(f"--env-steps must be a multiple of --num-envs ({args.num_envs})")
        global_steps = args.env_steps // args.num_envs
        base = TD3Config(
            env_id=args.env_id,
            backend=args.backend,
            run_dir=run_dir,
            seed=args.seed,
            num_envs=args.num_envs,
            max_global_steps=global_steps,
            eval_episodes=args.eval_episodes,
            eval_every=(
                max(1, args.eval_every_steps // args.num_envs)
                if args.eval_every_steps > 0
                else 0
            ),
            eval_mimic_clips=args.eval_mimic_clips,
            log_every=max(1, global_steps // 50),
        )
        res = train_td3(tyro.cli(TD3Config, args=td3_args, default=base))
    print(json.dumps({"run_dir": str(run_dir), "eval_return": res["eval_return"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
