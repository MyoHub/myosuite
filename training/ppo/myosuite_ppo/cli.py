# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""``myosuite-ppo``: run the CPU (SB3) or GPU (mjlab) PPO trainer."""

from __future__ import annotations

import sys
from pathlib import Path

_USAGE = """\
usage: myosuite-ppo {sb3,mjlab} <env_id> [args...]

  sb3     CPU Stable-Baselines3 trainer (PPO, SAC, TD3); same arguments as
          python scripts/train_sb3.py
  mjlab   GPU mjlab + RSL-RL PPO trainer; same arguments as
          python scripts/train_mjlab.py

Options: `myosuite-ppo sb3 --help`, `myosuite-ppo mjlab <env_id> --help`."""


def main(argv: list[str] | None = None) -> int:
    """Dispatch to a trainer.

    Args:
        argv: Arguments after ``myosuite-ppo``; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(_USAGE)
        return 0
    backend, rest = args[0], args[1:]
    if backend not in ("sb3", "mjlab"):
        print(
            f"error: unknown backend {backend!r} (expected sb3 or mjlab)\n",
            file=sys.stderr,
        )
        print(_USAGE, file=sys.stderr)
        return 2
    # Both trainers name themselves after sys.argv[0]; the mjlab one also parses
    # sys.argv itself (tyro), as the scripts did.
    saved_argv = sys.argv
    sys.argv = [f"{Path(sys.argv[0]).name} {backend}", *rest]
    try:
        if backend == "sb3":
            from myosuite_ppo import sb3_train

            sb3_train.main(rest)
        else:
            from myosuite_ppo import mjlab_train

            mjlab_train.main()
    finally:
        sys.argv = saved_argv
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
