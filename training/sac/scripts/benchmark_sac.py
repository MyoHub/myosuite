#!/usr/bin/env python3
# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Run the SAC arm of the four-task benchmark (see ``run_method_arm``).

Writes ``<out-dir>/<backend>/<env-id>/sac_s<seed>/summary.json``, next to the PPO
reference arm of ``myosuite-training-bench ppo``; ``myosuite-training-bench table
<out-dir>`` aggregates both. Arguments after the harness flags are passed to
``myosuite-sac`` (e.g. ``--num-updates 8``).
"""

from __future__ import annotations

from typing import Any

from myosuite_sac.train import SACConfig, train_sac
from myosuite_training.benchmark import run_method_arm


def _defaults(backend: str, global_steps: int) -> dict[str, Any]:
    """SACConfig fields that differ from its own defaults in the benchmark."""
    return {
        "learning_starts": min(16, max(2, global_steps // 4)),
        "amp": backend == "mjlab",
        "log_every": 0,
    }


def main(argv: list[str] | None = None) -> int:
    """Parse the harness flags and run SAC."""
    return run_method_arm("sac", SACConfig, train_sac, argv, defaults=_defaults)


if __name__ == "__main__":
    raise SystemExit(main())
