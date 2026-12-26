#!/usr/bin/env python3
# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Run the TD3 arm of the four-task benchmark (see ``run_method_arm``).

Writes ``<out-dir>/<backend>/<env-id>/td3_s<seed>/summary.json``, next to the PPO
reference arm of ``myosuite-training-bench ppo``; ``myosuite-training-bench table
<out-dir>`` aggregates both. Arguments after the harness flags are passed to
``myosuite-td3`` (e.g. ``--num-updates 8``).
"""

from __future__ import annotations

from typing import Any

from myosuite_td3.train import TD3Config, train_td3
from myosuite_training.benchmark import run_method_arm


def _defaults(backend: str, global_steps: int) -> dict[str, Any]:
    """TD3Config fields that differ from its own defaults in the benchmark."""
    return {"log_every": max(1, global_steps // 50)}


def main(argv: list[str] | None = None) -> int:
    """Parse the harness flags and run TD3."""
    return run_method_arm("td3", TD3Config, train_td3, argv, defaults=_defaults)


if __name__ == "__main__":
    raise SystemExit(main())
