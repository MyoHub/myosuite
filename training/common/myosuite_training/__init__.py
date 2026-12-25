# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Shared infrastructure for MyoSuite training methods (#953).

Submodules are imported lazily, so ``import myosuite_training`` needs neither torch nor
mjlab: ``adapters``, ``buffer``, ``overlap``, ``training_state`` and ``artifacts`` need the ``torch``
extra, ``benchmark`` needs the ``rl`` extra for CPU PPO and the ``mjlab`` extra for GPU PPO.
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.1.0"

_EXPORTS = {
    "VecEnvAdapter": "adapters",
    "resolve_device": "adapters",
    "scale_unit_actions": "adapters",
    "EmpiricalNormalization": "buffer",
    "SimpleReplayBuffer": "buffer",
    "bootstrap_discount": "buffer",
    "EVAL_SEED_OFFSET": "evaluation",
    "evaluate_policy_cpu": "evaluation",
    "has_cpu_registration": "evaluation",
    "DeterministicPolicy": "artifacts",
    "check_onnx_export_deps": "artifacts",
    "export_onnx_bundle": "artifacts",
    "write_run_manifests": "artifacts",
    "require_myosuite_apis": "artifacts",
    "OverlappedUpdates": "overlap",
    "use_overlap": "overlap",
    "load_training_state": "training_state",
    "resume_settings": "training_state",
    "optimizer_step": "training_state",
    "save_training_state": "training_state",
    "FOUR_BENCHMARK_TASKS": "benchmark",
    "peak_rss_mb": "benchmark",
    "results_table": "benchmark",
    "run_method_arm": "benchmark",
    "run_ppo_baseline": "benchmark",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f"{__name__}.{module}"), name)
