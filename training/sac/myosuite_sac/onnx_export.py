# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Export MyoSuite SAC policies to standalone ONNX checkpoint bundles."""

from __future__ import annotations

import copy
import shutil
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

try:
    from myosuite.utils.export_onnx import export_policy, verify_onnx_parity
except ImportError as exc:  # pragma: no cover - guards pre-3.2 PyPI installs
    raise ImportError(
        "myosuite-sac ONNX export requires MyoSuite installed from the same checkout (or >=3.2) "
        "with myosuite.utils.export_onnx.export_policy; run `pip install -e .` at the repo root first."
    ) from exc
from myosuite.utils.onnx_checkpoint import bundle_onnx_with_checkpoint
from myosuite_sac.buffer import EmpiricalNormalization
from myosuite_sac.env import scale_unit_actions
from myosuite_sac.networks import SACActor


class ExportableSACPolicy(nn.Module):
    """Deterministic inference wrapper folding observation normalization and action bounds."""

    action_low: torch.Tensor
    action_high: torch.Tensor

    def __init__(
        self,
        actor: SACActor,
        obs_normalizer: EmpiricalNormalization | None,
        action_low: torch.Tensor,
        action_high: torch.Tensor,
    ) -> None:
        super().__init__()
        self.actor = copy.deepcopy(actor).cpu().eval()
        self.obs_normalizer = (
            copy.deepcopy(obs_normalizer).cpu().eval()
            if obs_normalizer is not None
            else None
        )
        self.register_buffer("action_low", action_low.detach().cpu().float())
        self.register_buffer("action_high", action_high.detach().cpu().float())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        norm_obs = (
            self.obs_normalizer(obs, update=False)
            if self.obs_normalizer is not None
            else obs
        )
        unit_act = self.actor.deterministic_action(norm_obs)
        return scale_unit_actions(unit_act, self.action_low, self.action_high)


def export_sac_onnx_bundle(
    *,
    actor: SACActor,
    obs_normalizer: EmpiricalNormalization | None,
    action_low: torch.Tensor,
    action_high: torch.Tensor,
    obs_dim: int,
    act_dim: int,
    checkpoint_path: Path,
    output_path: Path,
    task_id: str,
    global_step: int,
    opset: int = 17,
    verify: bool = True,
) -> Path:
    """Export a SAC policy to ``output_path`` and embed ``checkpoint_path`` metadata."""
    wrapper = ExportableSACPolicy(
        actor=actor,
        obs_normalizer=obs_normalizer,
        action_low=action_low,
        action_high=action_high,
    ).eval()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, Any] = {
        "task_id": task_id,
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "global_step": int(global_step),
    }
    staging = Path(tempfile.mkdtemp(prefix=".sac-onnx-", dir=str(output_path.parent)))
    try:
        raw_onnx = staging / "raw.onnx"
        staged_bundle = staging / output_path.name
        export_policy(
            wrapper,
            obs_dim,
            raw_onnx,
            opset,
            verify=False,
            write_spec=False,
        )
        bundle_onnx_with_checkpoint(
            onnx_path=raw_onnx,
            checkpoint_path=checkpoint_path,
            framework="sac",
            metadata=metadata,
            output_path=staged_bundle,
        )
        if verify:
            verify_onnx_parity(wrapper, staged_bundle, obs_dim)
        staged_bundle.replace(output_path)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return output_path.resolve()
