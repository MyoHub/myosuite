# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Export FastDSAC policies to standalone MyoSuite ONNX checkpoint bundles."""

from __future__ import annotations

import copy
import shutil
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from myosuite.utils.export_onnx import verify_onnx_parity
from myosuite.utils.onnx_checkpoint import bundle_onnx_with_checkpoint
from myosuite_fastdsac.buffer import EmpiricalNormalization
from myosuite_fastdsac.env import scale_unit_actions
from myosuite_fastdsac.networks import DEMActor


class ExportableFastDSACPolicy(nn.Module):
    """Deterministic inference wrapper folding observation normalization and action bounds."""

    action_low: torch.Tensor
    action_high: torch.Tensor

    def __init__(
        self,
        actor: DEMActor,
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


def export_fastdsac_onnx_bundle(
    *,
    actor: DEMActor,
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
    """Export a FastDSAC policy to ``output_path`` and embed ``checkpoint_path`` metadata."""
    wrapper = ExportableFastDSACPolicy(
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
    staging = Path(
        tempfile.mkdtemp(prefix=".fastdsac-onnx-", dir=str(output_path.parent))
    )
    try:
        raw_onnx = staging / "raw.onnx"
        staged_bundle = staging / output_path.name
        torch.onnx.export(
            wrapper,
            torch.zeros(1, obs_dim, dtype=torch.float32),
            str(raw_onnx),
            opset_version=opset,
            input_names=["obs"],
            output_names=["action"],
            dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
            do_constant_folding=True,
            dynamo=False,
        )
        bundle_onnx_with_checkpoint(
            onnx_path=raw_onnx,
            checkpoint_path=checkpoint_path,
            framework="fastdsac",
            metadata=metadata,
            output_path=staged_bundle,
        )
        if verify:
            verify_onnx_parity(wrapper, staged_bundle, obs_dim)
        staged_bundle.replace(output_path)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return output_path.resolve()
