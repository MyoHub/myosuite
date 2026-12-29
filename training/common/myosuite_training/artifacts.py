# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""ONNX policy bundles and run manifests for policies with a deterministic actor.

Methods export a format MyoSuite already loads, so playback never imports a training
package.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib
import importlib.util
import inspect
import json
import os
import shutil
import tempfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import torch
import torch.nn as nn

from myosuite_training.adapters import scale_unit_actions
from myosuite_training.buffer import EmpiricalNormalization


class DeterministicPolicy(nn.Module):
    """Inference module ``obs -> env action`` for export.

    Folds a frozen observation normalizer, a deterministic actor producing ``[-1, 1]``
    actions, and the environment's action bounds into one module.

    Args:
        actor: Module mapping normalized observations to ``[-1, 1]`` actions.
        obs_normalizer: Normalizer used during training, or ``None``.
        action_low: Lower environment action bounds.
        action_high: Upper environment action bounds.
    """

    action_low: torch.Tensor
    action_high: torch.Tensor

    def __init__(
        self,
        actor: nn.Module,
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
        """Map raw observations ``(batch, obs_dim)`` to environment actions."""
        norm_obs = (
            self.obs_normalizer(obs, update=False)
            if self.obs_normalizer is not None
            else obs
        )
        return scale_unit_actions(
            self.actor(norm_obs), self.action_low, self.action_high
        )


#: MyoSuite APIs this package calls after training; checked before a run starts.
REQUIRED_MYOSUITE_APIS: dict[str, tuple[str, ...]] = {
    "myosuite.utils.export_onnx": ("export_policy", "verify_onnx_parity"),
    "myosuite.utils.onnx_checkpoint": ("bundle_onnx_with_checkpoint",),
    "myosuite.utils.checkpoint_manifest": ("write_manifest",),
    "myosuite.utils.deployment_manifest": (
        "env_deployment_manifest",
        "write_deployment_manifest",
    ),
    "myosuite.utils.policy_utils": ("score_policy",),
    # Added with the None that score_policy returns for envs without a success flag (#1137).
    "myosuite.utils.sb3_sweep": ("has_solved_flag", "solved_from_info"),
    "myosuite.utils.onnxruntime_utils": ("require_onnxruntime",),
    "myosuite.envs.myo.tasks.mimic.tracking.metrics": ("evaluate",),
}


def require_myosuite_apis(rsl_rl: bool = False) -> None:
    """Fail before training when the installed MyoSuite lacks the APIs used after it.

    Args:
        rsl_rl: Also check the RSL-RL policy loader (needs ``rsl-rl-lib``).

    Raises:
        ImportError: Naming the missing modules or functions.
    """
    required = dict(REQUIRED_MYOSUITE_APIS)
    if rsl_rl:
        required["myosuite.utils.rslrl_policy"] = ("load_rslrl_policy",)
    missing: list[str] = []
    for module_name, names in required.items():
        try:
            module = importlib.import_module(module_name)
        except ImportError as e:
            if e.name and e.name.split(".")[0] != "myosuite":
                raise  # a missing dependency, not an old MyoSuite
            missing.append(module_name)
            continue
        missing += [f"{module_name}.{n}" for n in names if not hasattr(module, n)]
        if module_name == "myosuite.utils.checkpoint_manifest" and hasattr(
            module, "write_manifest"
        ):
            if "env" not in inspect.signature(module.write_manifest).parameters:
                missing.append(f"{module_name}.write_manifest(env=...)")
    if missing:
        raise ImportError(
            "This MyoSuite is too old for myosuite-training; install MyoSuite from the "
            f"same commit as training/common. Missing: {', '.join(missing)}"
        )


def check_onnx_export_deps(install_hint: str) -> None:
    """Fail early when ``onnx`` or ``onnxruntime`` is missing.

    Args:
        install_hint: Install command shown in the error, e.g. ``pip install 'myosuite-<method>[onnx]'``.

    Raises:
        ImportError: If ``onnx`` or ``onnxruntime`` cannot be imported.
    """
    from myosuite.utils.onnxruntime_utils import require_onnxruntime

    if importlib.util.find_spec("onnx") is None:
        raise ImportError(
            "ONNX export requires `onnx` and `onnxruntime`. "
            f"Install them with `{install_hint}` or pass `--no-export-onnx`."
        )
    require_onnxruntime()


def export_onnx_bundle(
    *,
    policy: DeterministicPolicy,
    obs_dim: int,
    act_dim: int,
    checkpoint_path: Path,
    output_path: Path,
    framework: str,
    task_id: str,
    global_step: int,
    opset: int = 17,
    verify: bool = True,
) -> Path:
    """Export ``policy`` to ONNX and embed the native checkpoint in the file.

    The bundle is staged next to ``output_path`` and moved into place only after the
    optional parity check passed.

    Args:
        policy: Inference module to export.
        obs_dim: Observation dimension.
        act_dim: Action dimension.
        checkpoint_path: Native ``.pt`` checkpoint to embed.
        output_path: Destination ``.onnx`` path.
        framework: Training stack identifier recorded in the bundle, e.g. ``"sac"``.
        task_id: Environment id recorded in the bundle metadata.
        global_step: Training step recorded in the bundle metadata.
        opset: ONNX opset version.
        verify: Check ONNX Runtime outputs against ``policy``.

    Returns:
        Resolved path of the written bundle.
    """
    from myosuite.utils.export_onnx import export_policy, verify_onnx_parity
    from myosuite.utils.onnx_checkpoint import bundle_onnx_with_checkpoint

    policy = policy.eval()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, Any] = {
        "task_id": task_id,
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "global_step": int(global_step),
    }
    staging = Path(
        tempfile.mkdtemp(prefix=f".{framework}-onnx-", dir=str(output_path.parent))
    )
    try:
        raw_onnx = staging / "raw.onnx"
        staged_bundle = staging / output_path.name
        export_policy(policy, obs_dim, raw_onnx, opset, verify=False)
        bundle_onnx_with_checkpoint(
            onnx_path=raw_onnx,
            checkpoint_path=checkpoint_path,
            framework=framework,
            metadata=metadata,
            output_path=staged_bundle,
        )
        if verify:
            verify_onnx_parity(policy, staged_bundle, obs_dim)
        staged_bundle.replace(output_path)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return output_path.resolve()


def _type_name(value: Any) -> str:
    """Stand-in for a value JSON cannot hold; its ``str`` may contain a local path."""
    return type(value).__name__


def _without_folders(value: Any) -> Any:
    """``value`` as JSON data, with every local file path in it reduced to the file name."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = dataclasses.asdict(value)
    if isinstance(value, dict):
        return {k: _without_folders(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_without_folders(v) for v in value]
    if isinstance(value, os.PathLike):
        return Path(value).name
    if isinstance(value, str) and (
        value.startswith("~")
        or PurePosixPath(value).is_absolute()
        or PureWindowsPath(value).is_absolute()
        or (Path(value).name != value and os.path.exists(value))
    ):
        return PureWindowsPath(value).name  # splits at both kinds of slashes
    return value


def write_run_manifests(
    run_dir: Path,
    env_id: str,
    *,
    obs_dim: int,
    act_dim: int,
    env_steps: int,
    success_pct: float | None,
    onnx_path: Path | None,
    has_cpu_env: bool,
    step_dt: float | None = None,
    task_kwargs: dict[str, Any] | None = None,
) -> Path:
    """Write ``manifest.json`` (and the ONNX deployment manifest) for a finished run.

    With a CPU registration, the CPU environment's contract is recorded and must match
    the trained shapes. Without one (``mjlab``-only tasks), the trained shapes and
    ``step_dt`` are recorded instead.

    Args:
        run_dir: Run folder holding the checkpoint.
        env_id: Environment id the policy was trained on.
        obs_dim: Trained observation dimension.
        act_dim: Trained action dimension.
        env_steps: Environment steps of the run.
        success_pct: Deterministic success rate in percent, if measured.
        onnx_path: Exported ONNX bundle, if any.
        has_cpu_env: Whether ``env_id`` has a CPU Gymnasium registration.
        step_dt: Control period of the ``mjlab`` env, used without a CPU registration.
        task_kwargs: Task arguments the policy was trained with; the CPU contract is
            read from the environment built with them, and the manifest's note names them
            (file paths by their name only; body scaling is recorded by the manifest itself).

    Returns:
        Path of the written ``manifest.json``.

    Raises:
        ValueError: If the trained shapes differ from the CPU contract.
    """
    from myosuite.utils.checkpoint_manifest import write_manifest

    # The body (scales, total_mass) is recorded by write_manifest, without file paths.
    noted = {
        k: v
        for k, v in (task_kwargs or {}).items()
        if k not in ("scales", "total_mass")
    }
    note = (
        f"Trained with task arguments {json.dumps(_without_folders(noted), default=_type_name)}."
        if noted
        else None
    )
    if not has_cpu_env:
        return write_manifest(
            run_dir,
            env_id,
            steps=env_steps,
            success=success_pct,
            note=note,
            contract={
                "obs_shape": [obs_dim],
                "action_shape": [act_dim],
                "ctrl_dt": None if step_dt is None else round(float(step_dt), 6),
            },
        )

    from myosuite import make_env
    from myosuite.core.config import EnvConfig
    from myosuite.utils.deployment_manifest import (
        env_deployment_manifest,
        write_deployment_manifest,
    )

    kwargs = dict(task_kwargs or {})
    manifest_env = make_env(EnvConfig(env_id=env_id, task_kwargs=kwargs))
    try:
        cpu_obs_shape = tuple(manifest_env.observation_space.shape or ())
        cpu_act_shape = tuple(manifest_env.action_space.shape or ())
        if cpu_obs_shape != (obs_dim,) or cpu_act_shape != (act_dim,):
            raise ValueError(
                f"CPU/mjlab contract mismatch for {env_id!r}: trained "
                f"({obs_dim}, {act_dim}) vs CPU {cpu_obs_shape}/{cpu_act_shape}"
            )
        manifest_path = write_manifest(
            run_dir,
            env_id,
            steps=env_steps,
            success=success_pct,
            note=note,
            env=manifest_env,
        )
        if onnx_path is not None:
            write_deployment_manifest(
                onnx_path,
                env_deployment_manifest(
                    manifest_env, artifacts={onnx_path.name: onnx_path}
                ),
            )
    finally:
        manifest_env.close()
    return manifest_path
