# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Optimizer step with gradient clipping, and saving/restoring a training run."""

from __future__ import annotations

import dataclasses
import hashlib
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch


def optimizer_step(
    optimizer: torch.optim.Optimizer,
    loss: torch.Tensor,
    *,
    scaler: Any | None = None,
    max_grad_norm: float = 0.0,
    clip_params: Sequence[torch.Tensor] | None = None,
    inputs: Sequence[torch.Tensor] | None = None,
) -> None:
    """Zero the gradients, back-propagate ``loss`` and step ``optimizer``.

    Args:
        optimizer: Optimizer to step.
        loss: Scalar loss.
        scaler: ``GradScaler``; used only when enabled (float16).
        max_grad_norm: Largest global gradient norm (``0``: no clipping).
        clip_params: Parameters whose norm is clipped (default: all of the optimizer's).
        inputs: Passed to ``backward``, to leave other gradients untouched.
    """
    scaled = scaler is not None and scaler.is_enabled()
    optimizer.zero_grad(set_to_none=True)
    (scaler.scale(loss) if scaled else loss).backward(
        inputs=None if inputs is None else list(inputs)
    )
    if max_grad_norm > 0.0:
        if scaled:
            scaler.unscale_(optimizer)
        if clip_params is None:
            clip_params = [p for g in optimizer.param_groups for p in g["params"]]
        # No host synchronisation, so this also runs inside a CUDA graph.
        torch.nn.utils.clip_grad_norm_(clip_params, max_grad_norm)
    if scaled:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()


#: Config fields a resumed run may change; all others shape the learning.
RESUME_FREE_FIELDS = frozenset(
    {
        "run_dir",
        "resume",
        "device",
        "cpu_vec_mode",
        "compile",
        "overlap",
        "max_global_steps",
        "max_wall_minutes",
        "checkpoint_every",
        "eval_every",
        "eval_episodes",
        "eval_mimic_clips",
        "log_every",
        "export_onnx",
    }
)


def resume_settings(method: str, cfg: Any) -> dict[str, Any]:
    """Settings of a run that its resumed continuation must share.

    ``Path`` fields are recorded by the hash of the file, other fields by their value.

    Args:
        method: Training method, e.g. ``"sac"``.
        cfg: Dataclass configuration of the run.
    """
    settings: dict[str, Any] = {"method": method}
    for field in dataclasses.fields(cfg):
        if field.name in RESUME_FREE_FIELDS:
            continue
        value = getattr(cfg, field.name)
        if isinstance(value, Path):
            value = hashlib.sha256(value.read_bytes()).hexdigest()
        settings[field.name] = value
    return settings


def save_training_state(
    path: Path,
    *,
    run: Mapping[str, Any],
    components: Mapping[str, Any],
    counters: Mapping[str, Any],
    generators: Mapping[str, torch.Generator] | None = None,
) -> None:
    """Write everything needed to continue a run, except the replay buffer.

    The buffer is left out because of its size; a resumed run refills it first. The
    file is replaced atomically, so a run stopped while writing keeps the previous one.

    Args:
        path: Destination file.
        run: Settings a resumed run must share (see :func:`resume_settings`).
        components: Objects with ``state_dict`` (modules, optimizers, scaler) or tensors.
        counters: Plain values such as ``global_step`` and ``updates``.
        generators: Named ``torch.Generator`` objects.
    """
    state = {
        "run": dict(run),
        "components": {
            name: obj.detach().clone() if torch.is_tensor(obj) else obj.state_dict()
            for name, obj in components.items()
        },
        "counters": dict(counters),
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "generators": {k: g.get_state() for k, g in (generators or {}).items()},
        },
    }
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp")
    torch.save(state, tmp)
    tmp.replace(path)


#: Files a trainer writes into its run folder, besides ``summary.json``.
RUN_OUTPUTS = (
    "training_state.pt",
    "model_final.pt",
    "model_final.onnx",
    "model_final.onnx.manifest.json",
    "manifest.json",
    "config.json",
)


def resume_run_dir(resume: Path) -> Path:
    """Run folder of a ``--resume`` value (the folder itself or its state file)."""
    resume = Path(resume)
    return resume if resume.is_dir() else resume.parent


def remove_stale_outputs(run_dir: Path, resume: Path | None) -> None:
    """Remove :data:`RUN_OUTPUTS` of an earlier run; call after a resume state loaded.

    Args:
        run_dir: Folder the run writes into.
        resume: ``--resume`` value; its own folder is left untouched.
    """
    if resume is not None and resume_run_dir(resume).resolve() == run_dir.resolve():
        return
    for name in RUN_OUTPUTS:
        (run_dir / name).unlink(missing_ok=True)


def load_training_state(
    path: Path,
    *,
    run: Mapping[str, Any],
    components: Mapping[str, Any],
    generators: Mapping[str, torch.Generator] | None = None,
) -> dict[str, Any]:
    """Restore ``components`` and random states written by :func:`save_training_state`.

    Args:
        path: Training state file, or a run folder holding ``training_state.pt``.
        run: Settings of the resuming run; must equal the saved ones.
        components: The same names as saved; restored in place.
        generators: Named generators to restore.

    Returns:
        The saved counters.

    Raises:
        ValueError: If the settings or component names differ.
    """
    path = Path(path)
    if path.is_dir():
        path = path / "training_state.pt"
    # Holds optimizer and RNG states of a run you wrote yourself: full unpickling.
    state = torch.load(path, map_location="cpu", weights_only=False)
    saved_run = state["run"]
    changed = [
        f"{k}: {saved_run.get(k)!r} -> {run.get(k)!r}"
        for k in sorted({*saved_run, *run})
        if saved_run.get(k) != run.get(k)
    ]
    if changed:
        raise ValueError(f"{path} cannot be resumed with other settings: {changed}")
    if set(state["components"]) != set(components):
        raise ValueError(
            f"{path} holds {sorted(state['components'])}, the run {sorted(components)}."
        )
    for name, obj in components.items():
        saved = state["components"][name]
        if torch.is_tensor(obj):
            with torch.no_grad():
                obj.copy_(saved)
        else:
            obj.load_state_dict(saved)
    rng = state["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] and torch.cuda.is_available():
        # The resuming machine may have fewer GPUs.
        for i, cuda_state in enumerate(rng["cuda"][: torch.cuda.device_count()]):
            torch.cuda.set_rng_state(cuda_state, i)
    for name, generator in (generators or {}).items():
        if name in rng["generators"]:
            generator.set_state(rng["generators"][name])
    return state["counters"]
