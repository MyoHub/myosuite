# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Find and load trained-policy checkpoints (mjlab / RSL-RL or Stable-Baselines3)."""

from __future__ import annotations

import pickle
import re
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

Policy = Callable[[np.ndarray], np.ndarray]

# ``env_id: <id>`` line of a run's ``params/env.yaml`` (the task's ``CpuTaskSpec``). The
# dump holds ``!!python/...`` tags, so it is matched as text rather than YAML-loaded.
_ENV_ID_LINE = re.compile(r"^[ \t-]*env_id:[ \t]*['\"]?([^'\"\s]+)", re.MULTILINE)


def mjlab_experiment(env_id: str) -> str | None:
    """Log-directory name of the env's default mjlab training run.

    Args:
        env_id: Registered env id.

    Returns:
        ``experiment_name`` of the mjlab runner config, or ``None`` when mjlab is not
        installed or the env has no mjlab twin.
    """
    try:
        import myosuite.envs.myo.backends.mjlab  # noqa: F401  (registers the twins)
        from mjlab.tasks.registry import load_rl_cfg

        return load_rl_cfg(env_id).experiment_name
    except Exception as err:  # noqa: BLE001  (mjlab missing, or no twin for env_id)
        print(f"No mjlab run lookup for {env_id}: {err}")
        return None


def _run_is_for(run_dir: Path, env_id: str) -> bool:
    """Whether a ``logs/rsl_rl/<experiment>/<run>`` directory was trained on *env_id*.

    Several env ids share one ``experiment_name`` (e.g. all ``myo_elbow_pose`` envs,
    whose Exo members have 7 actuators instead of 6). A run that records no env id in
    its ``params/env.yaml`` (e.g. Table Tennis) is kept.
    """
    params = run_dir / "params" / "env.yaml"
    if not params.is_file():
        return True
    recorded = set(_ENV_ID_LINE.findall(params.read_text(errors="replace")))
    return not recorded or env_id in recorded


def resume_checkpoint(
    experiment_dir: Path,
    env_id: str,
    load_run: str = ".*",
    load_checkpoint: str = "model_.*.pt",
) -> Path:
    """Checkpoint that ``scripts/train_mjlab.py <env_id> --agent.resume`` continues from.

    mjlab's ``get_checkpoint_path`` picks the newest run of the experiment matching
    *load_run*, whatever env id it was trained on. Here only runs trained on *env_id*
    qualify (see :func:`_run_is_for`), unless *load_run* names a run exactly, and runs
    without a checkpoint matching *load_checkpoint* (e.g. a run that crashed before
    its first save) are skipped. The newest checkpoint of the newest such run wins.

    Args:
        experiment_dir: ``logs/rsl_rl/<experiment_name>``.
        env_id: Task being trained.
        load_run: Regex of run directory names (``--agent.load-run``).
        load_checkpoint: Regex of checkpoint file names (``--agent.load-checkpoint``).

    Returns:
        Path of the checkpoint.

    Raises:
        ValueError: No run qualifies.
    """
    from mjlab.utils.os import get_checkpoint_path  # noqa: PLC0415  (optional dep)

    runs = sorted(
        run.name
        for run in (experiment_dir.iterdir() if experiment_dir.is_dir() else ())
        if run.is_dir()
        and run.name != "wandb_checkpoints"  # mjlab's W&B download cache
        and re.match(load_run, run.name)
        and (run.name == load_run or _run_is_for(run, env_id))
        and any(re.match(load_checkpoint, f.name) for f in run.iterdir())
    )
    if not runs:
        raise ValueError(
            f"No run of {env_id} in {experiment_dir} matches {load_run!r} and holds a "
            f"checkpoint matching {load_checkpoint!r} (runs whose params/env.yaml "
            "records another env id are skipped; pass --agent.load-run <run> to pick "
            "one explicitly)."
        )
    return get_checkpoint_path(
        experiment_dir, re.escape(runs[-1]) + "$", load_checkpoint
    )


def default_roots(max_levels: int = 4) -> tuple[Path, ...]:
    """Directories searched for local runs: the working directory and its parents.

    The parents are included up to the MyoSuite checkout (the directory holding
    ``myosuite/`` or ``.git``), so a notebook started in ``tutorials/`` still finds the
    ``logs/`` of the checkout. Outside a checkout (a pip install, Colab) it is the working
    directory only.

    Args:
        max_levels: Most parent levels to look at.

    Returns:
        The working directory first, then its parents.
    """
    cwd = Path.cwd().resolve()
    for level, parent in enumerate(cwd.parents[:max_levels], start=1):
        if (parent / "myosuite").is_dir() or (parent / ".git").exists():
            return (cwd, *cwd.parents[:level])
    return (cwd,)


def _ckpt_step(path: Path) -> int | None:
    """Return numeric step suffix from ``model_<step>.pt``, or ``None`` if non-numeric."""
    suffix = path.stem.split("_")[-1]
    return int(suffix) if suffix.isdigit() else None


# The name and the step of a snapshot: RSL-RL's ``model_<iteration>.pt`` and SB3's
# ``<name>_<steps>_steps.zip`` (``CheckpointCallback``).
_SNAPSHOT_NAMES = {
    ".pt": re.compile(r"(model)_(\d+)"),
    ".zip": re.compile(r"(.+)_(\d+)_steps"),
}


def snapshot_step(path: Path) -> int | None:
    """Training step in a snapshot's name: ``model_400.pt`` (RSL-RL) or
    ``<name>_4000_steps.zip`` (SB3); ``None`` for any other name."""
    rule = _SNAPSHOT_NAMES.get(path.suffix)
    match = rule.fullmatch(path.stem) if rule is not None else None
    return int(match[2]) if match is not None else None


def check_checkpoint(env_id: str, checkpoint: Path) -> None:
    """Warn when *checkpoint* was trained on another body or contract than *env_id* has.

    The contract is read from the CPU env, so a task without one is not compared.
    """
    from myosuite import gym_registry_specs  # noqa: PLC0415
    from myosuite.utils.checkpoint_manifest import check_contract  # noqa: PLC0415

    if env_id in gym_registry_specs():
        check_contract(env_id, checkpoint.parent)


def find_checkpoint(
    env_id: str,
    checkpoint: str | Path | None = None,
    roots: Sequence[Path] | None = None,
    sb3_zip: str | None = None,
) -> Path | None:
    """Locate a trained policy for *env_id*.

    Args:
        env_id: Registered env id.
        checkpoint: Explicit checkpoint (returned as is when given).
        roots: Directories searched (default: :func:`default_roots`) for
            ``logs/rsl_rl/<experiment>/<run>/model_*.pt``
            (newest run and iteration wins; runs whose ``params/env.yaml`` records
            another env id are skipped), then for the repository's default policy
            ``baselines/checkpoints/<env_id>/model_*.pt``, then for *sb3_zip*.
        sb3_zip: Optional file name of a Stable-Baselines3 checkpoint to fall back to.

    Returns:
        Path of the checkpoint, or ``None`` when none was found. When no local baseline
        exists in *roots* either, this downloads it from the Hugging Face baselines repo
        (:func:`myosuite.core.hf_io.download_baseline_checkpoint`) before giving up.
    """
    if checkpoint is not None:
        return Path(checkpoint)
    roots = default_roots() if roots is None else roots
    experiment = mjlab_experiment(env_id)
    for root in roots:
        runs = sorted(
            (
                c
                for c in (root / "logs" / "rsl_rl" / experiment).glob("*/model_*.pt")
                if _ckpt_step(c) is not None and _run_is_for(c.parent, env_id)
            )
            if experiment
            else [],
            key=lambda c: (c.parent.name, _ckpt_step(c) or 0),
        )
        if runs:
            check_checkpoint(env_id, runs[-1])
            return runs[-1]
    for root in roots:
        baseline = sorted(
            (
                c
                for c in (root / "baselines" / "checkpoints" / env_id).glob(
                    "model_*.pt"
                )
                if _ckpt_step(c) is not None
            ),
            key=lambda c: _ckpt_step(c) or 0,
        )
        if baseline:
            check_checkpoint(env_id, baseline[-1])
            return baseline[-1]
    from myosuite.core.hf_io import download_baseline_checkpoint  # noqa: PLC0415

    hf_dir = download_baseline_checkpoint(env_id)
    if hf_dir is not None:
        hf_ckpts = sorted(
            (c for c in hf_dir.glob("model_*.pt") if _ckpt_step(c) is not None),
            key=lambda c: _ckpt_step(c) or 0,
        )
        if hf_ckpts:
            check_checkpoint(env_id, hf_ckpts[-1])
            return hf_ckpts[-1]
    for root in roots:
        if sb3_zip and (root / sb3_zip).is_file():
            return root / sb3_zip
    return None


def load_sb3_model(checkpoint: str | Path, device: str = "cpu") -> Any:
    """Load a Stable-Baselines3 ``.zip`` saved by SAC, TD3 or PPO.

    Args:
        checkpoint: File written by ``model.save()``.
        device: Torch device for the policy.

    Returns:
        The loaded model (the first of SAC, TD3, PPO that loads it).
    """
    from stable_baselines3 import PPO, SAC, TD3

    errors = []
    for cls in (SAC, TD3, PPO):
        try:
            return cls.load(checkpoint, device=device)
        except Exception as err:  # noqa: BLE001 — saved by another algorithm
            errors.append(f"{cls.__name__}: {type(err).__name__}: {err}")
    raise ValueError(
        f"Could not load {checkpoint} as SAC, TD3 or PPO:\n" + "\n".join(errors)
    )


# ``VecNormalize.save()`` files of an SB3 checkpoint, looked up in its directory:
# ``<stem>_vecnormalize.pkl``, then the RL Zoo and earlier MyoSuite names.
_VEC_NORMALIZE_NAMES = (
    "{stem}_vecnormalize.pkl",
    "vecnormalize.pkl",
    "vec_normalize.pkl",
)


def find_vec_normalize(checkpoint: str | Path) -> Path | None:
    """Locate the ``VecNormalize`` statistics saved next to an SB3 checkpoint.

    Args:
        checkpoint: SB3 ``.zip`` checkpoint.

    Returns:
        ``<stem>_vecnormalize.pkl``, ``vecnormalize.pkl`` or ``vec_normalize.pkl``
        in the checkpoint's directory (the first that exists), or ``None``. For a
        ``CheckpointCallback`` snapshot ``<name>_<steps>_steps.zip`` its own
        ``<name>_vecnormalize_<steps>_steps.pkl`` comes first.
    """
    checkpoint = Path(checkpoint)
    names = [name.format(stem=checkpoint.stem) for name in _VEC_NORMALIZE_NAMES]
    snapshot = _SNAPSHOT_NAMES[".zip"].fullmatch(checkpoint.stem)
    if snapshot:
        names.insert(0, f"{snapshot[1]}_vecnormalize_{snapshot[2]}_steps.pkl")
    for name in names:
        candidate = checkpoint.with_name(name)
        if candidate.is_file():
            return candidate
    return None


def load_vec_normalize(path: str | Path) -> Any:
    """Load the ``VecNormalize`` written by its ``save()`` for inference.

    ``VecNormalize.load`` would also need a VecEnv to wrap, but normalizing
    observations does not. The statistics are frozen (``training=False``) and
    rewards are left unnormalized, as for SB3 evaluation.

    Args:
        path: File written by ``VecNormalize.save()`` (a pickle: load trusted files only).

    Returns:
        The ``VecNormalize``; use its ``normalize_obs`` before ``model.predict``.
    """
    with Path(path).open("rb") as f:
        vec_normalize = pickle.load(f)  # the format of VecNormalize.save
    vec_normalize.training = False
    vec_normalize.norm_reward = False
    return vec_normalize


def sb3_policy(model: Any, vec_normalize: Any | None = None) -> Policy:
    """Deterministic ``act(raw_obs)`` of an SB3 model trained behind *vec_normalize*.

    Args:
        model: Loaded SB3 model.
        vec_normalize: Its ``VecNormalize`` (see :func:`load_vec_normalize`), if any.

    Returns:
        ``model.predict(vec_normalize.normalize_obs(obs), deterministic=True)``.
    """

    def act(obs: np.ndarray) -> np.ndarray:
        if vec_normalize is not None:
            obs = vec_normalize.normalize_obs(obs)
        return model.predict(obs, deterministic=True)[0]

    return act


def load_policy(
    env: Any,
    checkpoint: Path | None,
    strict: bool = False,
    *,
    allow_provenance_mismatch: bool = False,
    current_deployment: dict[str, Any] | None = None,
) -> Policy:
    """Return ``act(obs) -> action`` for a checkpoint, driving *env* with raw observations.

    Args:
        env: Gymnasium env the policy will act in (its spaces are used).
        checkpoint: mjlab ``model_*.pt`` or run directory, an SB3 (SAC/TD3/PPO)
            ``.zip``, or ``None``. The ``VecNormalize`` statistics saved next to an
            SB3 checkpoint (:func:`find_vec_normalize`) normalize its observations.
        strict: Raise instead of falling back to a random policy.
        allow_provenance_mismatch: Explicitly override new deployment provenance
            mismatches after review. A present manifest is checked even if strict=False.
            With *strict*, an unrecorded body (see *Raises*) then only warns.
        current_deployment: Actual configured deployment for custom I/O or references.

    Returns:
        A deterministic policy; a random one when there is no usable checkpoint (none
        given, SB3 missing, or an SB3 policy trained on a different observation space).

    Raises:
        FileNotFoundError: *strict* and the checkpoint does not exist.
        ValueError: *strict* and the checkpoint is not an SB3 ``.zip`` or RSL-RL
            ``.pt``/run directory, its spaces do not match *env*, or it records no body
            and *env* is scaled to a subject (a warning without *strict*).
    """

    def random_policy(_obs: np.ndarray) -> np.ndarray:
        return env.action_space.sample()

    if strict:
        if checkpoint is None or not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        if not checkpoint.is_dir() and checkpoint.suffix not in (".zip", ".pt"):
            raise ValueError(
                "Use an SB3 .zip or RSL-RL .pt checkpoint (or run directory)."
            )
    if checkpoint is None:
        print("No checkpoint found; using a random policy.")
        return random_policy
    if not checkpoint.exists():
        print(f"Checkpoint not found ({checkpoint}); using a random policy.")
        return random_policy
    if checkpoint.is_dir():
        step_ckpts = [
            c for c in checkpoint.glob("model_*.pt") if _ckpt_step(c) is not None
        ]
        if step_ckpts:
            checkpoint = max(step_ckpts, key=lambda c: _ckpt_step(c) or 0)
        else:
            any_ckpts = sorted(checkpoint.glob("model_*.pt"))
            if not any_ckpts:
                if strict:
                    raise FileNotFoundError(
                        f"No model_*.pt checkpoints found in {checkpoint}"
                    )
                print(
                    f"No model_*.pt checkpoints found in {checkpoint}; using a random policy."
                )
                return random_policy
            checkpoint = any_ckpts[-1]
    from myosuite.utils.checkpoint_manifest import check_contract
    from myosuite.utils.deployment_manifest import (
        recorded_deployment,
        validate_policy_manifest,
    )

    validate_policy_manifest(
        checkpoint,
        env,
        current=current_deployment,
        allow_mismatch=allow_provenance_mismatch,
    )
    base = getattr(env, "unwrapped", env)
    if (
        getattr(base, "subject", None) is not None
        and recorded_deployment(checkpoint) is None
    ):
        must_match = strict and not allow_provenance_mismatch
        if base.spec is not None:
            # A checkpoint that records no body counts as trained on the nominal one.
            check_contract(base.spec.id, checkpoint.parent, env=env, strict=must_match)
        else:
            message = (
                f"{checkpoint} has no deployment manifest, and the scaled env has no "
                "spec (a copied env loses it), so their bodies cannot be compared. "
                "Load the policy with the env that make_env returned."
            )
            if must_match:
                raise ValueError(message)
            warnings.warn(message, stacklevel=2)
    if checkpoint.suffix == ".zip":  # Stable-Baselines3
        try:
            model = load_sb3_model(checkpoint)
        except ImportError:
            if strict:
                raise
            print("stable-baselines3 is not installed; using a random policy.")
            return random_policy
        if strict and (
            model.observation_space.shape != env.observation_space.shape
            or model.action_space.shape != env.action_space.shape
        ):
            raise ValueError(
                f"{checkpoint} observation/action shapes "
                f"{model.observation_space.shape}/{model.action_space.shape} do not "
                f"match the env's {env.observation_space.shape}/{env.action_space.shape}."
            )
        if model.observation_space.shape != env.observation_space.shape:
            print(
                f"{checkpoint} was trained on another env (obs "
                f"{model.observation_space.shape} vs {env.observation_space.shape}); "
                "using a random policy."
            )
            return random_policy
        stats = find_vec_normalize(checkpoint)
        print(f"SB3 policy: {checkpoint} (VecNormalize: {stats})")
        return sb3_policy(model, load_vec_normalize(stats) if stats else None)
    from myosuite.utils.rslrl_policy import load_rslrl_policy  # mjlab / RSL-RL

    policy = load_rslrl_policy(checkpoint, env.action_space.shape[0])
    print(f"mjlab policy: {checkpoint}")
    return lambda obs: policy.act(np.atleast_2d(obs))[0]  # the policy takes batches
