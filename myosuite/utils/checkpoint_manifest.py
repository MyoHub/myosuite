"""Manifest of a published checkpoint and the contract hash that ties it to an env.

A policy only works on the observations, actions and control step it was trained with. The
*contract* records exactly those; its short hash is stored in ``manifest.json`` next to the
checkpoint and compared with the current env when a downloaded checkpoint is used.

A policy trained on a subject (``make_env(env_id, scales=..., total_mass=...)``) also
records that subject: its scales, total mass and the digest of the compiled model.

A policy trained through an action map (:mod:`myosuite.utils.action_map`) does not command one
action per muscle. Its checkpoint records the map under :data:`ACTION_MAP_FIELD` (in the
checkpoint's ``infos`` and, if written, in ``manifest.json``); :func:`action_map_kind` finds
it, so plain loaders can refuse such checkpoints without importing any method.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import warnings
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

import myosuite

MANIFEST_NAME = "manifest.json"
SCHEMA_VERSION = 2
# Action map a checkpoint needs: ``{"manifest": {"kind": ..., ...}, "env_steps": ...}``.
ACTION_MAP_FIELD = "action_map"
# Checkpoints written before ACTION_MAP_FIELD: ``infos`` key -> kind.
_LEGACY_INFOS_KEYS = {"dynsyn": "dynsyn"}
# Earlier DynSyn-only action term in ``params/env.yaml``: its class and a key only it has.
_LEGACY_ENV_CLASS, _LEGACY_ENV_KEY = "DynSynActionCfg", "start_steps"


class CfgLoader(yaml.SafeLoader):
    """SafeLoader that reads ``!!python/*`` tags (e.g. tuples) as plain data."""


def _construct_plain(loader: yaml.SafeLoader, _suffix: str, node: yaml.Node) -> Any:
    if isinstance(node, yaml.SequenceNode):
        return tuple(loader.construct_sequence(node, deep=True))
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    return loader.construct_scalar(node)


CfgLoader.add_multi_constructor("tag:yaml.org,2002:python/", _construct_plain)


def _shape(space: Any) -> list[int] | dict[str, Any]:
    """Shape of a Box space, or the shapes of a Dict space's entries."""
    if hasattr(space, "spaces"):
        return {k: _shape(v) for k, v in space.spaces.items()}
    return list(space.shape)


def env_contract(env_id: str) -> dict[str, Any]:
    """Describe what a policy sees and does on the CPU env of *env_id*.

    Args:
        env_id: Registered env id.

    Returns:
        ``obs_shape``, ``action_shape``, ``ctrl_dt`` and, where the env has them, the
        observation ``obs_keys``.
    """
    from myosuite import make_env  # noqa: PLC0415

    env = make_env(env_id)
    try:
        return contract_from_env(env)
    finally:
        env.close()


def contract_from_env(env: Any) -> dict[str, Any]:
    """Describe the configured env actually used, including timing overrides."""
    unwrapped = env.unwrapped
    dt = next(
        (getattr(unwrapped, a) for a in ("dt", "_ctrl_dt") if hasattr(unwrapped, a)),
        None,
    )
    contract: dict[str, Any] = {
        "obs_shape": _shape(env.observation_space),
        "action_shape": _shape(env.action_space),
        "ctrl_dt": None if dt is None else round(float(dt), 6),
    }
    if hasattr(unwrapped, "obs_keys"):
        contract["obs_keys"] = list(unwrapped.obs_keys)
    return contract


def subject_record(
    scales: Mapping[str, Any] | str | os.PathLike[str] | None,
    total_mass: float | None,
) -> dict[str, Any] | None:
    """The subject of an env as JSON data, or ``None`` for the nominal body.

    Returns:
        ``scales`` and ``total_mass``. A scale file is recorded by its name and content
        hash, never by its path.
    """
    if scales is None and total_mass is None:
        return None
    from myosuite.core.body_scaling import _plain_scales  # noqa: PLC0415
    from myosuite.utils.deployment_manifest import artifact_record  # noqa: PLC0415

    if isinstance(scales, (str, os.PathLike)):
        record: Any = {"file": Path(scales).name, **artifact_record(scales)}
    else:
        record = None if scales is None else _nan_to_none(_plain_scales(scales))
    return {
        "scales": record,
        "total_mass": None if total_mass is None else float(total_mass),
    }


def _model_digest(env: Any) -> dict[str, str]:
    """Hash of the env's compiled model without file paths, and what it depends on."""
    from myosuite.utils.deployment_manifest import model_identity  # noqa: PLC0415

    identity = model_identity(env.unwrapped.model)
    return {
        "model_digest": identity["physical_sha256"],
        "digest_algorithm": identity["algorithm"],
        "mujoco_version": identity["mujoco_version"],
    }


def _comparable(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Whether two digests come from the same algorithm and MuJoCo version."""
    return all(a.get(k) == b.get(k) for k in ("digest_algorithm", "mujoco_version"))


def _same_scales(a: Any, b: Any) -> bool:
    """Whether two recorded ``scales`` agree; files are compared by content."""
    if isinstance(a, dict) and isinstance(b, dict) and "sha256" in a and "sha256" in b:
        return a["sha256"] == b["sha256"]
    return a == b


def _env_digest(
    env_id: str,
    scales: Mapping[str, Any] | str | os.PathLike[str] | None = None,
    total_mass: float | None = None,
) -> dict[str, str]:
    """:func:`_model_digest` of a newly built env (the mjlab twin has the same model)."""
    from myosuite import make_env  # noqa: PLC0415

    subject = {"scales": scales, "total_mass": total_mass}
    env = make_env(env_id, **{k: v for k, v in subject.items() if v is not None})
    try:
        return _model_digest(env)
    finally:
        env.close()


def is_model_of(env_id: str, model: Mapping[str, Any]) -> bool:
    """Whether a new env of MyoSuite's *env_id* compiles to exactly *model* here.

    A wrapper, a task argument, a reset or an edit can give an env another model. *model* is
    a :func:`~myosuite.utils.deployment_manifest.model_identity`.
    """
    if env_id not in myosuite.myosuite_env_suite:
        return False
    try:
        digest = _env_digest(env_id)["model_digest"]
    except Exception as err:  # A file or an optional package is missing.
        warnings.warn(
            f"Cannot build {env_id} to compare its model: {err}", stacklevel=2
        )
        return False
    return digest == model.get("physical_sha256")


def _nan_to_none(value: Any) -> Any:
    """Missing measured points as ``null``: NaN is not valid JSON."""
    if isinstance(value, dict):
        return {k: _nan_to_none(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_nan_to_none(v) for v in value]
    return None if value != value else value


def _body(subject: dict[str, Any] | None) -> str:
    """A subject for messages: its model digest, or the nominal body."""
    if subject is None:
        return "the nominal body"
    return f"the subject with model digest {str(subject.get('model_digest'))[:12]}"


def contract_hash(contract: dict[str, Any]) -> str:
    """Return a 12-character hash of a contract (stable across runs and platforms)."""
    canonical = json.dumps(contract, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def _git_commit() -> str | None:
    """Commit of the MyoSuite checkout, or ``None`` outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(myosuite.__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def write_manifest(
    checkpoint_dir: str | Path,
    env_id: str,
    *,
    contract: dict[str, Any] | None = None,
    success: float | None = None,
    steps: int | None = None,
    note: str | None = None,
    scales: Mapping[str, Any] | str | os.PathLike[str] | None = None,
    total_mass: float | None = None,
    action_map: dict[str, Any] | None = None,
    deployment: dict[str, Any] | None = None,
    env: Any | None = None,
) -> Path:
    """Write ``manifest.json`` into a checkpoint folder.

    Args:
        checkpoint_dir: Folder holding the policies: ``model_*.pt`` or Stable-Baselines3
            ``.zip`` files. The deployment section hashes them and their ``VecNormalize``
            statistics.
        env_id: Registered env id the policy was trained on.
        contract: Contract to record; defaults to the current ``env_contract(env_id)``.
        success: Deterministic success rate in percent, if measured.
        steps: Environment steps the policy was trained for, if known.
        note: Free text (for example how success is scored).
        scales: The ``scales`` the env was built with, if a subject. Without ``env``, an
            env is built for the subject to record its model.
        total_mass: The ``total_mass`` the env was built with, if any.
        action_map: Manifest of the action map the policy acts through, if any.
        deployment: Explicit deployment provenance (actual model/I/O/reference data).
        env: Actual CPU env before its first reset, including configured physical edits. Its own
            subject is recorded; other ``scales`` or ``total_mass`` raise ``ValueError``.
            For the nominal body, passing a contract alone builds no env and records metadata only.

    Returns:
        Path of the written manifest. For envs whose body is built from ``musclemimic_models``
        it also records that release (``musclemimic_models_version``): its physics differ between
        releases while the contract does not, and loaders build the recorded one.
        With a deployment, ``model_from_env_id`` records :func:`is_model_of` for its model. It is
        false for a scaled body.
    """
    from myosuite.utils.checkpoint_utils import find_vec_normalize

    checkpoint_dir = Path(checkpoint_dir)
    sb3_policies = [p for p in checkpoint_dir.glob("*.zip") if p.is_file()]
    policies = [*checkpoint_dir.glob("model_*.pt"), *sb3_policies]
    if env is not None:
        built = getattr(env.unwrapped, "subject", None) or {}
        for name, value in (subject_record(scales, total_mass) or {}).items():
            if value is not None and not _same_scales(value, built.get(name)):
                raise ValueError(
                    f"The env was built with {name}={built.get(name)!r}, not {value!r}."
                )
        subject = {**built, **_model_digest(env)} if built else None
    else:
        subject = subject_record(scales, total_mass)
    if deployment is None and (
        env is not None or contract is None or subject is not None
    ):
        from myosuite import make_env
        from myosuite.utils.deployment_manifest import env_deployment_manifest

        owned_env = env is None
        if owned_env:
            kwargs: dict[str, Any] = {}
            if scales is not None or total_mass is not None:
                kwargs = {"scales": scales, "total_mass": total_mass}
            env = make_env(env_id, **kwargs)
        try:
            if subject is not None:
                subject.update(_model_digest(env))
            if contract is None:
                contract = contract_from_env(env)
            deployment = env_deployment_manifest(
                env,
                artifacts={
                    p.relative_to(checkpoint_dir).as_posix(): p
                    for p in (
                        *policies,
                        *filter(None, map(find_vec_normalize, sb3_policies)),
                        *(checkpoint_dir / "params").rglob("*.yaml"),
                    )
                },
            )
        finally:
            if owned_env:
                env.close()
    if contract is None:
        contract = contract_from_env(env) if env is not None else env_contract(env_id)
    manifest = {
        "schema": SCHEMA_VERSION,
        "env_id": env_id,
        "contract": contract,
        "contract_hash": contract_hash(contract),
        "myosuite_version": myosuite.__version__,
        "myosuite_commit": _git_commit(),
        "created": datetime.now(timezone.utc).date().isoformat(),
        "success_percent": success,
        "train_steps": steps,
        "files": sorted(p.name for p in policies),
        "note": note,
    }
    if action_map is not None:
        manifest[ACTION_MAP_FIELD] = action_map
    if deployment is not None:
        manifest["deployment"] = deployment
        manifest["model_from_env_id"] = subject is None and is_model_of(
            env_id, deployment.get("model") or {}
        )
    from myosuite.integrations.musclemimic.model_versions import (
        MANIFEST_FIELD,
        env_models_version,
    )  # noqa: PLC0415

    models_version = env_models_version(env_id)
    if models_version is not None:
        manifest[MANIFEST_FIELD] = models_version
    if subject is not None:
        if "model_digest" not in subject:
            subject.update(_env_digest(env_id, scales, total_mass))
        manifest["subject"] = subject
    path = checkpoint_dir / MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    if subject is None and not manifest.get("model_from_env_id", True):
        warnings.warn(
            f"A new {env_id} from MyoSuite does not have the recorded model here, so at most "
            "the recorded MuJoCo version and platform accept this policy. This is expected for "
            "an edited env. If the env was reset or another installation recorded the model, "
            "write the manifest from a new env.",
            stacklevel=2,
        )
    return path


def read_manifest(checkpoint_dir: str | Path) -> dict[str, Any] | None:
    """Return the manifest of a checkpoint folder, or ``None`` if it has none."""
    path = Path(checkpoint_dir) / MANIFEST_NAME
    return json.loads(path.read_text()) if path.is_file() else None


def check_contract(
    env_id: str,
    checkpoint_dir: str | Path,
    *,
    scales: Mapping[str, Any] | str | os.PathLike[str] | None = None,
    total_mass: float | None = None,
    env: Any | None = None,
    strict: bool = False,
) -> bool:
    """Warn when a checkpoint's recorded contract or subject differs from the current env.

    Args:
        env_id: Registered env id the checkpoint is about to be used on.
        checkpoint_dir: Folder with the checkpoint and its manifest.
        scales: The ``scales`` of the env the checkpoint is used on, if a subject.
        total_mass: The ``total_mass`` of that env, if any.
        env: The CPU env itself, instead of ``scales`` and ``total_mass``. Needed for a
            subject env with ``features`` that edit the model, which *env_id* alone does
            not show.
        strict: Raise instead of warning when the subjects differ or cannot be compared.

    Returns:
        ``False`` when the subjects (model digests) or the contract hashes differ, or when
        the env or the checkpoint is scaled and the checkpoint was recorded with
        another MuJoCo version. ``True`` otherwise, also when
        the manifest records no contract (as for the MuscleMimic policy) or a nominal env is
        used without a manifest. A checkpoint without a recorded subject counts as nominal. A nominal env with a nominal checkpoint is checked as
        before.

    Raises:
        ValueError: With ``strict``, if the checkpoint's subject differs from the env's
            (including a subject checkpoint on the nominal body, or the reverse), or if
            both ``env`` and ``scales`` or ``total_mass`` are given.
    """
    if env is not None and (scales is not None or total_mass is not None):
        raise ValueError("Pass either env or scales and total_mass, not both.")
    manifest = read_manifest(checkpoint_dir)
    trained = None if manifest is None else manifest.get("subject")
    if env is None:
        subject = subject_record(scales, total_mass)
    else:
        subject = getattr(env.unwrapped, "subject", None)
    if trained is not None or subject is not None:
        digest = (
            _env_digest(env_id, scales, total_mass)
            if env is None
            else _model_digest(env)
        )
        if trained is not None:
            expected = trained
        else:
            # Scales of one give the nominal body, so compare with the trained model.
            recorded = ((manifest or {}).get("deployment") or {}).get("model") or {}
            expected = {
                "model_digest": recorded.get("physical_sha256"),
                "digest_algorithm": recorded.get("algorithm"),
                "mujoco_version": recorded.get("mujoco_version"),
            }
            if expected["model_digest"] is None:
                expected = _env_digest(env_id)
        comparable = _comparable(expected, digest)
        if not comparable or digest["model_digest"] != expected["model_digest"]:
            if subject is not None:
                subject = {**subject, **digest}
            body = _body(trained) if manifest else "no recorded body (nominal assumed)"
            message = (
                f"The checkpoint for {env_id} was trained on {body}, but the "
                f"env is built for {_body(subject)}: the bodies differ, so the policy "
                "may not work."
            )
            if not comparable:
                message = (
                    f"The body of the checkpoint for {env_id} was recorded with MuJoCo "
                    f"{expected.get('mujoco_version')} and cannot be compared on "
                    f"{digest['mujoco_version']}. Check it with the recorded version."
                )
            if strict:
                raise ValueError(message)
            warnings.warn(message, stacklevel=2)
            return False
    if manifest is None or not manifest.get("contract"):
        return True
    current = contract_hash(
        env_contract(env_id) if env is None else contract_from_env(env)
    )
    if current == manifest["contract_hash"]:
        return True
    warnings.warn(
        f"The checkpoint for {env_id} was trained on contract {manifest['contract_hash']} "
        f"(MyoSuite {manifest.get('myosuite_version')}), but the env now has {current}: "
        "observations, actions or control step changed, so the policy may not work. "
        "Retrain it or use the checkpoint release that matches your MyoSuite version.",
        stacklevel=2,
    )
    return False


def env_yaml_action_term(env: dict[str, Any]) -> dict[str, Any] | None:
    """The action-map term of a run's ``params/env.yaml`` (read with :class:`CfgLoader`).

    Returns:
        The term's fields (``action_map``, ``step_offset``, ...; the earlier DynSyn-only
        term: ``groups``, ``start_steps``, ...), or ``None`` if the run used no map.
    """
    for term in (env.get("actions") or {}).values():
        if isinstance(term, dict) and (
            ACTION_MAP_FIELD in term or {_LEGACY_ENV_KEY, "groups"} <= term.keys()
        ):
            return term
    return None


def action_map_kind(infos: dict[str, Any], checkpoint: str | Path) -> str | None:
    """Kind of the action map a checkpoint was trained through, if any.

    Args:
        infos: The checkpoint's ``infos`` (``torch.load(checkpoint)["infos"]``).
        checkpoint: ``model_*.pt`` path; its folder's ``manifest.json`` and the run's
            ``params/env.yaml`` are checked too.

    Returns:
        The kind (e.g. ``"dynsyn"``), or ``None`` for one action per muscle.
    """
    if ACTION_MAP_FIELD in infos:
        return infos[ACTION_MAP_FIELD]["manifest"]["kind"]
    for key, kind in _LEGACY_INFOS_KEYS.items():
        if key in infos:
            return kind
    folder = Path(checkpoint).parent
    manifest = read_manifest(folder)
    if manifest is not None and ACTION_MAP_FIELD in manifest:
        return manifest[ACTION_MAP_FIELD]["kind"]
    env_yaml = folder / "params" / "env.yaml"
    if not env_yaml.is_file():
        return None
    text = env_yaml.read_text(errors="replace")
    if ACTION_MAP_FIELD not in text and _LEGACY_ENV_CLASS not in text:
        return None  # skip parsing the env.yaml of plain runs
    term = env_yaml_action_term(yaml.load(text, Loader=CfgLoader) or {})
    if term is None:
        return None
    return term[ACTION_MAP_FIELD]["kind"] if ACTION_MAP_FIELD in term else "dynsyn"
