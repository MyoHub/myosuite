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

import functools
import hashlib
import inspect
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


def env_contract(
    env_id: str, env_kwargs: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Describe what a policy sees and does on the CPU env of *env_id*.

    Args:
        env_id: Registered env id.
        env_kwargs: Constructor kwargs the env is built with, such as
            ``{"action_transform": "buchanan"}``.

    Returns:
        ``obs_shape``, ``action_shape``, ``ctrl_dt`` and, where the env has them, the
        observation ``obs_keys``.
    """
    from myosuite import make_env  # noqa: PLC0415

    env = make_env(env_id, **dict(env_kwargs or {}))
    try:
        return contract_from_env(env)
    finally:
        env.close()


def describe_action_transform(transform: Any) -> dict[str, Any]:
    """JSON-serialisable, stable description of an action transform.

    ``"buchanan"``, ``buchanan_excitation`` and ``partial(buchanan_excitation,
    shape_A=-2.0)`` give the same description: the registry name (else
    ``module:qualname``) and the effective keyword arguments.

    Raises:
        ValueError: If the transform cannot be recorded: a lambda, a local function,
            a method bound to an
            instance, a partial with positional arguments, or arguments that are not JSON.
    """
    from myosuite.terms.base_action import (  # noqa: PLC0415
        ACTION_TRANSFORMS,
        resolve_action_transform,
    )

    fn = resolve_action_transform(transform)
    keywords: dict[str, Any] = {}
    if isinstance(fn, functools.partial):
        if fn.args:
            raise ValueError(
                "An action transform with positional arguments cannot be recorded "
                "in a contract; pass them as keywords."
            )
        fn, keywords = fn.func, dict(fn.keywords)
    name = next((n for n, f in ACTION_TRANSFORMS.items() if f is fn), None)
    if name is None:
        if inspect.ismethod(fn) and not isinstance(fn.__self__, type):
            raise ValueError(
                f"{fn!r} is bound to an instance whose state a contract cannot "
                "record: use a module-level function or functools.partial."
            )
        module, qualname = (
            getattr(fn, "__module__", None),
            getattr(fn, "__qualname__", ""),
        )
        if inspect.ismethod(fn):
            # A class method can depend on the class it is called on, not only on the one defining it.
            module = fn.__self__.__module__
            qualname = f"{fn.__self__.__qualname__}.{fn.__name__}"
        if not module or "<" in qualname:
            raise ValueError(
                f"{fn!r} cannot be recorded in a contract: use a module-level "
                "function (a lambda or local function has no stable name)."
            )
        name = f"{module}:{qualname}"
    # Parameters after (action, xp) with their effective values.
    params = list(inspect.signature(fn).parameters.values())[2:]
    effective = {
        p.name: keywords.pop(p.name, p.default)
        for p in params
        if p.default is not inspect.Parameter.empty or p.name in keywords
    }
    description = {"transform": name, **effective, **keywords}
    try:
        json.dumps(description)
    except TypeError as e:
        raise ValueError(f"Action transform arguments are not JSON: {e}") from e
    return description


def action_mapping_of(unwrapped: Any) -> dict[str, Any] | None:
    """The action transform of *unwrapped* if it differs from the env's default.

    ``None`` for the default transform, so contract hashes and manifests of
    existing checkpoints stay unchanged.
    """
    transform = getattr(unwrapped, "action_transform", None)
    if transform is None or not getattr(unwrapped, "normalize_act", False):
        return None
    description = describe_action_transform(transform)
    if description == describe_action_transform(type(unwrapped).action_transform):
        return None
    return description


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
    action_mapping = action_mapping_of(unwrapped)
    if action_mapping is not None:
        contract["action_mapping"] = action_mapping
    return contract


def _subject(
    env_id: str,
    scales: Mapping[str, Any] | str | os.PathLike[str] | None,
    total_mass: float | None,
    *,
    model: Any | None = None,
) -> dict[str, Any] | None:
    """The subject an env of *env_id* is built for, or ``None`` for the nominal body.

    Returns:
        ``scales`` (as JSON data), ``total_mass`` and ``model_digest``, a hash of the
        CPU env's compiled model without file paths (the mjlab twin builds the same
        model).
    """
    if scales is None and total_mass is None:
        return None
    from myosuite.core.body_scaling import _model_digest, _plain_scales  # noqa: PLC0415

    if model is not None:
        digest = _model_digest(model)
    else:
        from myosuite import make_env  # noqa: PLC0415

        env = make_env(env_id, scales=scales, total_mass=total_mass)
        try:
            digest = _model_digest(env.unwrapped.model)
        finally:
            env.close()
    return {
        "scales": None if scales is None else _plain_scales(scales),
        "total_mass": total_mass,
        "model_digest": digest,
    }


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
        checkpoint_dir: Folder holding the ``model_*.pt`` files.
        env_id: Registered env id the policy was trained on.
        contract: Contract to record; defaults to the current ``env_contract(env_id)``.
        success: Deterministic success rate in percent, if measured.
        steps: Environment steps the policy was trained for, if known.
        note: Free text (for example how success is scored).
        scales: The ``scales`` the env was built with, if a subject.
        total_mass: The ``total_mass`` the env was built with, if any.
        action_map: Manifest of the action map the policy acts through, if any.
        deployment: Explicit deployment provenance (actual model/I/O/reference data).
        env: Actual CPU env, including configured physical edits. When no explicit
            contract is supplied, an env for the supplied subject is constructed. Passing
            a contract alone preserves the inexpensive legacy metadata-only path.

    Returns:
        Path of the written manifest. For envs whose body is built from ``musclemimic_models``
        it also records that release (``musclemimic_models_version``): its physics differ between
        releases while the contract does not, and loaders build the recorded one.
    """
    checkpoint_dir = Path(checkpoint_dir)
    subject: dict[str, Any] | None = None
    subject_computed = False
    if deployment is None and (env is not None or contract is None):
        from myosuite import make_env
        from myosuite.utils.deployment_manifest import env_deployment_manifest

        owned_env = env is None
        if owned_env:
            kwargs: dict[str, Any] = {}
            if scales is not None or total_mass is not None:
                kwargs = {"scales": scales, "total_mass": total_mass}
            env = make_env(env_id, **kwargs)
        try:
            if contract is None:
                contract = contract_from_env(env)
            deployment = env_deployment_manifest(
                env,
                artifacts={
                    p.relative_to(checkpoint_dir).as_posix(): p
                    for p in (
                        *checkpoint_dir.glob("model_*.pt"),
                        *(checkpoint_dir / "params").rglob("*.yaml"),
                    )
                },
            )
            if owned_env:
                subject = _subject(
                    env_id, scales, total_mass, model=env.unwrapped.model
                )
                subject_computed = True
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
        "files": sorted(p.name for p in checkpoint_dir.glob("model_*.pt")),
        "note": note,
    }
    if action_map is not None:
        manifest[ACTION_MAP_FIELD] = action_map
    if deployment is not None:
        manifest["deployment"] = deployment
    from myosuite.integrations.musclemimic.model_versions import (
        MANIFEST_FIELD,
        env_models_version,
    )  # noqa: PLC0415

    models_version = env_models_version(env_id)
    if models_version is not None:
        manifest[MANIFEST_FIELD] = models_version
    if not subject_computed:
        subject = _subject(env_id, scales, total_mass)
    if subject is not None:
        manifest["subject"] = subject
    path = checkpoint_dir / MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2) + "\n")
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
    env_kwargs: Mapping[str, Any] | None = None,
    strict: bool = False,
) -> bool:
    """Warn when a checkpoint's recorded contract or subject differs from the current env.

    Args:
        env_id: Registered env id the checkpoint is about to be used on.
        checkpoint_dir: Folder with the checkpoint and its manifest.
        scales: The ``scales`` of the env the checkpoint is used on, if a subject.
        total_mass: The ``total_mass`` of that env, if any.
        env_kwargs: Constructor kwargs of that env that change its contract, such as
            ``action_transform="buchanan"`` for a checkpoint trained with that transform.
            A checkpoint with a recorded ``action_mapping`` is only matched by an env
            built with it.
        strict: Raise instead of warning when the subjects differ.

    Returns:
        ``False`` when the subjects (model digests) or the contract hashes differ, ``True``
        otherwise (also when the folder has no manifest, or the manifest records no contract,
        as for the MuscleMimic policy). A nominal env with a nominal checkpoint is checked as
        before.

    Raises:
        ValueError: With ``strict``, if the checkpoint's subject differs from the env's
            (including a subject checkpoint on the nominal body, or the reverse).
    """
    manifest = read_manifest(checkpoint_dir)
    trained = None if manifest is None else manifest.get("subject")
    subject = _subject(env_id, scales, total_mass)
    if (trained is None) != (subject is None) or (
        subject is not None and trained.get("model_digest") != subject["model_digest"]
    ):
        message = (
            f"The checkpoint for {env_id} was trained on {_body(trained)}, but the env "
            f"is built for {_body(subject)}: the bodies differ, so the policy may not work."
        )
        if strict:
            raise ValueError(message)
        warnings.warn(message, stacklevel=2)
        return False
    if manifest is None or not manifest.get("contract"):
        return True
    current_contract = (
        env_contract(env_id, env_kwargs) if env_kwargs else env_contract(env_id)
    )
    current = contract_hash(current_contract)
    if current == manifest["contract_hash"]:
        return True
    warnings.warn(
        f"The checkpoint for {env_id} was trained on contract {manifest['contract_hash']} "
        f"(MyoSuite {manifest.get('myosuite_version')}), but the env now has {current}: "
        "observations, actions or control step changed, so the policy may not work. "
        f"(action transform: checkpoint {manifest['contract'].get('action_mapping') or 'default'}, "
        f"env {current_contract.get('action_mapping') or 'default'}). "
        "Retrain it, pass the matching env_kwargs, or use the checkpoint release that "
        "matches your MyoSuite version.",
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
