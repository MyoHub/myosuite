# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Model sources: the installed packages MyoSuite's models come from.

A Python process imports one version of a package per import name. To use models
from two versions of the model package side by side, the model package ships the
second version under its own import name; MyoSuite registers it here as a source
and registers each env id against one source (see ``registry.register_env``).
The default source is ``myo_sim``.

A source provides its bodies through ``load_spec(name)``, as ``myo_sim`` does. Files of a
source are never read: what its composer adds to a body would be missing.

Example:
    >>> register_model_source(
    ...     ModelSource("other_models", "other_models", "other-models", ">=1,<2")
    ... )
    >>> model_source_available("other_models")
    False
"""

from __future__ import annotations

import functools
import importlib
import importlib.metadata
import importlib.util
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING, Any

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion

if TYPE_CHECKING:
    import mujoco

DEFAULT_MODEL_SOURCE = "myo_sim"

# Source the bodies of the current recipe come from, and the bodies it took.
_ACTIVE: ContextVar[tuple[str, list[str]]] = ContextVar("model_source")


@dataclass(frozen=True)
class ModelSource:
    """An installed package that provides models.

    Attributes:
        name: Name env registrations refer to.
        import_name: Top-level import name of the package.
        distribution: Installed distribution name, read for the version check.
        version_spec: PEP 440 specifier the installed version must satisfy
            (pre-releases included); empty accepts any version.
        required: A MyoSuite dependency (only the default source): its envs are
            always registered, and a missing package fails when an env is built.
    """

    name: str
    import_name: str
    distribution: str
    version_spec: str = ""
    required: bool = False


_SOURCES: dict[str, ModelSource] = {
    DEFAULT_MODEL_SOURCE: ModelSource(
        DEFAULT_MODEL_SOURCE, "myo_sim", "myo-sim", required=True
    ),
}


def register_model_source(source: ModelSource) -> None:
    """Register *source*; registering an identical source again is a no-op.

    Args:
        source: The source to register.

    Raises:
        ValueError: If *source.name* is registered with another definition or has a
            colon, another source has the same import name, the import name is dotted,
            the version spec is invalid, or the source is marked required (only the
            default source is).
    """
    existing = _SOURCES.get(source.name)
    if existing == source:
        return
    if existing is not None:
        raise ValueError(f"Model source {source.name!r} is already registered.")
    if ":" in source.name:
        raise ValueError(f"A model source name has no colon: {source.name!r}.")
    if source.required:
        raise ValueError("Only the default model source is required.")
    if not source.import_name.isidentifier():
        raise ValueError(f"{source.import_name!r} is not a top-level import name.")
    try:
        SpecifierSet(source.version_spec)
    except InvalidSpecifier as e:
        raise ValueError(f"Model source {source.name!r}: {e}") from None
    for other in _SOURCES.values():
        if other.import_name == source.import_name:
            raise ValueError(
                f"Model sources {other.name!r} and {source.name!r} share the import "
                f"name {source.import_name!r}; each version needs its own import name."
            )
    _SOURCES[source.name] = source
    model_source_unavailable_reason.cache_clear()


def get_model_source(name: str) -> ModelSource:
    """Return the registered source *name*.

    Raises:
        KeyError: If no source of that name is registered.
    """
    try:
        return _SOURCES[name]
    except KeyError:
        raise KeyError(
            f"Unknown model source {name!r}; registered: {sorted(_SOURCES)}"
        ) from None


def _is_installed(source: ModelSource) -> bool:
    """Whether *source* is a regular package (not a bare directory), without importing it."""
    spec = importlib.util.find_spec(source.import_name)
    return (
        spec is not None
        and spec.origin is not None
        and bool(spec.submodule_search_locations)
    )


@functools.cache
def model_source_unavailable_reason(name: str) -> str | None:
    """Why source *name* cannot be used, or ``None`` if it is installed and matches.

    Checks the installed package and version without importing the package.
    """
    source = get_model_source(name)
    if not _is_installed(source):
        return f"package {source.import_name!r} is not installed"
    if not source.version_spec:
        return None
    try:
        version = importlib.metadata.version(source.distribution)
    except importlib.metadata.PackageNotFoundError:
        return f"distribution {source.distribution!r} is not installed"
    try:
        matches = SpecifierSet(source.version_spec).contains(version, prereleases=True)
    except InvalidVersion:
        matches = False
    if not matches:
        return (
            f"{source.distribution} {version} does not satisfy {source.version_spec!r}"
        )
    return None


def model_source_available(name: str) -> bool:
    """Whether source *name* is installed with a matching version."""
    return model_source_unavailable_reason(name) is None


def import_model_source(name: str) -> ModuleType:
    """Import the package of source *name*, for its Python API.

    Raises:
        ImportError: If the source is not installed or its version does not match.
    """
    reason = model_source_unavailable_reason(name)
    if reason is not None:
        raise ImportError(f"Model source {name!r} cannot be used: {reason}.")
    return importlib.import_module(get_model_source(name).import_name)


@contextmanager
def use_model_source(name: str) -> Iterator[list[str]]:
    """Let :func:`load_body_spec` take bodies from source *name*.

    Yields:
        The names of the bodies taken so far.
    """
    get_model_source(name)
    bodies: list[str] = []
    token = _ACTIVE.set((name, bodies))
    try:
        yield bodies
    finally:
        _ACTIVE.reset(token)


def active_model_source() -> str:
    """Name of the source :func:`load_body_spec` takes bodies from."""
    return _ACTIVE.get((DEFAULT_MODEL_SOURCE, []))[0]


def load_body_spec(name: str, **load_kwargs: Any) -> mujoco.MjSpec:
    """``load_spec(name)`` of the active model source.

    Raises:
        ImportError: If the source is not installed or its version does not match.
    """
    source, bodies = _ACTIVE.get((DEFAULT_MODEL_SOURCE, []))
    bodies.append(name)
    return import_model_source(source).load_spec(name, **load_kwargs)
