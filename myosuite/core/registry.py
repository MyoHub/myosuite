# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""
Unified environment registry for all three backend paths.

Wraps gymnasium.register() for CPU envs and provides make_env() as a
backend-aware factory.
"""

from __future__ import annotations

import dataclasses
import importlib
import warnings
import sys
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
from gymnasium.envs.registration import WrapperSpec, registry as _gym_registry

from myosuite.core.config import EnvConfig, TaskConfig, check_control_step
from myosuite.core.multi_agent_config import MultiAgentTaskConfig
from myosuite.envs.wrappers import normalize_features

if TYPE_CHECKING:
    from types import FrameType

    from myosuite.core.specs import EnvSpec

# Internal store: env_id -> registration metadata
_ENV_REGISTRY: dict[str, dict[str, Any]] = {}
# env_id -> module that registered it; only that module may change its spec
_REGISTERED_BY: dict[str, str] = {}
# Task kwargs that build a subject's model (myosuite.core.body_scaling / subject_profile);
# the only ones the mjlab backend forwards to a twin without mjlab_task_kwargs.
_SUBJECT_KWARGS = ("scales", "total_mass", "subject_profile", "reward_mode")
# MJX twins of register_task(..., backends={"mjx"}): env_id -> (task_config, overrides)
_MJX_TASKS: dict[str, tuple[TaskConfig, dict[str, Any]]] = {}
_MJ_INSTABILITY_WRAPPER_ENTRY_POINT = (
    "myosuite.envs.wrappers:MjInstabilityTerminationWrapper"
)
_ATTRIBUTE_FORWARDING_WRAPPER_ENTRY_POINT = (
    "myosuite.envs.wrappers:AttributeForwardingWrapper"
)


def _append_default_wrappers(
    additional_wrappers: tuple[WrapperSpec, ...] | tuple[Any, ...],
    wrap_mj_instability_termination: bool,
) -> tuple[Any, ...]:
    """Append default wrapper specs while preserving caller-provided wrappers."""
    wrappers = tuple(additional_wrappers or ())
    # The instability wrapper is the outermost one and forwards public attributes;
    # without it, a plain forwarding wrapper takes that place.
    entry_point, name = (
        (_MJ_INSTABILITY_WRAPPER_ENTRY_POINT, "MjInstabilityTerminationWrapper")
        if wrap_mj_instability_termination
        else (_ATTRIBUTE_FORWARDING_WRAPPER_ENTRY_POINT, "AttributeForwardingWrapper")
    )
    if any(getattr(spec, "entry_point", None) == entry_point for spec in wrappers):
        return wrappers
    return wrappers + (WrapperSpec(name=name, entry_point=entry_point, kwargs={}),)


def register(env_spec: EnvSpec, **kwargs: Any) -> str:
    """Register an environment from an :class:`EnvSpec`.

    This is a thin compatibility adapter that routes declarative env specs
    through the existing :func:`register_task` path.
    """
    task_config = env_spec.task_spec.build_task_config()
    return register_task(
        task_config=task_config,
        env_id=env_spec.env_id,
        backends=env_spec.task_spec.backends,
        **kwargs,
    )


def _deep_equal(a: Any, b: Any) -> bool:
    """Equality that also works for dicts, sequences and arrays (``==`` raises on arrays)."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_deep_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_deep_equal(x, y) for x, y in zip(a, b))
    return bool(a == b)


def _registering_module() -> str:
    """Name of the module that called into this registry (first frame outside it)."""
    frame: FrameType | None = sys._getframe(1)
    while frame is not None and frame.f_globals.get("__name__") == __name__:
        frame = frame.f_back
    return frame.f_globals.get("__name__", "") if frame is not None else ""


def register_env(
    env_id: str,
    entry_point: str,
    max_episode_steps: int = 200,
    backend_configs: dict[str, Any] | None = None,
    wrap_mj_instability_termination: bool = True,
    time_limit: bool = True,
    mjlab_task_kwargs: bool = False,
    models: tuple[str, ...] = (),
    **kwargs: Any,
) -> None:
    """Register an environment for the CPU (Gymnasium) path.

    Registration is deterministic across import order. If *env_id* already
    exists with identical spec, this is a no-op. If the existing spec differs
    (entry point / max steps / kwargs / wrappers), the module that first
    registered *env_id* may replace it in place (e.g. on ``importlib.reload``);
    any other module gets a ``ValueError``, since the winner would otherwise
    depend on import order.

    Args:
        env_id: Gymnasium env id (e.g. "myoElbowPose1D6MRandom-v0").
        entry_point: Python dotted path to the env class.
        max_episode_steps: Episode step limit.
        backend_configs: Optional per-backend override dicts.
        wrap_mj_instability_termination: Append the default instability wrapper
            so loaded environments convert MuJoCo instability into termination.
        time_limit: Let ``gym.make`` enforce *max_episode_steps* with
            gymnasium's ``TimeLimit``. ``False`` for an env that truncates
            itself, such as the multi-agent env, whose per-agent ``truncated``
            dict ``TimeLimit`` would replace with a bare ``True``; the limit is
            then only recorded here.
        mjlab_task_kwargs: Whether the mjlab twin supports constructor overrides
            through ``EnvConfig.task_kwargs`` when rebuilt from the CPU registration.
        models: Body models the task runs on (``EnvConfig.model``, passed to the env
            as its ``model`` kwarg); empty for a task with one fixed model.
        **kwargs: Additional keyword arguments forwarded to gym.register().

    Raises:
        ValueError: If *env_id* is already registered by another module with a
            different spec.

    Example:
        >>> register_env(
        ...     "myoElbowPose1D6MRandom-v0",
        ...     "myosuite.envs.tasks.arm.pose.env:PoseEnvV0",
        ...     max_episode_steps=200,
        ... )
    """
    kwargs = dict(kwargs)
    kwargs["additional_wrappers"] = _append_default_wrappers(
        kwargs.get("additional_wrappers", ()),
        wrap_mj_instability_termination=wrap_mj_instability_termination,
    )
    gym_max_episode_steps = max_episode_steps if time_limit else None
    owner = _registering_module()
    existing = _gym_registry.get(env_id)
    same_spec = existing is not None and (
        existing.entry_point == entry_point
        and existing.max_episode_steps == gym_max_episode_steps
        and _deep_equal(dict(existing.kwargs or {}), dict(kwargs.get("kwargs") or {}))
        and tuple(existing.additional_wrappers or ())
        == tuple(kwargs["additional_wrappers"] or ())
    )
    if existing is not None and not same_spec:
        first_owner = _REGISTERED_BY.get(env_id, owner)
        if first_owner != owner:
            raise ValueError(
                f"{env_id!r} is already registered by {first_owner} with a different "
                f"spec; {owner} must register it under its own env id."
            )
    _ENV_REGISTRY[env_id] = {
        "entry_point": entry_point,
        "max_episode_steps": max_episode_steps,
        "backend_configs": backend_configs or {},
        "mjlab_task_kwargs": mjlab_task_kwargs,
        "models": tuple(models),
        "additional_wrappers": kwargs["additional_wrappers"],
    }
    if existing is None:
        _REGISTERED_BY[env_id] = owner
    else:
        _REGISTERED_BY.setdefault(env_id, owner)
    if same_spec:
        return
    if existing is not None:
        # The owning module re-registers with a new spec (e.g. on reload): replace it.
        del _gym_registry[env_id]
    gym.register(
        id=env_id,
        entry_point=entry_point,
        max_episode_steps=gym_max_episode_steps,
        **kwargs,
    )


def register_task(
    task_config: TaskConfig | MultiAgentTaskConfig,
    env_id: str = "",
    backends: set[str] | None = None,
    _expand_variants: bool = True,
    **kwargs: Any,
) -> str:
    """Register a modular task environment from a :class:`TaskConfig`.

    Derives a Gymnasium ``env_id`` from the task config class name when
    *env_id* is not provided (e.g. ``ElbowPoseTask`` → ``"ElbowPoseTask-v0"``).
    Calls :func:`register_env` internally, so registration is idempotent.

    When *backends* includes ``"mjx"``, the environment is also registered
    with the MJX backend via :class:`~myosuite.envs.backends._experimental_mjx.mjx_modular_env.MjxModularTaskEnv`.

    Any ``VariantSpec`` entries declared on ``type(task_config).variants``
    are expanded automatically: each variant is registered as a separate
    environment with *config_delta* merged into the base config.

    Args:
        task_config: Data-driven task specification.
        env_id: Override for the Gymnasium env id.  If empty, a name is
            derived from ``type(task_config).__name__``.
        backends: Set of backends to register for.  Defaults to ``{"cpu"}``.
            Supported values: ``"cpu"``, ``"mjx"``.
        **kwargs: Additional keyword arguments forwarded to :func:`register_env`.

    Returns:
        The resolved Gymnasium env id.

    Example:
        >>> from dataclasses import dataclass
        >>> from myosuite.core.config import TaskConfig
        >>> @dataclass
        ... class ElbowTask(TaskConfig):
        ...     model: str = "elbow_standard"
        >>> env_id = register_task(ElbowTask(), backends={"cpu", "mjx"})
        >>> print(env_id)
        ElbowTask-v0
    """
    if backends is None:
        backends = {"cpu"}

    if not env_id:
        env_id = f"{type(task_config).__name__}-v0"

    # --- Multi-agent path ---
    if isinstance(task_config, MultiAgentTaskConfig):
        if "cpu" in backends:
            entry_point = (
                "myosuite.envs.multi_agent_modular_env:ModularMultiAgentTaskEnv"
            )
            register_env(
                env_id=env_id,
                entry_point=entry_point,
                max_episode_steps=task_config.max_episode_steps,
                # The env truncates itself with per-agent dicts.
                time_limit=False,
                kwargs={"task_config": task_config},
                **kwargs,
            )
        return env_id

    # --- Single-agent CPU registration ---
    if "cpu" in backends:
        entry_point = "myosuite.envs.modular_env:ModularTaskEnv"
        register_env(
            env_id=env_id,
            entry_point=entry_point,
            max_episode_steps=task_config.max_episode_steps,
            kwargs={"task_config": task_config},
            **kwargs,
        )

    # --- MJX registration ---
    if "mjx" in backends:
        _register_task_mjx(env_id, task_config, kwargs.get("additional_wrappers", ()))

    # --- Variant expansion (only for base tasks, not their variants) ---
    if _expand_variants:
        _register_task_variants(task_config, env_id, backends, **kwargs)

    return env_id


def mjx_feature_overrides(features: Iterable[Any]) -> dict[str, Any] | None:
    """MJX config overrides for the *features* the experimental MJX route supports.

    Only sarcopenia (a model edit) is supported.

    Args:
        features: ``EnvConfig.features`` (wrapper specs).

    Returns:
        The config overrides, or ``None`` if a feature is not supported on MJX.
    """
    overrides: dict[str, Any] = {}
    for spec in features:
        if spec.name != "SarcopeniaWrapper":
            return None
        overrides["sarcopenia_force_scale"] = (spec.kwargs or {}).get(
            "force_scale", 0.5
        )
    return overrides


def _register_task_mjx(
    env_id: str, task_config: TaskConfig, features: Iterable[Any] = ()
) -> None:
    """Register a TaskConfig-based env on the MJX backend.

    Only records the task; :func:`make_env` imports JAX/MJX when it builds the env.

    Args:
        env_id: Gymnasium env id to use for MJX registration.
        task_config: Task specification.
        features: Wrapper specs of the registration (see :func:`mjx_feature_overrides`).
    """
    _MJX_TASKS[env_id] = (task_config, mjx_feature_overrides(features) or {})


def _register_task_variants(
    task_config: TaskConfig,
    base_env_id: str,
    backends: set[str],
    **kwargs: Any,
) -> None:
    """Expand and register VariantSpec entries declared on the task config class.

    Args:
        task_config: Base task config whose class declares ``variants``.
        base_env_id: Gymnasium env id for the base (non-variant) task.
        backends: Backend set forwarded to each variant registration.
        **kwargs: Forwarded to :func:`register_task`.
    """
    import copy
    import dataclasses

    from myosuite.core.config import VariantSpec

    variants: list[VariantSpec] = type(task_config).variants
    if not variants:
        return

    # Derive the variant env_id: insert suffix after the first "myo" prefix.
    # e.g. "myoElbowPoseRandom-v0" + suffix "Sarc" → "myoSarcElbowPoseRandom-v0"
    # For non-"myo" ids, suffix is appended before the version tag.
    for vspec in variants:
        if base_env_id.startswith("myo"):
            variant_id = "myo" + vspec.suffix + base_env_id[3:]
        elif "-" in base_env_id:
            # e.g. "ElbowPoseTask-v0" → "ElbowPoseTaskSarc-v0"
            base, ver = base_env_id.rsplit("-", 1)
            variant_id = f"{base}{vspec.suffix}-{ver}"
        else:
            variant_id = f"{base_env_id}{vspec.suffix}"

        # Build variant config by replacing fields from config_delta
        variant_cfg = copy.deepcopy(task_config)
        for field_name, value in vspec.config_delta.items():
            if dataclasses.is_dataclass(variant_cfg):
                object.__setattr__(variant_cfg, field_name, value)

        # The experimental mjx route supports sarcopenia only (a model edit).
        variant_backends = (
            backends
            if mjx_feature_overrides(vspec.features) is not None
            else backends & {"cpu"}
        )
        variant_kwargs = dict(kwargs)
        if vspec.features:
            variant_kwargs["additional_wrappers"] = (
                tuple(variant_kwargs.get("additional_wrappers", ())) + vspec.features
            )
        register_task(
            task_config=variant_cfg,
            env_id=variant_id,
            backends=variant_backends,
            _expand_variants=False,
            **variant_kwargs,
        )


def _is_challenge_task(env_id: str) -> bool:
    from gymnasium.envs.registration import (
        find_highest_version,
        get_env_id,
        parse_env_id,
    )

    from myosuite import myosuite_myochal_suite

    task_id = env_id.rsplit(":", 1)[-1]
    if task_id not in _gym_registry and task_id.startswith("myo"):
        namespace, name, version = parse_env_id(task_id)
        if version is None:
            latest = find_highest_version(namespace, name)
            task_id = get_env_id(namespace, name, latest)
    return task_id in myosuite_myochal_suite


# Generic deprecated condition-prefix aliases.
# Challenge envs (``myoFatiChallenge*``, ``myoReafChallenge*``, ``myoSarcChallenge*``)
# stay frozen and are excluded.
_DEPRECATED_FEATURE_PREFIXES: dict[str, str] = {
    "myoFati": "fatigue",
    "myoReaf": "reafferentation",
}
_DEPRECATED_PROFILE_PREFIXES: dict[str, str] = {
    "myoSarc": "sarcopenia_75",
}


def _has_myo_sim_subject_profile(name: str) -> bool:
    """Return True if ``myo_sim`` exposes *name* in ``SUBJECT_PROFILES``."""
    try:
        from myo_sim.physics import body_profiles  # type: ignore[import-not-found]
    except ImportError:
        return False
    return name in getattr(body_profiles, "SUBJECT_PROFILES", {})


def _task_supports_subject_profile(env_id: str) -> bool:
    """Return True if the task class registered as *env_id* accepts ``subject_profile``."""
    entry = _ENV_REGISTRY.get(env_id)
    entry_point = (
        entry["entry_point"]
        if entry is not None
        else getattr(gym.registry.get(env_id), "entry_point", None)
    )
    if isinstance(entry_point, str):
        module_name, _, attr = entry_point.partition(":")
        try:
            cls = getattr(importlib.import_module(module_name), attr)
        except (ImportError, AttributeError):
            return False
    else:
        cls = entry_point
    return bool(
        getattr(cls, "supports_subject_profile", False)
        or getattr(cls, "supports_scales", False)
    )


def resolve_deprecated_env_alias(env_id: str) -> tuple[str, str] | None:
    """Resolve a deprecated non-challenge condition env ID to ``(base_id, target)``.

    For feature aliases (``myoFati*``, ``myoReaf*``), *target* is the feature name
    (``"fatigue"``, ``"reafferentation"``). For subject-profile aliases
    (``myoSarc*``), *target* is ``"subject_profile:sarcopenia_75"``.
    Returns ``None`` if *env_id* is not a deprecated alias, is a frozen challenge
    env, or has no registered base environment.
    """
    for prefix, feature in _DEPRECATED_FEATURE_PREFIXES.items():
        if not env_id.startswith(prefix):
            continue
        tail = env_id[len(prefix) :]
        if tail.startswith("Challenge"):
            return None
        base_id = "myo" + tail
        if base_id in _ENV_REGISTRY or base_id in gym.registry:
            return base_id, feature
    for prefix, profile in _DEPRECATED_PROFILE_PREFIXES.items():
        if not env_id.startswith(prefix):
            continue
        tail = env_id[len(prefix) :]
        if tail.startswith("Challenge"):
            return None
        base_id = "myo" + tail
        if base_id in _ENV_REGISTRY or base_id in gym.registry:
            return base_id, f"subject_profile:{profile}"
    return None


def _apply_deprecated_env_alias(config: EnvConfig) -> EnvConfig:
    """Rewrite a deprecated condition env ID to its canonical ``EnvConfig`` form."""
    alias = resolve_deprecated_env_alias(config.env_id)
    if alias is None:
        return config
    base_id, target = alias
    if target.startswith("subject_profile:"):
        profile = target.split(":", 1)[1]
        # tasks that cannot build a subject model keep the legacy sarcopenia wrapper
        profile_available = _has_myo_sim_subject_profile(profile)
        has_profile = profile_available and _task_supports_subject_profile(base_id)
        if has_profile:
            guidance = (
                "For the literature-based ageing profile, use "
                f"make_env(EnvConfig({base_id!r}, subject_profile={profile!r})). "
            )
        elif profile_available:
            guidance = f"{base_id!r} does not support subject profiles. "
        else:
            guidance = f"The {profile!r} profile is unavailable. "
        warnings.warn(
            f"Environment ID {config.env_id!r} is deprecated. {guidance}"
            "For the legacy uniform force reduction, use "
            f"make_env(EnvConfig({base_id!r}, features=['sarcopenia'])).",
            DeprecationWarning,
            stacklevel=3,
        )
        if has_profile:
            chosen_profile = (
                config.subject_profile
                if config.subject_profile is not None
                else profile
            )
            return dataclasses.replace(
                config, env_id=base_id, subject_profile=chosen_profile
            )
        from myosuite.envs.wrappers import condition_wrapper_specs  # noqa: PLC0415

        alias_specs = condition_wrapper_specs("sarcopenia")
        existing_names = {s.name for s in config.features}
        added = tuple(s for s in alias_specs if s.name not in existing_names)
        return dataclasses.replace(
            config, env_id=base_id, features=added + config.features
        )

    feature_name = target
    warnings.warn(
        f"Environment ID {config.env_id!r} is deprecated; use "
        f"make_env(EnvConfig({base_id!r}, features=[{feature_name!r}])) instead.",
        DeprecationWarning,
        stacklevel=3,
    )
    from myosuite.envs.wrappers import condition_wrapper_specs  # noqa: PLC0415

    alias_specs = condition_wrapper_specs(feature_name)
    existing_names = {s.name for s in config.features}
    added = tuple(s for s in alias_specs if s.name not in existing_names)
    return dataclasses.replace(config, env_id=base_id, features=added + config.features)


def make_env(
    env_id: str | EnvConfig, backend: str | None = None, **overrides: Any
) -> Any:
    """Create an environment on the specified backend.

    One call builds the same env on every backend: the registration of the env id
    gives the defaults, an :class:`~myosuite.core.config.EnvConfig` overrides them
    (episode length, ``features`` such as noise or fatigue, task kwargs).

    Args:
        env_id: Registered environment identifier, or an :class:`EnvConfig`.
        backend: One of "cpu", "mjx", or "mjlab"; default: ``EnvConfig.backend``
            ("cpu" for a plain id).
        **overrides: Backend-specific options, merged over ``EnvConfig.backend_options``
            and (CPU) ``task_kwargs``: env constructor kwargs on the CPU, ``device``,
            ``seed`` etc. on mjlab, ``config_overrides`` on "mjx".
            ``ctrl_dt`` and a string ``model`` set the :class:`EnvConfig` fields of that
            name; any other ``model`` value is passed on as an env constructor kwarg.
            The subject kwargs ``scales`` and ``total_mass`` (:func:`~myosuite.core.body_scaling.scale_model`)
            build the task's model on the CPU and on mjlab alike.

    Returns:
        An environment instance appropriate for the backend.

    Raises:
        ImportError: A MyoChallenge task requires the original model package.
        ValueError: If the backend is not recognised, or a config field does not
            apply to it (``num_envs > 1`` on the CPU).
        NotImplementedError: If ``features`` are given on the experimental "mjx" backend,
            or ``scales`` / ``total_mass`` to a task that does not take them.

    Example:
        >>> env = make_env("myoElbowPose1D6MRandom-v0")
        >>> cfg = EnvConfig(
        ...     "myoElbowPose1D6MRandom-v0",
        ...     features=((MotorNoiseWrapper, {"motor_noise": {"constant_std": 0.05}}),),
        ... )
        >>> env = make_env(cfg)  # CPU
        >>> envs = make_env(cfg, backend="mjlab", num_envs=4096)
        >>> subject = make_env("myoLegWalk-v0", scales={"femur_r": 1.08}, total_mass=72)
    """
    from myosuite.physics.compliant_plant import has_v0_models

    config = env_id if isinstance(env_id, EnvConfig) else EnvConfig(env_id=env_id)
    if _is_challenge_task(config.env_id) and not has_v0_models():
        raise ImportError(
            f"{config.env_id} requires the original MyoChallenge models. "
            "Install myo-sim==0.2.5 in a separate Python environment."
        )
    # A config edited after construction may hold classes, strings or pairs: normalize again.
    config = dataclasses.replace(config, features=normalize_features(config.features))
    config = _apply_deprecated_env_alias(config)
    # EnvConfig fields given as keywords; a non-string ``model`` (e.g. an MjModel) stays
    # a constructor kwarg of the env
    if isinstance(overrides.get("model"), str):
        config = dataclasses.replace(config, model=overrides.pop("model"))
    if "ctrl_dt" in overrides:
        config = dataclasses.replace(config, ctrl_dt=overrides.pop("ctrl_dt"))
    if "subject_profile" in overrides and overrides["subject_profile"] is not None:
        config = dataclasses.replace(
            config, subject_profile=overrides.pop("subject_profile")
        )
    if config.subject_profile is not None:
        task_kwargs = {**config.task_kwargs, "subject_profile": config.subject_profile}
        config = dataclasses.replace(config, task_kwargs=task_kwargs)
    config = _with_model(config)
    backend = backend or config.backend
    if backend == "cpu":
        return _make_cpu(config, overrides)
    elif backend == "mjx":
        return _make_mjx(config, overrides)
    elif backend == "mjlab":
        return _make_mjlab(config, overrides)
    else:
        raise ValueError(f"Unknown backend: {backend!r}. Choose from: cpu, mjx, mjlab")


def _with_model(config: EnvConfig) -> EnvConfig:
    """Move ``EnvConfig.model`` into the task kwargs of an id registered with models."""
    if config.model is None:
        return config
    models = _ENV_REGISTRY.get(config.env_id, {}).get("models", ())
    if config.model not in models:
        raise ValueError(
            f"{config.env_id} does not run on model {config.model!r}"
            + (
                f"; choose from {list(models)}"
                if models
                else " (it has one fixed model)"
            )
        )
    task_kwargs = {**config.task_kwargs, "model": config.model}
    return dataclasses.replace(config, task_kwargs=task_kwargs, model=None)


def _substeps(ctrl_dt: float, timestep: float) -> int:
    """Physics steps per control step of *ctrl_dt* (a whole multiple of *timestep*)."""
    n_substeps = max(1, round(ctrl_dt / timestep))
    check_control_step(n_substeps, timestep, ctrl_dt)
    return n_substeps


def _make_cpu(config: EnvConfig, overrides: dict[str, Any]) -> Any:
    from myosuite.envs.wrappers import apply_features
    from myosuite.physics.compliant_plant import check_muscle_model

    if config.num_envs not in (None, 1):
        raise ValueError(
            f"The CPU backend builds one env, got num_envs={config.num_envs}; use "
            "backend='mjlab' for parallel envs."
        )
    kwargs = {**config.task_kwargs, **config.backend_options, **overrides}
    if config.max_episode_steps is not None:
        kwargs["max_episode_steps"] = config.max_episode_steps
    env = gym.make(config.env_id, **kwargs)
    check_muscle_model(env.unwrapped.model)
    if config.ctrl_dt is not None:
        host = env.unwrapped
        n_substeps = _substeps(config.ctrl_dt, host.model.opt.timestep)
        if n_substeps != host.frame_skip:
            env.close()
            try:
                env = gym.make(config.env_id, **{**kwargs, "frame_skip": n_substeps})
            except TypeError as e:
                raise ValueError(
                    f"{config.env_id} does not take frame_skip, so ctrl_dt cannot change."
                ) from e
    return apply_features(env, config.features)


def _make_mjx(config: EnvConfig, overrides: dict[str, Any]) -> Any:
    if any(
        {**config.task_kwargs, **overrides}.get(name) is not None
        for name in _SUBJECT_KWARGS
    ):
        raise NotImplementedError(
            "scales and total_mass build a subject on the cpu and mjlab backends only."
        )
    feature_options = mjx_feature_overrides(config.features)
    if feature_options is None:
        raise NotImplementedError(
            "The experimental mjx backend supports only SarcopeniaWrapper in "
            "EnvConfig.features."
        )
    options = {**feature_options, **config.backend_options, **overrides}
    if config.num_envs is not None:
        options["num_envs"] = config.num_envs
    if config.ctrl_dt is not None:
        options["ctrl_dt"] = config.ctrl_dt
    if config.env_id in _MJX_TASKS:
        task_config, defaults = _MJX_TASKS[config.env_id]
        modular = _import_mjx(
            "myosuite.envs.backends._experimental_mjx.mjx_modular_env"
        )
        return modular.MjxModularTaskEnv(
            task_config, config_overrides={**defaults, **options} or None
        )
    # The hand-written MJX envs (``Mjx*-v0``).
    return _import_mjx("myosuite.envs.backends._experimental_mjx").make(
        config.env_id, config_overrides=options or None
    )


def _import_mjx(module: str) -> Any:
    """Import a module of the MJX backend, naming the extra if JAX/MJX is missing."""
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise ImportError(
            "The mjx backend requires JAX and MuJoCo MJX. "
            "Install with: pip install myosuite[mjx]"
        ) from e


def _make_mjlab(config: EnvConfig, overrides: dict[str, Any]) -> Any:
    try:
        import mjlab.envs
    except ImportError as e:
        raise ImportError(
            "mjlab backend requires mjlab. Install with: pip install myosuite[mjlab]"
        ) from e

    # Register the MyoSuite twins with mjlab's task registry (idempotent). Without
    # this, they exist only when myosuite is pip-installed (mjlab's entry point) or
    # something else imported the backend first.
    import myosuite.envs.backends.mjlab.bootstrap  # noqa: F401, PLC0415

    # The subject (scales, total_mass) is a task kwarg every twin takes: it rebuilds
    # the twin from the CPU registration, as it does on the CPU. Other task kwargs
    # pass through only where the registration sets ``mjlab_task_kwargs``.
    options = {**config.backend_options, **overrides}
    subject = {
        name: value
        for name in _SUBJECT_KWARGS
        if (value := options.pop(name, config.task_kwargs.get(name))) is not None
    }
    other_kwargs = {
        name: value
        for name, value in config.task_kwargs.items()
        if name not in _SUBJECT_KWARGS
    }
    if other_kwargs and not _ENV_REGISTRY.get(config.env_id, {}).get(
        "mjlab_task_kwargs", False
    ):
        raise NotImplementedError(
            "EnvConfig.task_kwargs are CPU env constructor kwargs; the mjlab twin reads "
            "them from the registration (only scales and total_mass pass through)."
        )
    if config.num_envs is not None:
        options["num_envs"] = config.num_envs
    env_id = config.env_id
    seed = options.pop("seed", None)

    if (
        hasattr(mjlab.envs, "make")
        and seed is None
        and not (
            config.features
            or config.task_kwargs
            or config.max_episode_steps is not None
            or config.ctrl_dt is not None
            or subject
        )
    ):
        return mjlab.envs.make(env_id, **options)

    # mjlab 1.x has no envs.make: build the cfg from tasks.registry.
    try:
        import mjlab.tasks  # noqa: F401 — ensure task packages loaded
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.tasks.registry import list_tasks, load_env_cfg
    except ImportError as e:
        raise ImportError(
            "mjlab 1.x fallback requires mjlab.tasks.registry; "
            "install a mjlab build that provides mjlab.envs.make or "
            "ensure MyoSuite tasks are registered with mjlab.tasks.registry"
        ) from e

    if env_id not in list_tasks():
        raise ValueError(
            f"env_id {env_id!r} not in mjlab task registry (list_tasks()): "
            "it has no mjlab twin (register one with register_mjlab_task())."
        )
    # The registered cfg is built once at import; features and ctrl_dt rebuild it from
    # the CPU registration (extra wrappers, ``frame_skip``).
    cfg = load_env_cfg(env_id)
    task_kwargs: dict[str, Any] = {**other_kwargs, **subject}
    # The twin-rebuild modules are imported only when needed: a plain call works with
    # any mjlab build that provides tasks.registry.
    if config.features or task_kwargs or config.ctrl_dt is not None:
        from myosuite.envs.backends.mjlab.tasks.registration import (  # noqa: PLC0415
            rebuild_twin_cfg,
        )

    if config.features or task_kwargs:
        cfg = rebuild_twin_cfg(env_id, config.features, task_kwargs)
    if config.ctrl_dt is not None:
        n_substeps = _substeps(config.ctrl_dt, cfg.sim.mujoco.timestep)
        if n_substeps != cfg.decimation:
            task_kwargs["frame_skip"] = n_substeps
            cfg = rebuild_twin_cfg(env_id, config.features, task_kwargs)

    num_envs = options.pop("num_envs", None)
    if num_envs is not None and hasattr(cfg, "scene"):
        cfg.scene.num_envs = int(num_envs)
    if config.max_episode_steps is not None:
        from myosuite.envs.backends.mjlab.tasks import cpu_reference  # noqa: PLC0415

        step_dt = cfg.decimation * cfg.sim.mujoco.timestep
        cfg.episode_length_s = cpu_reference.episode_length_s(
            config.max_episode_steps, step_dt
        )

    device = options.pop("device", None)
    if device is None:
        try:
            import torch

            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    if seed is not None:
        cfg.seed = int(seed)
    env_cls = getattr(cfg, "env_cls", ManagerBasedRlEnv)
    return env_cls(cfg, device=device, **options)
