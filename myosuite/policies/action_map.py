# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Action maps ``a_muscles = M(z, state)``: play checkpoints whose policy does not command each muscle.

A policy trained through an action map (e.g. DynSyn muscle synergies) outputs ``z``
(``action_dim``); the map turns it into one action per muscle (in the order of the env's
muscle action term). This module holds what is needed to *play* such a checkpoint:

- the :class:`ActionMap` protocol and the map kinds (:class:`DynSyn`);
- :class:`ActionMapWrapper`, which applies a map on a CPU env;
- :func:`trained_action_map` / :func:`load_policy`, which read a checkpoint's map
  (torch, imported on call).

The mjlab action term is
:mod:`myosuite.envs.backends.mjlab.tasks.mdp.action_map`. Learning a map (e.g.
the DynSyn grouping and its trainer) lives in ``training/dynsyn``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Protocol, runtime_checkable

import gymnasium as gym
import numpy as np
import yaml
from gymnasium.utils import RecordConstructorArgs

from myosuite.policies.checkpoint_manifest import (
    ACTION_MAP_FIELD,
    CfgLoader,
    env_yaml_action_term,
)

_ACTION_MAPS: dict[str, type] = {}
# Checkpoint ``infos`` key of DynSyn runs written before ACTION_MAP_FIELD.
_LEGACY_DYNSYN_KEY = "dynsyn"


@runtime_checkable
class ActionMap(Protocol):
    """A map from policy actions to per-muscle actions.

    Attributes:
        kind: Name under which the map is stored in manifests.
    """

    kind: ClassVar[str]

    @property
    def action_dim(self) -> int:
        """Size of the policy action ``z``."""
        ...

    @property
    def muscle_names(self) -> list[str]:
        """Actuator names of the muscles, in output order."""
        ...

    @property
    def n_muscles(self) -> int:
        """Number of per-muscle outputs."""
        return len(self.muscle_names)

    def forward(self, z: np.ndarray, state: Mapping[str, Any]) -> np.ndarray:
        """``(..., action_dim)`` -> ``(..., n_muscles)`` with numpy."""
        ...

    def forward_torch(self, z: Any, state: Mapping[str, Any]) -> Any:
        """Torch version of :meth:`forward` (differentiable where the map is)."""
        raise NotImplementedError

    def to_manifest(self) -> dict[str, Any]:
        """Plain types, with ``"kind"``, that :meth:`from_manifest` reads back."""
        ...

    @classmethod
    def from_manifest(cls, manifest: Mapping[str, Any]) -> ActionMap:
        """Rebuild the map from :meth:`to_manifest`."""
        ...


def register_action_map(cls: type) -> type:
    """Class decorator: make ``cls`` loadable from manifests of its ``kind``."""
    _ACTION_MAPS[cls.kind] = cls
    return cls


def action_map_from_manifest(manifest: Mapping[str, Any]) -> ActionMap:
    """Rebuild any registered action map from its manifest.

    Raises:
        ValueError: No action map of the manifest's kind is registered.
    """
    kind = manifest["kind"]
    if kind not in _ACTION_MAPS:
        raise ValueError(f"Unknown action map {kind!r}; known: {sorted(_ACTION_MAPS)}.")
    return _ACTION_MAPS[kind].from_manifest(manifest)


def forward_torch(action_map: ActionMap, z: Any, state: Mapping[str, Any]) -> Any:
    """Torch forward of a map, falling back to its numpy one (not differentiable)."""
    try:
        return action_map.forward_torch(z, state)
    except NotImplementedError:
        import torch  # noqa: PLC0415

        out = action_map.forward(z.detach().cpu().numpy(), state)
        return torch.as_tensor(out, dtype=z.dtype, device=z.device)


@dataclass
class TrainedActionMap:
    """Action map of a training run at one of its checkpoints.

    Attributes:
        action_map: The run's action map.
        env_steps: Training progress (environment steps, all envs) at the checkpoint.
        saved_counter: The env's step counter stored in the checkpoint.
    """

    action_map: ActionMap
    env_steps: float
    saved_counter: int = 0

    def to_infos(self) -> dict[str, Any]:
        """Plain types for a checkpoint's ``infos[ACTION_MAP_FIELD]``."""
        return {"manifest": self.action_map.to_manifest(), "env_steps": self.env_steps}

    @staticmethod
    def from_infos(
        infos: Mapping[str, Any], saved_counter: int = 0
    ) -> TrainedActionMap:
        """Read back what :meth:`to_infos` wrote."""
        return TrainedActionMap(
            action_map_from_manifest(infos["manifest"]),
            env_steps=infos["env_steps"],
            saved_counter=saved_counter,
        )


class ActionMapWrapper(RecordConstructorArgs, gym.ActionWrapper):
    """Apply an action map on a CPU env (its actions: the model's actuators, in order).

    Args:
        env: Env to wrap.
        action_map: The map; its muscles must be the env's actuators.
        num_envs: Parallel copies of this env, so ``env_steps`` counts all their steps.
        step_offset: Added to this env's steps (continuing a training).
        frozen: Ignore this env's steps: ``env_steps`` stays at ``step_offset``.

    Raises:
        ValueError: If the map was made for other actuators.
    """

    def __init__(
        self,
        env: gym.Env,
        action_map: ActionMap,
        num_envs: int = 1,
        step_offset: float = 0.0,
        frozen: bool = False,
    ) -> None:
        RecordConstructorArgs.__init__(
            self,
            action_map=action_map,
            num_envs=num_envs,
            step_offset=step_offset,
            frozen=frozen,
        )
        gym.ActionWrapper.__init__(self, env)
        model = env.unwrapped.model
        names = [model.actuator(i).name.split("/")[-1] for i in range(model.nu)]
        if names != list(action_map.muscle_names):
            raise ValueError(
                f"The {action_map.kind} action map was made for other actuators than "
                f"this env's ({len(action_map.muscle_names)} vs {len(names)})."
            )
        self.action_map = action_map
        self.num_envs, self.step_offset, self.frozen = num_envs, step_offset, frozen
        self._steps = 0
        box = env.action_space
        if action_map.action_dim != box.shape[0]:
            self.action_space = gym.spaces.Box(
                low=float(np.min(box.low)),
                high=float(np.max(box.high)),
                shape=(action_map.action_dim,),
                dtype=box.dtype,
            )

    @property
    def env_steps(self) -> float:
        """Training progress the map sees."""
        steps = 0 if self.frozen else self._steps * self.num_envs
        return self.step_offset + steps

    def action(self, action: np.ndarray) -> np.ndarray:
        return self.action_map.forward(action, {"env_steps": self.env_steps})

    def step(self, action: np.ndarray) -> tuple:
        self._steps += 1
        return super().step(action)


# --- DynSyn (He et al., ICML 2024, arXiv:2407.11472) ------------------------------


@dataclass
class DynSynGroups:
    """DynSyn muscle groups of one model, in the order of its muscle action term.

    Attributes:
        groups: Indices into the action term's muscles; each group starts with
            its representative (medoid), whose command is never corrected.
        muscle_names: Names of the muscles the indices refer to.
        meta: How the groups were made (task, steps, seed, inertia).
    """

    groups: list[list[int]]
    muscle_names: list[str]
    meta: dict[str, Any] = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        """Write the groups as JSON."""
        Path(path).write_text(json.dumps(asdict(self), indent=1) + "\n")

    @staticmethod
    def load(path: str | Path) -> DynSynGroups:
        """Read groups written by :meth:`save`."""
        return DynSynGroups(**json.loads(Path(path).read_text()))


def weight_amplitude(
    env_steps: float, start: float, ramp: float, max_amp: float = 0.1
) -> float:
    """Bound of DynSyn's per-muscle corrections after ``env_steps`` environment steps.

    Zero until ``start``, then linear to ``max_amp`` over ``ramp`` steps:
    ``min(max(k (t - a), 0), kappa)`` with ``a = start``, ``k = max_amp / ramp`` and
    ``kappa = max_amp``. The paper's Eq. 6 prints ``k t + a``, but says the corrections
    start at ``a`` and lists a positive ``a``, so this reads it as ``k (t - a)``. The paper
    gives no value of ``kappa``; the default of 0.1 follows the authors' reference implementation.
    """
    if ramp <= 0:
        return max_amp if env_steps >= start else 0.0
    return float(min(max((env_steps - start) / ramp, 0.0), 1.0) * max_amp)


def _expand_actions(
    actions: Any,
    groups: list[list[int]],
    amplitude: float,
    xp: Any,
    kappa: float = 0.1,
) -> Any:
    """Per-muscle actions from DynSyn actions.

    As in the paper (Eq. 5-7, with the sigmoid of Appendix C.1 applied afterwards), the
    correction scales the policy's action, not the excitation. On tasks with MyoSuite's
    sigmoid, a relative change of the action is therefore not the same relative change
    of the excitation: an action of 0 gets no correction, and on a negative action a
    positive correction lowers the excitation. On the leg-walk tasks, whose actions are
    the excitations, the two are the same.

    Eq. 5 is printed as ``IS(a_G) * clip(kappa w, -c, c)``. Here the correction is relative
    to the group's action (``1 + clip(...)``), as in the authors' reference implementation,
    so a bound of 0 gives the group's action, as the paper's text describes.

    Args:
        actions: ``(..., n_muscles)``: first one action per group, then one correction
            per non-representative muscle (in group order); ``(..., n_groups)``
            when ``amplitude`` is 0 (groups only).
        groups: Groups as in :class:`DynSynGroups`.
        amplitude: Correction bound (:meth:`DynSyn.amplitude`).
        xp: ``numpy`` or ``torch``.
        kappa: Scale of the corrections, the full bound of :func:`weight_amplitude`.

    Returns:
        ``(..., n_muscles)`` actions in muscle order: each muscle takes its group's
        action, scaled by ``1 + clip(kappa tanh(w), -amplitude, amplitude)``. The env
        clips them to its action range afterwards (the paper's Eq. 7).
    """
    n_groups = len(groups)
    group_of = [0] * sum(len(g) for g in groups)
    corrected = []
    for c, g in enumerate(groups):
        for i in g:
            group_of[i] = c
        corrected.extend(g[1:])
    group_actions = actions[..., :n_groups]
    out = group_actions[..., group_of] * 1.0
    if corrected and amplitude > 0:
        w = actions[..., n_groups:]
        scale = 1.0 + xp.clip(kappa * xp.tanh(w), -amplitude, amplitude)
        out[..., corrected] = out[..., corrected] * scale
    return out


@register_action_map
@dataclass
class DynSyn(ActionMap):
    """DynSyn as an action map: one action per group, plus scheduled corrections.

    The groups are learned by ``training/dynsyn``; this class only applies them.

    Attributes:
        groups: The muscle groups.
        start_steps: Environment steps (all envs together) before corrections start.
        ramp_steps: Environment steps from zero to the full correction bound.
        max_amplitude: Full correction bound (0: groups only, one action per group).
    """

    kind: ClassVar[str] = "dynsyn"
    groups: DynSynGroups
    start_steps: float = 5e7
    ramp_steps: float = 1e8
    max_amplitude: float = 0.1

    @property
    def muscle_names(self) -> list[str]:
        return list(self.groups.muscle_names)

    @property
    def action_dim(self) -> int:
        # Groups only: no action dimensions that do nothing (they would still drift
        # and inflate PPO's KL estimate).
        return len(self.groups.groups) if self.max_amplitude == 0 else self.n_muscles

    def amplitude(self, env_steps: float) -> float:
        """Correction bound after ``env_steps`` environment steps."""
        return weight_amplitude(
            env_steps, self.start_steps, self.ramp_steps, self.max_amplitude
        )

    def forward(self, z: np.ndarray, state: Mapping[str, Any]) -> np.ndarray:
        z = np.asarray(z)
        return _expand_actions(
            z.astype(np.float64),
            self.groups.groups,
            self.amplitude(state["env_steps"]),
            np,
            self.max_amplitude,
        ).astype(z.dtype)

    def forward_torch(self, z: Any, state: Mapping[str, Any]) -> Any:
        import torch  # noqa: PLC0415

        return _expand_actions(
            z,
            self.groups.groups,
            self.amplitude(state["env_steps"]),
            torch,
            self.max_amplitude,
        )

    def to_manifest(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "groups": asdict(self.groups),
            "start_steps": self.start_steps,
            "ramp_steps": self.ramp_steps,
            "max_amplitude": self.max_amplitude,
        }

    @classmethod
    def from_manifest(cls, manifest: Mapping[str, Any]) -> DynSyn:
        return cls(
            groups=DynSynGroups(**manifest["groups"]),
            start_steps=manifest["start_steps"],
            ramp_steps=manifest["ramp_steps"],
            max_amplitude=manifest["max_amplitude"],
        )


# --- Checkpoints (torch on call) ---------------------------------------------------


def _from_env_yaml(checkpoint: Path, counter: int | None) -> TrainedActionMap | None:
    """The action map in the run's ``params/env.yaml`` (runs without it in ``infos``)."""
    path = checkpoint.parent / "params" / "env.yaml"
    if not path.is_file():
        return None
    env = yaml.load(path.read_text(errors="replace"), Loader=CfgLoader) or {}
    term = env_yaml_action_term(env)
    if term is None:
        return None
    if ACTION_MAP_FIELD in term:
        action_map = action_map_from_manifest(term[ACTION_MAP_FIELD])
    else:  # the earlier DynSyn-only action term
        action_map = DynSyn.from_manifest(term)
    if counter is None:
        print(f"{checkpoint} stores no step count: using the full schedule.")
    steps = (
        float("inf")
        if counter is None
        else counter * env["scene"]["num_envs"] + term.get("step_offset", 0.0)
    )
    return TrainedActionMap(action_map, env_steps=steps, saved_counter=counter or 0)


def trained_action_map(checkpoint: str | Path) -> TrainedActionMap | None:
    """Action map of the run that wrote a checkpoint.

    Trainers store the map in the checkpoint's ``infos`` (``ACTION_MAP_FIELD``), so a
    checkpoint read on its own (a W&B download, a moved file) still has it. Older
    checkpoints fall back to the run's ``params/env.yaml``, which holds the action
    term, and to the env's step counter in the checkpoint.

    Args:
        checkpoint: ``model_*.pt`` of an mjlab training run.

    Returns:
        The map, or ``None`` if the run used none (or is an older run without its
        ``params/env.yaml``).
    """
    import torch  # noqa: PLC0415

    checkpoint = Path(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    infos = state.get("infos") or {}
    counter = infos.get("env_state", {}).get("common_step_counter")
    if ACTION_MAP_FIELD in infos:
        return TrainedActionMap.from_infos(infos[ACTION_MAP_FIELD], counter or 0)
    if _LEGACY_DYNSYN_KEY in infos:
        legacy = infos[_LEGACY_DYNSYN_KEY]
        return TrainedActionMap(
            DynSyn.from_manifest(legacy),
            env_steps=legacy["env_steps"],
            saved_counter=counter or 0,
        )
    return _from_env_yaml(checkpoint, counter)


def load_policy(
    checkpoint: str | Path, action_dim: int
) -> tuple[Any, TrainedActionMap | None]:
    """The deterministic actor of a checkpoint and the action map it acts through.

    Args:
        checkpoint: ``model_*.pt`` of an mjlab training run.
        action_dim: Action dimension of the env (with the map applied) it will drive.

    Returns:
        The :class:`~myosuite.policies.rslrl_policy.RslRlPolicy` and the run's map, or
        ``None`` for one action per muscle. Apply the map with :class:`ActionMapWrapper`
        (CPU) or ``apply_trained_action_map`` of
        :mod:`myosuite.envs.backends.mjlab.tasks.mdp.action_map` (mjlab).
    """
    from myosuite.policies.rslrl_policy import load_rslrl_policy  # noqa: PLC0415

    trained = trained_action_map(checkpoint)
    policy = load_rslrl_policy(
        checkpoint, action_dim, action_map_applied=trained is not None
    )
    return policy, trained


@register_action_map
@dataclass
class SynergyResidual(ActionMap):
    """Anatomical muscle-synergy + per-actuator residual action map.

    Policy action ``z`` has ``n_groups + n_muscles`` elements in ``[-1, 1]``:
    ``n_groups`` bilateral functional synergy drives followed by ``n_muscles``
    per-actuator residuals. Muscle channels evaluate
    ``exc = sigmoid(logit(u0) + synergy_gain * (z_syn @ M) + residual_gain * z_res)``
    and invert the target env's excitation curve (``"direct"``, ``"buchanan"``, or
    ``"sigmoid"``) so resting ``z = 0`` yields exact muscle excitation ``u0``.
    Non-muscle or unbounded channels pass their residual straight through.
    """

    kind: ClassVar[str] = "synergy_residual"

    group_names: tuple[str, ...]
    muscle_names_tuple: tuple[str, ...]
    expand_matrix: np.ndarray
    tonic_excitation: np.ndarray
    is_muscle: np.ndarray
    low: np.ndarray
    high: np.ndarray
    synergy_gain: float = 2.0
    residual_gain: float = 1.0
    excitation_mode: str = "direct"
    buchanan_shape_A: float = -2.0
    _torch_cache: dict[tuple[Any, Any], tuple[Any, ...]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    @property
    def action_dim(self) -> int:
        return len(self.group_names) + len(self.muscle_names_tuple)

    @property
    def muscle_names(self) -> list[str]:
        return list(self.muscle_names_tuple)

    @classmethod
    def from_env(
        cls,
        env: gym.Env,
        *,
        synergy_gain: float = 2.0,
        residual_gain: float = 1.0,
    ) -> SynergyResidual:
        """Construct a :class:`SynergyResidual` matched to *env*'s model and excitation mode."""
        import mujoco  # noqa: PLC0415
        from myosuite.core.muscle_groups import build_anatomical_synergy_map  # noqa: PLC0415
        from myosuite.core.terms.base_action import DEFAULT_BUCHANAN_SHAPE_A  # noqa: PLC0415

        unwrapped = env.unwrapped
        model = unwrapped.model
        smap = build_anatomical_synergy_map(model)
        box = env.action_space
        if not isinstance(box, gym.spaces.Box) or len(box.shape) != 1:
            raise TypeError(
                f"SynergyResidual requires 1-D Box action space, got {box!r}"
            )
        names = tuple(model.actuator(i).name.split("/")[-1] for i in range(model.nu))
        is_muscle = np.asarray(
            model.actuator_dyntype == int(mujoco.mjtDyn.mjDYN_MUSCLE), dtype=bool
        )
        if model.nuser_actuator >= 2:
            is_muscle = is_muscle | np.isin(model.actuator_user[:, 0], (1.0, 2.0))
        norm = bool(getattr(unwrapped, "normalize_act", False)) and int(model.na) > 0
        exc_mode = (
            str(getattr(unwrapped, "muscle_excitation", "buchanan"))
            if norm
            else "direct"
        )
        shape_a = float(
            getattr(unwrapped, "buchanan_shape_A", DEFAULT_BUCHANAN_SHAPE_A)
        )
        return cls(
            group_names=smap.group_names,
            muscle_names_tuple=names,
            expand_matrix=smap.expand_matrix.astype(np.float32),
            tonic_excitation=smap.tonic_excitation.astype(np.float32),
            is_muscle=is_muscle,
            low=box.low.astype(np.float32),
            high=box.high.astype(np.float32),
            synergy_gain=float(synergy_gain),
            residual_gain=float(residual_gain),
            excitation_mode=exc_mode,
            buchanan_shape_A=shape_a,
        )

    def forward(self, z: np.ndarray, state: Mapping[str, Any]) -> np.ndarray:
        del state
        from myosuite.core.terms.base_action import inverse_buchanan_excitation  # noqa: PLC0415

        arr = np.clip(np.asarray(z, dtype=np.float32), -1.0, 1.0)
        n_grp = len(self.group_names)
        a_syn = arr[..., :n_grp]
        a_res = arr[..., n_grp:]
        u0 = np.clip(self.tonic_excitation, 1e-4, 1.0 - 1e-4)
        base_logit = np.log(u0 / (1.0 - u0)).astype(np.float32)
        logits = (
            base_logit
            + np.float32(self.synergy_gain) * (a_syn @ self.expand_matrix)
            + np.float32(self.residual_gain) * a_res
        )
        exc = (1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))).astype(np.float32)

        finite_bounds = np.isfinite(self.low) & np.isfinite(self.high)
        use_muscle = self.is_muscle & finite_bounds
        if self.excitation_mode == "buchanan":
            mapped = inverse_buchanan_excitation(
                exc, np, shape_A=self.buchanan_shape_A
            ).astype(np.float32)
        elif self.excitation_mode == "sigmoid":
            exc_c = np.clip(exc, 1e-5, 1.0 - 1e-5)
            mapped = np.clip(0.5 - 0.2 * np.log(1.0 / exc_c - 1.0), -1.0, 1.0).astype(
                np.float32
            )
        else:
            safe_lo = np.where(finite_bounds, self.low, 0.0)
            safe_hi = np.where(finite_bounds, self.high, 1.0)
            mapped = (safe_lo + exc * (safe_hi - safe_lo)).astype(np.float32)

        passthrough = np.clip(a_res, self.low, self.high).astype(np.float32)
        return np.where(use_muscle, mapped, passthrough).astype(np.float32)

    def _cached_torch_tensors(self, dev: Any, dt: Any) -> tuple[Any, ...]:
        import torch  # noqa: PLC0415

        key = (dev, dt)
        cached = self._torch_cache.get(key)
        if cached is not None:
            return cached
        u0 = torch.as_tensor(
            np.clip(self.tonic_excitation, 1e-4, 1.0 - 1e-4), dtype=dt, device=dev
        )
        base_logit = torch.log(u0 / (1.0 - u0))
        mat = torch.as_tensor(self.expand_matrix, dtype=dt, device=dev)
        low = torch.as_tensor(self.low, dtype=dt, device=dev)
        high = torch.as_tensor(self.high, dtype=dt, device=dev)
        is_m = torch.as_tensor(self.is_muscle, dtype=torch.bool, device=dev)
        finite_bounds = torch.isfinite(low) & torch.isfinite(high)
        use_muscle = is_m & finite_bounds
        safe_lo = torch.where(finite_bounds, low, torch.zeros_like(low))
        safe_hi = torch.where(finite_bounds, high, torch.ones_like(high))
        cached = (base_logit, mat, low, high, use_muscle, safe_lo, safe_hi)
        self._torch_cache[key] = cached
        return cached

    def forward_torch(self, z: Any, state: Mapping[str, Any]) -> Any:
        del state
        import torch  # noqa: PLC0415
        from myosuite.core.terms.base_action import inverse_buchanan_excitation  # noqa: PLC0415

        base_logit, mat, low, high, use_muscle, safe_lo, safe_hi = (
            self._cached_torch_tensors(z.device, z.dtype)
        )
        arr = torch.clamp(z, -1.0, 1.0)
        n_grp = len(self.group_names)
        a_syn, a_res = arr[..., :n_grp], arr[..., n_grp:]
        logits = (
            base_logit + self.synergy_gain * (a_syn @ mat) + self.residual_gain * a_res
        )
        exc = torch.sigmoid(torch.clamp(logits, -20.0, 20.0))

        if self.excitation_mode == "buchanan":
            mapped = inverse_buchanan_excitation(
                exc, torch, shape_A=self.buchanan_shape_A
            )
        elif self.excitation_mode == "sigmoid":
            exc_c = torch.clamp(exc, 1e-5, 1.0 - 1e-5)
            mapped = torch.clamp(0.5 - 0.2 * torch.log(1.0 / exc_c - 1.0), -1.0, 1.0)
        else:
            mapped = safe_lo + exc * (safe_hi - safe_lo)

        passthrough = torch.clamp(a_res, low, high)
        return torch.where(use_muscle, mapped, passthrough)

    def to_manifest(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "group_names": list(self.group_names),
            "muscle_names": list(self.muscle_names_tuple),
            "expand_matrix": self.expand_matrix.tolist(),
            "tonic_excitation": self.tonic_excitation.tolist(),
            "is_muscle": self.is_muscle.tolist(),
            "low": [float(x) for x in self.low],
            "high": [float(x) for x in self.high],
            "synergy_gain": float(self.synergy_gain),
            "residual_gain": float(self.residual_gain),
            "excitation_mode": self.excitation_mode,
            "buchanan_shape_A": float(self.buchanan_shape_A),
        }

    @classmethod
    def from_manifest(cls, manifest: Mapping[str, Any]) -> SynergyResidual:
        return cls(
            group_names=tuple(manifest["group_names"]),
            muscle_names_tuple=tuple(manifest["muscle_names"]),
            expand_matrix=np.asarray(manifest["expand_matrix"], dtype=np.float32),
            tonic_excitation=np.asarray(manifest["tonic_excitation"], dtype=np.float32),
            is_muscle=np.asarray(manifest["is_muscle"], dtype=bool),
            low=np.asarray(manifest["low"], dtype=np.float32),
            high=np.asarray(manifest["high"], dtype=np.float32),
            synergy_gain=float(manifest.get("synergy_gain", 2.0)),
            residual_gain=float(manifest.get("residual_gain", 1.0)),
            excitation_mode=str(manifest.get("excitation_mode", "direct")),
            buchanan_shape_A=float(manifest.get("buchanan_shape_A", -2.0)),
        )
