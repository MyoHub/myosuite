# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""Action term functions and mjlab ActionTerm for MyoSuite environments.

Terminology
-----------
*action*: what the policy outputs.  *action transform*: the function from the
action to the excitation.  *excitation*: the command in ``[0, 1]`` written to
``ctrl``.  *activation*: the muscle state ``data.act`` that MuJoCo's activation
dynamics compute from the excitation.

Action transforms
-----------------
All MyoSuite muscle environments use the **sigmoid** action transform by
default (``normalize_act=True``, ``action_transform="sigmoid"``).  The action is
expected in ``[-1, 1]`` and is mapped to an excitation in ``(0, 1)`` via::

    excitation = 1 / (1 + exp(-5 * (action - 0.5)))

The sigmoid is centred at 0.5, so an action of **-1** gives about 0.06%
excitation, **0** about 7.6% and **+1** about 92.4%: full (100%)
excitation is never reached.  This is the legacy MyoSuite transform.

``action_transform="buchanan"`` (Buchanan et al. 2004, *J. Appl. Biomech.*
20:367-395; Lloyd & Besier 2003, *J. Biomech.* 36:765-776) expects muscle
actions in ``[0, 1]`` (the MVC-normalised neural command) and maps them via::

    excitation = (exp(A * clip(action, 0, 1)) - 1) / (exp(A) - 1),   A = -2.0

so **0** is exact rest and **+1** is exact full excitation.  ``"linear"`` clips
the action to ``[0, 1]``.  Any callable ``fn(action, xp) -> excitation`` is a
valid transform too (it receives the muscle action in ``[0, 1]``), for example
``functools.partial(buchanan_excitation, shape_A=-1.5)``.  Every transform other
than the sigmoid changes the muscle part of ``action_space`` to ``[0, 1]``;
a policy must be deployed with the transform it was trained with.

**Action space vs. ctrl range**: when ``normalize_act=True`` the declared
``action_space`` is ``Box([-1, 1]^n)`` (sigmoid), but the underlying
``model.actuator_ctrlrange`` is ``[0, 1]^n``.  If you switch ``normalize_act=False``
at inference time or load a pre-trained policy trained with a different setting,
excitations will be wrong.  Always check ``env.normalize_act`` and
``env.action_transform`` before deploying a policy.

The transforms are backend-agnostic and use an array module ``xp`` so they run
identically on CPU (numpy), MJX (jax.numpy), and mjlab (torch);
``muscle_normalize_action`` takes it from ``accessor.array_module()``.

Motor noise
-----------
``motor_noise`` adds signal-dependent and constant Gaussian noise to muscle
excitations (``MotorNoiseCfg``, off by default). Both backends apply it after
the action -> excitation mapping and before fatigue; see
``docs/source/developer/cross-backend-contract.md``.

``MuscleActionTerm`` is the mjlab (Isaac Lab manager API) integration wrapper.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np

if TYPE_CHECKING:
    from myosuite.core.protocols import EnvAccessor

ActionTransform: TypeAlias = Callable[[Any, Any], Any]
"""``fn(action, xp) -> excitation`` for an array module *xp*."""


def buchanan_excitation(action: Any, xp: Any, shape_A: float = -2.0) -> Any:
    """Apply Buchanan et al. (2004) exponential twitch saturation ``[0, 1] -> [0, 1]``.

    Maps a normalised neural command ``e = clip(action, 0, 1)`` to the excitation
    ``(exp(A * e) - 1) / (exp(A) - 1)`` with exact endpoints ``0 -> 0`` and ``1 -> 1``.

    Args:
        action: Neural command array in ``[0, 1]``.
        xp: Array module (``numpy``, ``jax.numpy``, or ``torch``).
        shape_A: Curvature ``A`` (linear as ``A -> 0``).

    Returns:
        Excitation array in ``[0, 1]``, matching the shape of *action*.
    """
    e = xp.clip(action, 0.0, 1.0)
    if abs(shape_A) < 1e-6:
        return e
    dtype = None
    if xp is np:
        # NumPy's float32 expm1 differs by up to 1 ulp between math libraries.
        # Evaluating in float64 and rounding back gives float32 commands the
        # exactly rounded control.
        e = np.asarray(e)
        dtype = e.dtype if np.issubdtype(e.dtype, np.floating) else np.float64
        e = e.astype(np.float64)
    u = xp.clip(xp.expm1(shape_A * e) / math.expm1(shape_A), 0.0, 1.0)
    return u if dtype is None else u.astype(dtype)[()]


def inverse_buchanan_excitation(excitation: Any, xp: Any, shape_A: float = -2.0) -> Any:
    """Exact inverse of :func:`buchanan_excitation`, mapping ``u in [0, 1] -> e in [0, 1]``.

    Args:
        excitation: Muscle excitation array in ``[0, 1]``.
        xp: Array module (``numpy``, ``jax.numpy``, or ``torch``).
        shape_A: Curvature ``A`` passed to :func:`buchanan_excitation`.

    Returns:
        Neural command ``e in [0, 1]``.
    """
    u = xp.clip(excitation, 0.0, 1.0)
    if abs(shape_A) < 1e-6:
        return u
    return xp.clip(xp.log1p(u * math.expm1(shape_A)) / shape_A, 0.0, 1.0)


def linear_excitation(action: Any, xp: Any) -> Any:
    """Clip the action to the excitation range ``[0, 1]``."""
    return xp.clip(action, 0.0, 1.0)


def sigmoid_muscle_activation(action: Any, xp: Any) -> Any:
    """Apply the canonical MyoSuite sigmoid muscle mapping.

    Args:
        action: Input activation-like array.
        xp: Array module (``numpy``, ``jax.numpy``, or ``torch``).

    Returns:
        Muscle excitation in ``(0, 1)`` using ``1 / (1 + exp(-5 * (a - 0.5)))``.
    """
    return 1.0 / (1.0 + xp.exp(-5.0 * (action - 0.5)))


ACTION_TRANSFORMS: dict[str, ActionTransform] = {
    "sigmoid": sigmoid_muscle_activation,
    "linear": linear_excitation,
    "buchanan": buchanan_excitation,
}


def resolve_action_transform(transform: str | ActionTransform) -> ActionTransform:
    """Look up an action transform by name, or check a callable.

    A callable is probed on the ends of its input range
    (:func:`action_transform_range`), so an invalid one fails when the env is built.

    Args:
        transform: A key of :data:`ACTION_TRANSFORMS`, or ``fn(action, xp) -> excitation``.

    Returns:
        The transform function.

    Raises:
        ValueError: If the name is unknown, or the output on the ends of the input
            range is not finite, not in ``[0, 1]`` or not of the input's shape.
        TypeError: If *transform* is neither a name nor a callable.
    """
    if isinstance(transform, str):
        if transform not in ACTION_TRANSFORMS:
            raise ValueError(
                f"action_transform must be one of {sorted(ACTION_TRANSFORMS)} or a "
                f"callable fn(action, xp), got {transform!r}."
            )
        return ACTION_TRANSFORMS[transform]
    if not callable(transform):
        raise TypeError(
            f"action_transform must be a name or a callable, got {type(transform).__name__}."
        )
    lo, hi = action_transform_range(transform)
    probe = np.linspace(lo, hi, 5)
    try:
        with np.errstate(all="ignore"):
            out = np.asarray(transform(probe, np), dtype=np.float64)
    except (ArithmeticError, TypeError) as e:
        raise ValueError(
            f"action_transform {transform!r} failed on {probe}: {e}"
        ) from e
    if (
        out.shape != probe.shape
        or not np.isfinite(out).all()
        or ((out < 0.0) | (out > 1.0)).any()
    ):
        raise ValueError(
            f"action_transform {transform!r} must return finite excitations in [0, 1] "
            f"of the input's shape; got {out} for {probe}."
        )
    return transform


def action_transform_range(transform: str | ActionTransform) -> tuple[float, float]:
    """Range of the actions a transform takes: ``(-1, 1)`` for the sigmoid.

    Every other transform, including a custom callable, receives the muscle action
    in ``(0, 1)``.
    """
    fn = ACTION_TRANSFORMS.get(transform) if isinstance(transform, str) else transform
    while isinstance(fn, functools.partial):
        fn = fn.func
    return (-1.0, 1.0) if fn is sigmoid_muscle_activation else (0.0, 1.0)


def apply_action_transform(transform: ActionTransform, action: Any, xp: Any) -> Any:
    """Map *action* to excitations, clipping it to ``[0, 1]`` unless *transform* is the sigmoid."""
    if action_transform_range(transform)[0] == 0.0:
        action = xp.clip(action, 0.0, 1.0)
    return transform(action, xp)


def normalized_action_bounds(
    model: Any,
    *,
    normalize_act: bool = True,
    action_transform: str | ActionTransform = "sigmoid",
    motor_range: tuple[float, float] = (-1.0, 1.0),
    n_actuators: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute float32 ``(act_low, act_high)`` action-space bounds for *model*.

    When ``normalize_act=True``, non-muscle actuators use *motor_range* and muscle
    actuators (``mjDYN_MUSCLE``) use the input range of *action_transform*.
    """
    import mujoco  # noqa: PLC0415

    lo, hi = action_transform_range(action_transform)
    n = int(model.nu) if n_actuators is None else int(n_actuators)
    if not normalize_act:
        return (
            model.actuator_ctrlrange[:n, 0].astype(np.float32),
            model.actuator_ctrlrange[:n, 1].astype(np.float32),
        )
    low = np.full(n, motor_range[0], dtype=np.float32)
    high = np.full(n, motor_range[1], dtype=np.float32)
    is_muscle = model.actuator_dyntype[:n] == int(mujoco.mjtDyn.mjDYN_MUSCLE)
    low[is_muscle], high[is_muscle] = lo, hi
    return low, high


def muscle_normalize_action(accessor: EnvAccessor, action: Any, **kwargs: Any) -> Any:
    """Map policy actions from [-1, 1] to muscle excitation in [0, 1] via sigmoid.

    Uses ``accessor.array_module()`` so the same implementation runs on CPU
    (numpy), MJX (jax.numpy), and mjlab (torch).

    The sigmoid ``σ(5(a − 0.5))`` is the canonical MyoSuite muscle mapping:
    it is centred at 0.5, so an action of -1 gives ~0.06% excitation, 0 gives ~7.6%
    and +1 gives ~92.4% (the output range is [0.00055, 0.924], not the full [0, 1]).

    Args:
        accessor: Environment state accessor (provides array_module).
        action: Policy output array in [-1, 1], any shape.
        **kwargs: Unused; for uniform call signature.

    Returns:
        Muscle excitation array in (0, 1), same shape as *action*.
    """
    xp = accessor.array_module()
    return sigmoid_muscle_activation(action, xp)


@dataclass(frozen=True)
class MotorNoiseCfg:
    """Gaussian motor noise on muscle excitations (off by default).

    The applied excitation is ``clip(u + signal_dependent_std * u * n1 +
    constant_std * n2, 0, 1)`` with independent standard normals ``n1, n2`` per
    muscle, per control step (and per env on mjlab). Signal-dependent noise
    (Harris & Wolpert 1998) makes the spread grow with the command, the source of
    the speed-accuracy trade-off; constant noise is independent of it.

    Args:
        signal_dependent_std: Std of the multiplicative noise (fraction of ``u``).
        constant_std: Std of the additive noise (excitation units).
    """

    signal_dependent_std: float = 0.0
    constant_std: float = 0.0

    def __post_init__(self) -> None:
        for name in ("signal_dependent_std", "constant_std"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"MotorNoiseCfg.{name} must be finite and >= 0.")
            object.__setattr__(self, name, value)

    @property
    def enabled(self) -> bool:
        """Whether any noise is added."""
        return self.signal_dependent_std > 0.0 or self.constant_std > 0.0

    @classmethod
    def van_beers_2004(cls) -> MotorNoiseCfg:
        """Levels 0.103 (signal-dependent) and 0.185 (constant).

        Fischer et al. (2021, Sci. Rep. 11:14445) take them "following van Beers
        et al." (2004, J. Neurophysiol. 91:1050-1063); User-in-the-Box (Ikkala et
        al., UIST 2022) uses the same defaults.
        """
        return cls(signal_dependent_std=0.103, constant_std=0.185)

    @classmethod
    def from_value(
        cls, value: MotorNoiseCfg | Mapping[str, float] | None
    ) -> MotorNoiseCfg:
        """Coerce a registration kwarg (cfg, field dict or ``None``) to a cfg.

        Args:
            value: ``MotorNoiseCfg``, a dict of its fields, or ``None`` (off).

        Returns:
            The config.
        """
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            return cls(**value)
        raise TypeError(
            f"motor_noise must be a MotorNoiseCfg, a dict or None, got {type(value)!r}."
        )


def motor_noise(
    excitation: Any,
    normals_sd: Any,
    normals_c: Any,
    signal_dependent_std: float,
    constant_std: float,
    xp: Any,
) -> Any:
    """Add signal-dependent and constant noise to muscle excitations.

    Pure: the standard normals are drawn by the caller, so numpy and torch give
    the same result on the same draws.

    Args:
        excitation: Excitations ``u`` in ``[0, 1]``, any shape.
        normals_sd: Standard normals for the signal-dependent term, same shape.
        normals_c: Standard normals for the constant term, same shape.
        signal_dependent_std: Std of the multiplicative term.
        constant_std: Std of the additive term.
        xp: Array module (``numpy``, ``jax.numpy`` or ``torch``).

    Returns:
        ``clip(u + signal_dependent_std * u * normals_sd + constant_std * normals_c, 0, 1)``.
    """
    noisy = (
        excitation
        + signal_dependent_std * excitation * normals_sd
        + constant_std * normals_c
    )
    return xp.clip(noisy, 0.0, 1.0)


def sample_motor_noise(
    excitation: Any,
    cfg: MotorNoiseCfg,
    standard_normal: Callable[[tuple[int, ...]], Any],
    xp: Any,
) -> Any:
    """Draw fresh normals and apply :func:`motor_noise`; a no-op when disabled.

    A disabled config returns *excitation* unchanged without drawing, so the
    caller's random stream is untouched.

    Args:
        excitation: Muscle excitations, any shape (one draw per element).
        cfg: Noise levels.
        standard_normal: ``f(shape)`` returning standard normals, e.g.
            ``np_random.standard_normal`` or ``partial(torch.randn, device=...)``.
        xp: Array module matching *standard_normal*.

    Returns:
        The noisy (or unchanged) excitations.
    """
    if not cfg.enabled:
        return excitation
    normals = standard_normal((2, *excitation.shape))
    return motor_noise(
        excitation,
        normals[0],
        normals[1],
        cfg.signal_dependent_std,
        cfg.constant_std,
        xp,
    )


@dataclass
class MuscleActionTermCfg:
    """Configuration for MuscleActionTerm.

    Args:
        entity_name: Name of the articulation entity in the mjlab scene.
        normalize: If True, map raw muscle actions through *action_transform*.
            If False, clamp to ``[0, 1]``.
        action_transform: Name or callable of the action transform (default
            ``"sigmoid"``; see the module docstring).
        muscle_fatigue: If True, apply 3-compartment cumulative fatigue dynamics
            to the processed excitations each control step.
        ctrl_dt: Control timestep in seconds; used as the integration step for
            the fatigue model when *muscle_fatigue* is True.
    """

    entity_name: str = "robot"
    normalize: bool = True
    muscle_fatigue: bool = False
    ctrl_dt: float = 0.01
    action_transform: str | ActionTransform = "sigmoid"

    def __post_init__(self) -> None:
        resolve_action_transform(self.action_transform)
        if not self.normalize and self.action_transform != "sigmoid":
            raise ValueError("action_transform needs normalize=True.")


class MuscleActionTerm:
    """mjlab ActionTerm that drives MuJoCo muscle actuators.

    Maps policy output to muscle excitation:
    - normalize=True:  the action transform (default ``"sigmoid"``).
    - normalize=False: excitation = clamp(action, 0, 1)

    Args:
        cfg: Action term configuration.
        env: mjlab ManagerBasedRlEnv instance (injected by mjlab).

    Example:
        >>> cfg = MuscleActionTermCfg(entity_name="elbow", normalize=True)
        >>> term = MuscleActionTerm(cfg, env)
    """

    def __init__(self, cfg: MuscleActionTermCfg, env: Any) -> None:
        self.cfg = cfg
        self._env = env
        self._transform = resolve_action_transform(cfg.action_transform)
        self._entity = env.scene[cfg.entity_name]
        self._processed: Any = None
        self._fatigue: Any = None
        if cfg.muscle_fatigue:
            import mujoco  # noqa: PLC0415

            from myosuite.core.muscle_conditions import TorchFatigueState  # noqa: PLC0415

            num_envs = getattr(env, "num_envs", 1)
            device = str(getattr(env, "device", "cpu"))
            mj_model = getattr(getattr(env, "sim", None), "mj_model", None)
            ctrl_ids = getattr(
                getattr(self._entity, "indexing", None), "ctrl_ids", None
            )
            if mj_model is not None and hasattr(mj_model, "actuator_dyntype"):
                if ctrl_ids is not None:
                    ids_np = (
                        ctrl_ids.detach().cpu().numpy()
                        if hasattr(ctrl_ids, "detach")
                        else np.asarray(ctrl_ids, dtype=int)
                    )
                    n_muscles = int(
                        np.sum(
                            mj_model.actuator_dyntype[ids_np]
                            == int(mujoco.mjtDyn.mjDYN_MUSCLE)
                        )
                    )
                    self._fatigue = TorchFatigueState(
                        num_envs=num_envs, n_muscles=n_muscles, device=device
                    )
                else:
                    self._fatigue = TorchFatigueState.from_mj_model(
                        mj_model, num_envs=num_envs, device=device
                    )
            else:
                self._fatigue = TorchFatigueState(
                    num_envs=num_envs,
                    n_muscles=self._entity.num_actuators,
                    device=device,
                )

    @property
    def action_dim(self) -> int:
        """Number of muscle actuators in the entity."""
        return self._entity.num_actuators

    def process_actions(self, actions: Any) -> None:
        """Convert raw policy actions to muscle excitations.

        Args:
            actions: Policy output tensor, shape (N, action_dim).
        """
        mod = getattr(actions, "__module__", "")
        if "torch" in mod:
            import torch  # noqa: PLC0415

            xp: Any = torch
        elif "jax" in mod:
            import jax.numpy as jnp  # noqa: PLC0415

            xp = jnp
        else:
            xp = np
        if self.cfg.normalize:
            self._processed = apply_action_transform(self._transform, actions, xp)
        else:
            self._processed = xp.clip(actions, 0.0, 1.0)
        if self._fatigue is not None:
            self._processed = self._fatigue.step(self._processed, self.cfg.ctrl_dt)

    def reset(self, env_ids: Any = None) -> None:
        """Reset fatigue state for the given environments.

        Args:
            env_ids: Environment indices to reset, or ``None`` for all.
        """
        if self._fatigue is not None:
            self._fatigue.reset(env_ids)

    def apply_actions(self) -> None:
        """Write processed excitations to the simulation entity."""
        if self._processed is None:
            return
        if hasattr(type(self._entity), "write_ctrl_to_sim") or (
            "write_ctrl_to_sim" in getattr(self._entity, "__dict__", {})
        ):
            self._entity.write_ctrl_to_sim(self._processed)
        else:
            self._entity.set_ctrl(self._processed)
