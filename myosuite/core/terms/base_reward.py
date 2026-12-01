# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""
Reward term functions for MyoSuite environments.

All functions receive an EnvAccessor and a task_state dict, and return
a dict with scalar reward components plus boolean "solved" and "done" flags.
The native array type (numpy / jax.Array / torch.Tensor) is determined by
the backend.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from myosuite.core.terms._array import xp_asarray as _xp_asarray

if TYPE_CHECKING:
    from myosuite.core.protocols import EnvAccessor

# ---------------------------------------------------------------------------
# Named constants — avoids magic numbers in reward computations below.
# These match the values used in published MyoChallenge baselines; changing
# them will alter reward scale and trained-policy behaviour.
# ---------------------------------------------------------------------------

# ── pose_reward ──────────────────────────────────────────────────────────────
_POSE_BONUS_FAR_MULTIPLIER: float = 1.5  # secondary bonus at 1.5× threshold
_POSE_PENALTY_THRESHOLD: float = 2 * math.pi  # penalise wraps > one full rotation

# ── reach_reward ─────────────────────────────────────────────────────────────
_REACH_BONUS_FAR_MULTIPLIER: float = 2.0  # secondary bonus at 2× threshold

# ── locomotion / walk_env_reward ──────────────────────────────────────────────
_WALK_HIP_CENTER: float = 0.12  # physiological hip flexion center (+6.9 deg)
_WALK_HIP_AMPLITUDE: float = (
    0.44  # hip target amplitude (25.2 deg -> [-18.3, +32.1] deg)
)
_WALK_REF_ROT_SCALE: float = 5.0  # scaling for quaternion distance
_WALK_JOINT_ANGLE_SCALE: float = 5.0  # exp(-scale * mean |hip_angles|)
_WALK_LIMIT_BUFFER_FRAC: float = 0.10  # soft nociceptive buffer fraction of ROM
_WALK_LIMIT_MAX_RAD: float = 0.09  # max soft end-range buffer (~5.2 deg)
_WALK_LIMIT_MIN_SCALE: float = 0.05  # min rad denominator for narrow-ROM joints
_WALK_ANKLE_EQUINUS_RAD: float = 0.35  # excess plantarflexion threshold (20.1 deg)
_WALK_MTP_CURL_RAD: float = 0.09  # excess toe-curling threshold (5.2 deg)
_WALK_STRIDE_LEAD_M: float = (
    0.10  # required alternating foot-lead ahead of trail foot (m)
)
_WALK_MIN_STRIDE_SPEED: float = (
    0.20  # min commanded planar speed (m/s) before stride alternation applies
)
_WALK_NOMINAL_SPEED: float = (
    1.20  # nominal walking speed (m/s) for full _WALK_STRIDE_LEAD_M
)
_WALK_STRIDE_PHASE_LAG: float = (
    0.125  # swing lag so active windows (0, 0.25) & (0.5, 0.75) match cos(2*pi*phase)
)
_WALK_STRIDE_PHASE_GATE: float = math.sqrt(
    0.5
)  # cos(pi/4): zero gate at phase = 0, 0.25, 0.5, 0.75
WALK_DEFAULT_RWD_KEYS_AND_WEIGHTS: dict[str, float] = {
    "vel_reward": 8.0,
    "done": -100.0,
    "cyclic_hip": -10.0,
    "ref_rot": 10.0,
    "joint_angle_rew": 5.0,
    "joint_discomfort": -12.0,
    "posture_discomfort": -8.0,
    "gait_asymmetry": -10.0,
    "muscle_effort": -0.5,
}
WALK_MAX_SOLVED_DISCOMFORT: float = (
    0.5  # max joint_discomfort allowed to count as on_target
)

# ── heading_reward ───────────────────────────────────────────────────────────
_HEADING_FALL_HEIGHT: float = 0.7  # pelvis z (m) below which the agent has fallen
_HEADING_FALL_PENALTY: float = 1.0  # dense reward subtracted on fall


def _maybe_item(value: Any) -> Any:
    """Convert scalar NumPy arrays to Python scalars without syncing GPU tensors."""

    if isinstance(value, np.ndarray | np.generic) and np.ndim(value) == 0:
        return value.item()
    return value


def pose_reward(
    accessor: EnvAccessor,
    task_state: dict[str, Any],
    pose_thd: float = 0.35,
    far_thd: float = _POSE_PENALTY_THRESHOLD,
    **kwargs: Any,
) -> dict[str, Any]:
    """Reward for reaching a target joint configuration.

    Returns a negative distance reward plus discrete bonuses for being
    within threshold and a penalty for wildly out-of-range poses. A target
    shorter than ``qpos`` covers the leading ``qpos`` entries only.

    Args:
        accessor: Environment state accessor.
        task_state: Must contain ``"target_angles"`` — target joint positions.
        pose_thd: Distance threshold (radians) for the bonus reward.
        far_thd: Distance above which the penalty applies and the episode ends.
        **kwargs: Unused extra keyword arguments.

    Returns:
        Dict with keys: ``pose``, ``bonus``, ``penalty``, ``dense``,
        ``solved`` (bool scalar), ``done`` (bool scalar).
    """
    xp = accessor.array_module()
    target = task_state["target_angles"]
    qpos = accessor.joint_pos()[..., : np.shape(target)[-1]]
    dist = xp.linalg.norm(target - qpos, axis=-1)
    pose = -dist
    bonus = 1.0 * (dist < pose_thd) + 1.0 * (
        dist < _POSE_BONUS_FAR_MULTIPLIER * pose_thd
    )
    penalty = -1.0 * (dist > far_thd)
    dense = pose + bonus + penalty
    return {
        "pose": pose,
        "bonus": bonus,
        "penalty": penalty,
        "dense": dense,
        "solved": dist < pose_thd,
        "done": dist > far_thd,
    }


def reach_reward(
    accessor: EnvAccessor,
    task_state: dict[str, Any],
    reach_thd: float = 0.05,
    **kwargs: Any,
) -> dict[str, Any]:
    """Reward for moving a fingertip close to a target position.

    Args:
        accessor: Environment state accessor.
        task_state: Must contain ``"target_pos"`` (shape (3,)) and
            ``"tip_site_ids"`` for the end-effector sites.
        reach_thd: Distance threshold (metres) for the bonus reward.
        **kwargs: Unused extra keyword arguments.

    Returns:
        Dict with keys: ``reach``, ``bonus``, ``dense``, ``solved``, ``done``.
    """
    xp = accessor.array_module()
    tip_pos = accessor.site_xpos(task_state["tip_site_ids"])
    # Mean over the site axis only, so a leading env-batch axis is kept
    if tip_pos.ndim > 1:
        tip_pos = xp.mean(tip_pos, axis=-2)
    dist = xp.linalg.norm(task_state["target_pos"] - tip_pos, axis=-1)
    reach = -dist
    bonus = 1.0 * (dist < reach_thd) + 1.0 * (
        dist < _REACH_BONUS_FAR_MULTIPLIER * reach_thd
    )
    dense = reach + bonus
    return {
        "reach": reach,
        "bonus": bonus,
        "dense": dense,
        "solved": dist < reach_thd,
        "done": False,
    }


def _act_mag(xp: Any, act: Any, zero_ref: Any) -> Any:
    """Normalized L2 muscle activation magnitude ``||act||_2 / na``."""
    na = act.shape[-1] if getattr(act, "ndim", 0) > 0 else 0
    return xp.linalg.norm(act, axis=-1) / na if na else 0.0 * zero_ref


def multi_site_reach_reward(
    accessor: EnvAccessor,
    task_state: dict[str, Any],
    far_th: float = 0.35,
    **kwargs: Any,
) -> dict[str, Any]:
    """``ReachEnvV0`` reward: reach several tip sites to their targets.

    Thresholds scale with the number of sites ``k``: ``near = 0.0125 k`` and
    ``far = far_th k``; the far penalty/termination is only active once
    ``task_state["penalty_active"]`` is true (CPU: after two control steps).

    Args:
        accessor: Environment state accessor.
        task_state: ``"tip_site_ids"`` (k site ids), ``"target_pos"`` (flattened
            ``3k`` target positions, same order), ``"penalty_active"`` (bool).
        far_th: Per-site distance above which the episode fails.
        **kwargs: Unused extra keyword arguments.

    Returns:
        Dict with ``reach``, ``bonus``, ``act_reg``, ``penalty``, ``sparse``,
        ``solved`` and ``done``.
    """
    xp = accessor.array_module()
    n_sites = len(task_state["tip_site_ids"])
    tip = accessor.site_xpos(task_state["tip_site_ids"])
    tip = tip.reshape(*tip.shape[:-2], 3 * n_sites)
    dist = xp.linalg.norm(task_state["target_pos"] - tip, axis=-1)
    act_mag = _act_mag(xp, accessor.muscle_act(), dist)
    near = n_sites * 0.0125
    far = xp.where(
        _xp_asarray(
            xp, task_state["penalty_active"], device=getattr(dist, "device", None)
        ),
        far_th * n_sites,
        float("inf"),
    )
    return {
        "reach": -1.0 * dist,
        "bonus": 1.0 * (dist < 2 * near) + 1.0 * (dist < near),
        "act_reg": -1.0 * act_mag,
        "penalty": -1.0 * (dist > far),
        "sparse": -1.0 * dist,
        "solved": dist < near,
        "done": dist > far,
    }


def leg_reach_reward(
    accessor: EnvAccessor,
    task_state: dict[str, Any],
    far_th: float = 0.35,
    **kwargs: Any,
) -> dict[str, Any]:
    """``LegReachEnvV0`` reward: reach tip sites while standing still.

    Like :func:`multi_site_reach_reward` but with ``near = 0.05 k`` and a velocity
    term: ``reach = 10 - dist - 10 * ||qvel * dt||`` and ``act_reg = -100 * |act|``.

    Args:
        accessor: Environment state accessor.
        task_state: ``"tip_site_ids"`` (k site ids), ``"target_pos"`` (flattened
            ``3k`` target positions, same order), ``"penalty_active"`` (bool).
        far_th: Per-site distance above which the episode fails.
        **kwargs: Unused extra keyword arguments.

    Returns:
        Dict with ``reach``, ``bonus``, ``act_reg``, ``penalty``, ``sparse``,
        ``solved`` and ``done``.
    """
    xp = accessor.array_module()
    n_sites = len(task_state["tip_site_ids"])
    tip = accessor.site_xpos(task_state["tip_site_ids"])
    tip = tip.reshape(*tip.shape[:-2], 3 * n_sites)
    dist = xp.linalg.norm(task_state["target_pos"] - tip, axis=-1)
    vel_dist = xp.linalg.norm(accessor.joint_vel() * accessor.dt(), axis=-1)
    act_mag = _act_mag(xp, accessor.muscle_act(), dist)
    near = n_sites * 0.05
    far = xp.where(
        _xp_asarray(
            xp, task_state["penalty_active"], device=getattr(dist, "device", None)
        ),
        far_th * n_sites,
        float("inf"),
    )
    return {
        "reach": 10.0 - 1.0 * dist - 10.0 * vel_dist,
        "bonus": 1.0 * (dist < 2 * near) + 1.0 * (dist < near),
        "act_reg": -100.0 * act_mag,
        "penalty": -1.0 * (dist > far),
        "sparse": -1.0 * dist,
        "solved": dist < near,
        "done": dist > far,
    }


# Locomotion tasks count as solved while the body is upright and its planar velocity
# is within this many m/s of the commanded velocity.
LOCOMOTION_VEL_TOL = 0.5


def locomotion_solved(
    xp: Any,
    vel_error: Any,
    fallen: Any,
    joint_discomfort: Any | None = None,
    max_discomfort: float = WALK_MAX_SOLVED_DISCOMFORT,
) -> Any:
    """On-target flag of locomotion tasks: upright, velocity-tracking, and pain-bounded.

    It is ``on_target`` of the walk and directional tasks, whose ``solved`` is
    :func:`locomotion_sustained`. When *joint_discomfort* is supplied, pathological
    end-range stop-leaning gaits (``joint_discomfort >= max_discomfort``) are excluded.

    Args:
        xp: Array module (``numpy``, ``jax.numpy``, or ``torch``).
        vel_error: Norm of the planar velocity error (m/s).
        fallen: Whether the agent has fallen (bool or bool array).
        joint_discomfort: Optional per-step :func:`joint_limit_discomfort` value.
        max_discomfort: Upper bound on *joint_discomfort* for valid locomotion.

    Returns:
        Boolean scalar/array indicating whether the step is on target.
    """
    ok = xp.logical_and(vel_error < LOCOMOTION_VEL_TOL, xp.logical_not(fallen))
    if joint_discomfort is not None:
        ok = xp.logical_and(ok, joint_discomfort < max_discomfort)
    return ok


# The walk tasks are solved once :func:`locomotion_solved` has held on every control
# step of this many seconds.
LOCOMOTION_SOLVED_WINDOW_S = 1.0


def locomotion_streak(steps: Any, on_target: Any) -> Any:
    """Count the consecutive control steps on which :func:`locomotion_solved` held.

    Args:
        steps: The count up to the previous step (int or integer array), 0 after a reset.
        on_target: :func:`locomotion_solved` of this step (bool or bool array).

    Returns:
        ``steps + 1`` where *on_target*, else 0.
    """
    return (steps + 1) * on_target


def locomotion_sustained(
    steps: Any, dt: float, window_s: float = LOCOMOTION_SOLVED_WINDOW_S
) -> Any:
    """``solved`` flag of the walk tasks: on target for *window_s*.

    Args:
        steps: :func:`locomotion_streak` including this step.
        dt: Control step (s).
        window_s: Window (s); 0 gives the per-step flag.

    Returns:
        Whether *steps* covers the window (at least one step).
    """
    return steps >= max(1, math.ceil(window_s / dt - 1e-9))


def act_reg(
    accessor: EnvAccessor,
    task_state: dict[str, Any],
    weight: float = 1.0,
    **kwargs: Any,
) -> dict[str, Any]:
    """L2 regularisation penalty on muscle activations.

    Args:
        accessor: Environment state accessor.
        task_state: Unused; present for uniform call signature.
        weight: Scaling weight applied to the L2 norm.
        **kwargs: Unused extra keyword arguments.

    Returns:
        Dict with key ``act_reg`` (negative scalar).
    """
    xp = accessor.array_module()
    penalty = -weight * muscle_effort(xp, accessor.muscle_act())
    return {"act_reg": penalty, "dense": penalty, "solved": False, "done": False}


def movement_efficiency_reward(
    accessor: EnvAccessor,
    task_state: dict[str, Any],
    **kwargs: Any,
) -> dict[str, Any]:
    """Reward efficient muscle usage via ``1 - mean(normalized activation^2)``.

    Args:
        accessor: Environment state accessor.
        task_state: Unused shared task-state dict.
        **kwargs: Unused extra reward configuration values.

    Returns:
        Dict containing the scalar ``movement_efficiency`` reward and its
        matching ``dense`` contribution.
    """
    del task_state, kwargs
    xp = accessor.array_module()
    mean_squared_activation = muscle_effort(xp, accessor.muscle_act())
    efficiency = 1.0 - mean_squared_activation
    return {
        "movement_efficiency": efficiency,
        "mean_squared_activation": mean_squared_activation,
        "dense": efficiency,
        "solved": False,
        "done": False,
    }


def upright_posture_reward(
    accessor: EnvAccessor,
    task_state: dict[str, Any],
    upright_posture_threshold: float = 0.90,
    **kwargs: Any,
) -> dict[str, Any]:
    """Reward maintaining an upright torso posture.

    Args:
        accessor: Environment state accessor.
        task_state: Must contain ``"upright_posture"`` in ``[0, 1]``.
        **kwargs: Unused compatibility keys from task config.

    Returns:
        Dict with ``upright_posture`` and ``dense`` equal to the upright score.
    """
    del kwargs
    xp = accessor.array_module()
    ref_device = getattr(accessor.joint_pos(), "device", None)
    posture = _xp_asarray(
        xp,
        task_state.get("upright_posture", 0.0),
        dtype=getattr(xp, "float32", None),
        device=ref_device,
    )
    reward = posture - float(upright_posture_threshold)
    done = posture < float(upright_posture_threshold)
    return {
        "upright_posture": _maybe_item(posture),
        "dense": _maybe_item(reward),
        "solved": False,
        "done": _maybe_item(done),
    }


def heading_reward(
    accessor: EnvAccessor,
    task_state: dict[str, Any],
    heading_dir: tuple[float, float] = (0.0, 1.0),
    target_speed: float = 1.0,
    fall_height: float = _HEADING_FALL_HEIGHT,
    fall_penalty: float = _HEADING_FALL_PENALTY,
    **kwargs: Any,
) -> dict[str, Any]:
    """Reward tracking a commanded planar velocity ``target_speed * heading_dir``.

    Assumes the model's first joint is a ``freejoint`` so ``joint_vel()[..., :2]``
    is the root's world-frame horizontal velocity and ``joint_pos()[..., 2]`` is
    its height, used for fall detection.

    Args:
        accessor: Environment state accessor.
        task_state: Per-episode task state. If it carries ``heading_dir`` (set
            by a command-randomized ``reset_task``), it overrides the static
            ``heading_dir`` kwarg so the reward tracks the sampled command.
        heading_dir: Commanded unit direction ``(dx, dy)`` (fallback default).
        target_speed: Commanded speed (m/s) along ``heading_dir``.
        fall_height: Pelvis height (m) below which the agent is considered fallen.
        fall_penalty: Dense reward subtracted when fallen.
        **kwargs: Unused extra keyword arguments.

    Returns:
        Dict with keys: ``heading_tracking``, ``dense``, ``solved``, ``done``.
    """
    if isinstance(task_state, dict) and "heading_dir" in task_state:
        heading_dir = task_state["heading_dir"]
    xp = accessor.array_module()
    # Leading axes are batch axes (none on CPU, (N,) on mjlab).
    planar_vel = accessor.joint_vel()[..., :2]
    height = accessor.joint_pos()[..., 2]
    direction = _xp_asarray(
        xp,
        heading_dir,
        dtype=getattr(xp, "float32", None),
        device=getattr(planar_vel, "device", None),
    )
    target_vel = target_speed * direction
    sq_error = xp.sum((target_vel - planar_vel) ** 2, axis=-1)
    tracking = xp.exp(-sq_error)
    fallen = height < fall_height
    dense = tracking - fall_penalty * fallen
    vel_error = xp.sqrt(sq_error)
    return {
        "heading_tracking": _maybe_item(tracking),
        "dense": _maybe_item(dense),
        "solved": _maybe_item(locomotion_solved(xp, vel_error, fallen)),
        "done": _maybe_item(fallen),
    }


def joint_penalty(
    accessor: EnvAccessor,
    task_state: dict[str, Any],
    weight: float = 50.0,
    **kwargs: Any,
) -> dict[str, Any]:
    """Penalty for approaching joint range-of-motion limits.

    Args:
        accessor: Environment state accessor.
        task_state: Unused; present for uniform call signature.
        weight: Scaling weight for the penalty.
        **kwargs: Unused extra keyword arguments.

    Returns:
        Dict with key ``joint_penalty`` (non-positive scalar).
    """
    xp = accessor.array_module()
    qpos = accessor.joint_pos()
    lo, hi, limited = accessor.joint_limits()
    span = xp.where(limited, hi - lo, 0.0)
    margin = 0.05 * span
    # xp.clip(x, 0.0, None) is used in preference to xp.maximum(0.0, x) because
    # torch.maximum requires both arguments to be Tensors, while clip/clamp accept
    # a scalar min bound universally across numpy, jax, and torch.
    per_coord = xp.where(
        limited,
        xp.clip(lo + margin - qpos, 0.0, None)
        + xp.clip(qpos - (hi - margin), 0.0, None),
        0.0,
    )
    violation = xp.sum(per_coord, axis=-1)
    penalty = -weight * violation
    return {"joint_penalty": penalty, "dense": penalty, "solved": False, "done": False}


def joint_limit_discomfort(
    xp: Any,
    qpos: Any,
    lo: Any,
    hi: Any,
    limited: Any,
    *,
    buffer_frac: float = _WALK_LIMIT_BUFFER_FRAC,
    max_buffer_rad: float = _WALK_LIMIT_MAX_RAD,
    min_scale_rad: float = _WALK_LIMIT_MIN_SCALE,
) -> Any:
    """Smooth linear+quadratic nociceptive pain cost near/beyond limited scalar joint stops.

    Consumes per-coordinate ``(lo, hi, limited)`` arrays matching ``accessor.joint_limits()``
    (with any coupled follower or non-task coordinates cleared in *limited* so discomfort is
    measured strictly on independent task DOFs). Joints whose lower or upper anatomical stop
    sits at ``0`` (such as ``knee_angle`` stance extension under ``[0, +2.09]`` or ``[-2.53, 0]``
    conventions) use zero interior buffer on that ``0`` bound so full ``0`` stance extension is
    pain-free while hyperextension past ``0`` is penalized.

    Args:
        xp: Array module (``numpy``, ``jax.numpy``, or ``torch``).
        qpos: Joint positions of shape ``(..., nq)``.
        lo: Per-coordinate lower limits of shape ``(nq,)``.
        hi: Per-coordinate upper limits of shape ``(nq,)``.
        limited: Per-coordinate boolean mask of active independent limited joints, ``(nq,)``.
        buffer_frac: Fraction of joint ROM used as soft interior nociceptive buffer.
        max_buffer_rad: Cap on the interior soft buffer width (radians).
        min_scale_rad: Minimum normalization scale (radians) for narrow-ROM joints.

    Returns:
        Non-negative scalar/array of mean end-range discomfort across active *limited* DOFs.
    """
    span = xp.where(limited, xp.clip(hi - lo, 1e-6, None), 1.0)
    buf = xp.where(limited, xp.clip(buffer_frac * span, 0.0, max_buffer_rad), 0.0)
    m_lo = xp.where(xp.logical_and(limited, xp.abs(lo) >= 1e-4), buf, 0.0)
    m_hi = xp.where(xp.logical_and(limited, xp.abs(hi) >= 1e-4), buf, 0.0)
    u_lo = xp.clip((lo + m_lo) - qpos, 0.0, None) / xp.clip(m_lo, min_scale_rad, None)
    u_hi = xp.clip(qpos - (hi - m_hi), 0.0, None) / xp.clip(m_hi, min_scale_rad, None)
    u = xp.where(limited, u_lo + u_hi, 0.0)
    denom = xp.clip(xp.sum(1.0 * limited, axis=-1), 1.0, None)
    return xp.sum(u + xp.square(u), axis=-1) / denom


def locomotion_posture_discomfort(
    xp: Any,
    qpos: Any,
    *,
    posture_indices: tuple[int, ...] = (),
    ankle_indices: tuple[int, ...] = (),
    mtp_indices: tuple[int, ...] = (),
    ankle_equinus_rad: float = _WALK_ANKLE_EQUINUS_RAD,
    mtp_curl_rad: float = _WALK_MTP_CURL_RAD,
    ankle_plantar_sign: float | tuple[float, ...] = -1.0,
    mtp_curl_sign: float | tuple[float, ...] = 1.0,
) -> Any:
    """Non-saturating quadratic posture, equinus foot-drop, and curled-toe discomfort.

    Provides non-vanishing restoring gradients on frontal/transverse posture DOFs
    (e.g. hip adduction/rotation and subtalar inversion/eversion) as well as excess
    ankle plantarflexion (equinus) and metatarsophalangeal toe curling.

    Args:
        xp: Array module (``numpy``, ``jax.numpy``, or ``torch``).
        qpos: Joint positions of shape ``(..., nq)``.
        posture_indices: ``qpos`` indices penalized quadratically around ``0`` rad.
        ankle_indices: ``qpos`` indices of sagittal ankle joints.
        mtp_indices: ``qpos`` indices of toe/MTP joints.
        ankle_equinus_rad: Plantarflexion deadzone (rad) before quadratic equinus cost.
        mtp_curl_rad: Toe-flexion deadzone (rad) before quadratic toe-curl cost.
        ankle_plantar_sign: Scalar or per-joint tuple mapping ``qpos`` to plantarflexion
            (``-1.0`` on ``myolegs``).
        mtp_curl_sign: Scalar or per-joint tuple mapping ``qpos`` to toe curling (``+1.0``
            on ``myolegs``, ``-1.0`` on models whose ``+z`` MTP axis makes ``+qpos`` dorsiflexion).

    Returns:
        Non-negative scalar/array of posture and distal foot discomfort.
    """
    zero = 0.0 * qpos[..., 0]
    posture_sq = (
        sum(xp.square(qpos[..., i]) for i in posture_indices) / len(posture_indices)
        if posture_indices
        else zero
    )
    a_signs = (
        ankle_plantar_sign
        if isinstance(ankle_plantar_sign, tuple | list)
        else (float(ankle_plantar_sign),) * len(ankle_indices)
    )
    equinus_sq = (
        sum(
            xp.square(xp.clip(s * qpos[..., i] - ankle_equinus_rad, 0.0, None))
            for i, s in zip(ankle_indices, a_signs, strict=True)
        )
        / len(ankle_indices)
        if ankle_indices
        else zero
    )
    m_signs = (
        mtp_curl_sign
        if isinstance(mtp_curl_sign, tuple | list)
        else (float(mtp_curl_sign),) * len(mtp_indices)
    )
    mtp_curl_sq = (
        sum(
            xp.square(xp.clip(s * qpos[..., i] - mtp_curl_rad, 0.0, None))
            for i, s in zip(mtp_indices, m_signs, strict=True)
        )
        / len(mtp_indices)
        if mtp_indices
        else zero
    )
    return posture_sq + equinus_sq + mtp_curl_sq


def bilateral_stride_asymmetry(
    xp: Any,
    feet_rel_positions: Any,
    phase: Any,
    *,
    forward_axis: int = 1,
    forward_sign: float = -1.0,
    forward_xy: tuple[float, float] | None = None,
    min_lead_m: float = _WALK_STRIDE_LEAD_M,
    phase_lag: float = 0.0,
    phase_gate: float = 0.5,
) -> Any:
    """Phase-gated bilateral foot-lead alternation cost against asymmetric scooter gaits.

    Penalizes gaits in which one leg remains parked behind the pelvis while the other
    does all stepping. Requires the right foot to lead the left foot by at least
    *min_lead_m* when ``cos(2*pi*(phase - phase_lag)) > phase_gate`` and the left foot
    to lead the right foot when ``cos(2*pi*(phase - phase_lag)) < -phase_gate``.

    Args:
        xp: Array module (``numpy``, ``jax.numpy``, or ``torch``).
        feet_rel_positions: ``(left_rel_pelvis, right_rel_pelvis)`` array of shape
            ``(..., 2, 3)`` or flattened ``(..., 6)``.
        phase: Normalized gait phase in ``[0, 1)`` (scalar or ``(...,)`` / ``(..., 1)``).
        forward_axis: World coordinate axis along nominal progression when *forward_xy* is ``None``.
        forward_sign: Sign along *forward_axis* when *forward_xy* is ``None``.
        forward_xy: Optional 2-D unit world progression vector ``(dx, dy)`` overriding
            *forward_axis* / *forward_sign* for arbitrary planar headings.
        min_lead_m: Required alternating forward foot separation (m) at peak swing/strike.
        phase_lag: Cycle fraction in ``[0, 1)`` shifting expected foot-lead peak relative to
            ``phase = 0`` (e.g. ``0.125`` with ``phase_gate = sqrt(0.5)`` gates right-foot lead
            within ``phase in (0, 0.25)`` and left-foot lead within ``(0.5, 0.75)``).
        phase_gate: Threshold in ``[0, 1)`` on ``±cos(2*pi*(phase - phase_lag))`` activating each check.

    Returns:
        Non-negative scalar/array penalizing missing alternating foot lead.
    """
    batch_shape = (
        feet_rel_positions.shape[:-2]
        if feet_rel_positions.shape[-1] == 3
        else feet_rel_positions.shape[:-1]
    )
    feet_3d = xp.reshape(feet_rel_positions, (*batch_shape, 2, 3))
    if forward_xy is not None:
        dx, dy = float(forward_xy[0]), float(forward_xy[1])
        fwd_l = dx * feet_3d[..., 0, 0] + dy * feet_3d[..., 0, 1]
        fwd_r = dx * feet_3d[..., 1, 0] + dy * feet_3d[..., 1, 1]
    else:
        fwd_l = forward_sign * feet_3d[..., 0, forward_axis]
        fwd_r = forward_sign * feet_3d[..., 1, forward_axis]
    lead_r_minus_l = fwd_r - fwd_l
    if getattr(phase, "ndim", 0) == len(batch_shape) + 1 and phase.shape[-1] == 1:
        phase = phase[..., 0]
    gate_scale = 0.5 / max(1.0 - phase_gate, 1e-6)
    if hasattr(phase, "shape"):
        cos_p = xp.cos((phase - phase_lag) * (2.0 * math.pi))
        gate_r = gate_scale * xp.clip(cos_p - phase_gate, 0.0, None)
        gate_l = gate_scale * xp.clip(-cos_p - phase_gate, 0.0, None)
    else:
        cos_f = math.cos((float(phase) - phase_lag) * (2.0 * math.pi))
        gate_r = gate_scale * max(cos_f - phase_gate, 0.0)
        gate_l = gate_scale * max(-cos_f - phase_gate, 0.0)
    miss_r = xp.clip(min_lead_m - lead_r_minus_l, 0.0, None)
    miss_l = xp.clip(min_lead_m + lead_r_minus_l, 0.0, None)
    return gate_r * (miss_r + xp.square(miss_r)) + gate_l * (miss_l + xp.square(miss_l))


def muscle_effort(xp: Any, act: Any) -> Any:
    """Muscle-count-invariant metabolic activation-squared effort ``mean(act^2)``.

    Args:
        xp: Array module (``numpy``, ``jax.numpy``, or ``torch``).
        act: Muscle activation array of shape ``(..., na)``.

    Returns:
        Mean squared activation across the trailing actuator dimension, or zeros if ``na == 0``.
    """
    if getattr(act, "ndim", 0) == 0:
        return 0.0 * act
    if act.shape[-1] == 0:
        return 0.0 * xp.sum(act, axis=-1)
    return xp.mean(xp.square(act), axis=-1)


def walk_env_reward(
    accessor: EnvAccessor,
    task_state: dict[str, Any],
    *,
    hip_flex_indices: tuple[int, int],
    hip_angle_indices: tuple[int, int, int, int],
    target_rot: Any,
    target_vel: tuple[float, float] = (0.0, 1.2),
    min_height: float = 0.8,
    max_rot: float = 0.8,
    com_height_index: int | None = None,
    com_vel_indices: tuple[int, int] | None = None,
    subtalar_indices: tuple[int, ...] = (),
    ankle_indices: tuple[int, ...] = (),
    mtp_indices: tuple[int, ...] = (),
    ankle_plantar_sign: float | tuple[float, ...] = -1.0,
    mtp_curl_sign: float | tuple[float, ...] = 1.0,
) -> dict[str, Any]:
    """Backend-agnostic WalkEnvV0 reward with biomechanical discomfort and symmetry terms.

    Combines forward COM velocity tracking, upright root orientation, physiological
    cyclic hip tracking, nociceptive joint-stop discomfort (:func:`joint_limit_discomfort`),
    frontal/transverse and distal foot posture regularisation
    (:func:`locomotion_posture_discomfort`), bilateral alternating foot lead
    (:func:`bilateral_stride_asymmetry`), and metabolic muscle effort (:func:`muscle_effort`).

    Args:
        accessor: Environment state accessor (CPU, MJX, or mjlab).
        task_state: Task state dictionary containing ``"qpos"``, ``"height"`` (or
            ``"height_like"``), ``"com_vel"``, and optional ``"phase_var"``,
            ``"feet_rel_positions"``, ``"act"``, and ``"joint_limits"``
            (``(lo, hi, limited)`` pre-masked to independent lower-limb joints; when
            omitted, falls back to unmasked ``accessor.joint_limits()``, which includes
            any coupled follower or upper-body limited joints on the accessor).
        hip_flex_indices: ``(hip_flexion_l, hip_flexion_r)`` indices into ``qpos``.
        hip_angle_indices: ``(hip_adduction_l, hip_adduction_r, hip_rotation_l, hip_rotation_r)``
            indices into ``qpos``.
        target_rot: Target root quaternion of shape ``(4,)``.
        target_vel: ``(target_x_vel, target_y_vel)`` in m/s.
        min_height: Minimum COM height before fall termination.
        max_rot: Maximum lateral sway component before fall termination.
        com_height_index: Optional index into ``task_state["height_like"]``.
        com_vel_indices: Optional ``(ix, iy)`` indices into ``task_state["com_vel"]``.
        subtalar_indices: Optional ``qpos`` indices of subtalar inversion/eversion joints.
        ankle_indices: Optional ``qpos`` indices of sagittal ankle joints.
        mtp_indices: Optional ``qpos`` indices of toe/MTP joints.
        ankle_plantar_sign: Scalar or per-joint sign mapping ``ankle_indices`` to plantarflexion.
        mtp_curl_sign: Scalar or per-joint sign mapping ``mtp_indices`` to toe curling.

    Returns:
        Dict with ``vel_reward``, ``done``, ``solved``, ``cyclic_hip``, ``ref_rot``,
        ``joint_angle_rew``, ``joint_discomfort``, ``posture_discomfort``,
        ``gait_asymmetry``, ``muscle_effort``, ``act_mag``, and ``dense``.
    """
    xp = accessor.array_module()

    # Leading axes are batch axes (none on CPU, (N,) on mjlab).
    com_vel = task_state["com_vel"]
    ix, iy = com_vel_indices if com_vel_indices is not None else (0, 1)
    vx, vy = com_vel[..., ix], com_vel[..., iy]

    target_x_vel, target_y_vel = target_vel
    vel_reward = xp.exp(-xp.square(target_y_vel - vy)) + xp.exp(
        -xp.square(target_x_vel - vx)
    )

    if com_height_index is None:
        height = task_state["height"]
    else:
        height = task_state["height_like"][..., com_height_index]

    # Rotation condition from the root quaternion qpos[3:7]:
    # Legacy v0 leg models place -90 deg z on qpos[3:7] (|target_rot[3]| > 0.5), so
    # local +x faces -y and lateral sway is R[0, 0] = 1 - 2 * (qy^2 + qz^2).
    # Composed v1 models carry the -90 deg z inside "Full Body" (|target_rot[3]| <= 0.5),
    # so local -y faces -y and lateral sway is -R[0, 1] = 2 * (qw * qz - qx * qy).
    qpos = task_state["qpos"]
    quat = qpos[..., 3:7]
    qw, qx, qy, qz = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    target_rot_arr = _xp_asarray(xp, target_rot)
    if getattr(xp, "__name__", "") == "torch":
        target_rot_arr = target_rot_arr.to(quat)
    r_lat = xp.where(
        xp.abs(target_rot_arr[..., 3]) > 0.5,
        1.0 - 2.0 * (qy * qy + qz * qz),
        2.0 * (qw * qz - qx * qy),
    )
    done = xp.logical_or(height < min_height, xp.abs(r_lat) > max_rot)

    # Physiological cyclic hip target in [-18.3 deg, +32.1 deg] (inside [-30, +120] stops).
    phase = task_state.get("phase_var", 0.0)
    if getattr(phase, "ndim", 0) == qpos.ndim and phase.shape[-1] == 1:
        phase = phase[..., 0]
    if hasattr(phase, "shape"):
        two_pi_phase = phase * (2.0 * math.pi)
        des_l = _WALK_HIP_CENTER + _WALK_HIP_AMPLITUDE * xp.cos(two_pi_phase + math.pi)
        des_r = _WALK_HIP_CENTER + _WALK_HIP_AMPLITUDE * xp.cos(two_pi_phase)
    else:
        two_pi_f = float(phase) * (2.0 * math.pi)
        des_l = _WALK_HIP_CENTER + _WALK_HIP_AMPLITUDE * math.cos(two_pi_f + math.pi)
        des_r = _WALK_HIP_CENTER + _WALK_HIP_AMPLITUDE * math.cos(two_pi_f)
    hip_flex_l_idx, hip_flex_r_idx = hip_flex_indices
    err_sq = xp.square(des_l - qpos[..., hip_flex_l_idx]) + xp.square(
        des_r - qpos[..., hip_flex_r_idx]
    )
    cyclic_hip = xp.sqrt(err_sq) + 0.5 * err_sq

    # Ref rotation reward.
    ref_rot = xp.exp(
        -xp.linalg.norm(_WALK_REF_ROT_SCALE * (quat - target_rot_arr), axis=-1)
    )

    # Joint angle reward: exp(-5 * mean |hip adduction/rotation|).
    hip_angle_mag = sum(xp.abs(qpos[..., i]) for i in hip_angle_indices) / len(
        hip_angle_indices
    )
    joint_angle_rew = xp.exp(-_WALK_JOINT_ANGLE_SCALE * hip_angle_mag)

    # Reusable biomechanical locomotion discomfort, stride alternation, and effort terms.
    limits = task_state.get("joint_limits")
    if limits is None and hasattr(accessor, "joint_limits"):
        limits = accessor.joint_limits()
    joint_discomfort = (
        joint_limit_discomfort(xp, qpos, *limits)
        if limits is not None
        else 0.0 * vel_reward
    )
    posture_discomfort = locomotion_posture_discomfort(
        xp,
        qpos,
        posture_indices=(*hip_angle_indices, *subtalar_indices),
        ankle_indices=ankle_indices,
        mtp_indices=mtp_indices,
        ankle_plantar_sign=ankle_plantar_sign,
        mtp_curl_sign=mtp_curl_sign,
    )
    feet_rel = task_state.get("feet_rel_positions")
    cmd_speed = math.hypot(float(target_x_vel), float(target_y_vel))
    if feet_rel is not None and cmd_speed >= _WALK_MIN_STRIDE_SPEED:
        # WalkEnvV0 com_vel = -world_vel[:2], so target_vel=(tx, ty) commands (-tx, -ty) in world (x, y).
        fwd_xy = (-float(target_x_vel) / cmd_speed, -float(target_y_vel) / cmd_speed)
        lead_m = _WALK_STRIDE_LEAD_M * min(cmd_speed / _WALK_NOMINAL_SPEED, 1.0)
        gait_asymmetry = bilateral_stride_asymmetry(
            xp,
            feet_rel,
            phase,
            forward_xy=fwd_xy,
            min_lead_m=lead_m,
            phase_lag=_WALK_STRIDE_PHASE_LAG,
            phase_gate=_WALK_STRIDE_PHASE_GATE,
        )
    else:
        gait_asymmetry = 0.0 * vel_reward
    act = task_state.get("act")
    if act is None:
        act = accessor.muscle_act()
    na = act.shape[-1] if getattr(act, "ndim", 0) > 0 else 0
    effort = muscle_effort(xp, act) if na else 0.0 * vel_reward
    act_mag = _act_mag(xp, act, vel_reward)

    done_flag = 1.0 * done
    w = WALK_DEFAULT_RWD_KEYS_AND_WEIGHTS
    dense = (
        w["vel_reward"] * vel_reward
        + w["done"] * done_flag
        + w["cyclic_hip"] * cyclic_hip
        + w["ref_rot"] * ref_rot
        + w["joint_angle_rew"] * joint_angle_rew
        + w["joint_discomfort"] * joint_discomfort
        + w["posture_discomfort"] * posture_discomfort
        + w["gait_asymmetry"] * gait_asymmetry
        + w["muscle_effort"] * effort
    )
    return {
        "vel_reward": vel_reward,
        "done": done_flag,
        "solved": dense > float("inf"),
        "cyclic_hip": cyclic_hip,
        "ref_rot": ref_rot,
        "joint_angle_rew": joint_angle_rew,
        "joint_discomfort": joint_discomfort,
        "posture_discomfort": posture_discomfort,
        "gait_asymmetry": gait_asymmetry,
        "muscle_effort": effort,
        "act_mag": act_mag,
        "dense": dense,
    }
