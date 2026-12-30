# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""Residual reduction: make a motion consistent with its ground reactions.

Retargeted or noisy kinematics need residuals on the free root, external loads that
neither contacts nor muscles supply. :func:`residual_reduction` has the two steps of
OpenSim's Residual Reduction Algorithm (RRA):

1. :func:`adjust_mass_properties` shifts one body's mass centre and scales the subject's
   masses so that the mean residual moments about the horizontal axes and the mean
   vertical residual force vanish, the loads held fixed.
2. The root is simulated again. Its acceleration tracks the input motion and changes so
   that only ``residual_fraction`` of the residuals remains.

Step 2 differs from OpenSim's (Delp et al. 2007, https://doi.org/10.1109/TBME.2007.901024).
OpenSim tracks all coordinates and penalises the residual actuators in an optimization, so
the joints change too. Here the joints keep the input motion, and the root's equation of
motion gives the change directly. No muscle takes part.

::

    res = residual_reduction(model, kinematics, external_qfrc=grf_qfrc)
    res.adjustment.model, res.kinematics  # adjusted model and motion for SO / CMC
    res.summary()  # residuals before and after, changes of the root and the feet

A residual force moves the root, a residual moment turns it. By default only the force
is reduced, since a turned root also turns the stance feet. Hicks et al. (2015,
https://doi.org/10.1115/1.4029304) recommend residual forces below 5 % of the measured net
external force and residual moments below 1 % of that force times the mass centre's height.

``external_qfrc`` holds measured ground reactions, e.g. from
:func:`~myosuite.biomechanics.opensim_grf.opensim_grf_to_qfrc`. Without them static
optimization estimates the contact forces. These carry any weight and any moment, so they
identify neither the total mass nor a mass centre, and step 1 would absorb retargeting
errors (an arm sweep, a foot above the floor) into the model. Step 1 is therefore off
without measured loads unless ``adjust_mass=True`` or ``adjust_com=True``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace

import mujoco
import numpy as np

from myosuite.biomechanics.inverse_dynamics import (
    ClipKinematics,
    inverse_dynamics,
    required_qfrc,
)
from myosuite.biomechanics.static_optimization import (
    StaticOptimizationConfig,
    StaticOptimizationError,
    StaticOptimizer,
)
from myosuite.core.body_scaling import scale_body_mass, shift_body_com
from myosuite.physics.quat_math import quat2mat, quat_diff_to_vel, rot_vec_quat

# Default bound of the mass-centre shift [m]: about 5 % of a 0.6 m trunk, the order of
# the disagreement between anthropometric tables for a trunk's mass centre. Larger
# shifts mostly absorb kinematic errors, not anthropometry.
MAX_COM_SHIFT = 0.03


@dataclass(frozen=True)
class MassAdjustment:
    """Adjusted mass properties, with the mean residuals before and after.

    Attributes:
        model: Model with the shifted mass centre and scaled masses.
        com_offset: ``(3,)`` shift of the body's mass centre in its frame [m].
        mass_change: Change of the subject's mass [kg].
        residual_before: ``(6,)`` mean root residual of the input model: world-frame
            force [N] and moment about the root's origin [N m].
        residual_after: ``(6,)`` mean root residual of the adjusted model.
        identified: Whether the motion determines all requested changes. Undetermined
            ones are left out, e.g. all of them for a falling subject.
        limited: Whether the bound cut the mass-centre shift.
    """

    model: mujoco.MjModel
    com_offset: np.ndarray
    mass_change: float
    residual_before: np.ndarray
    residual_after: np.ndarray
    identified: bool
    limited: bool


@dataclass(frozen=True)
class ResidualReductionConfig:
    """Settings of both steps.

    Attributes:
        body: Body whose mass centre is shifted.
        adjust_mass: Scale the subject's masses and inertias to remove the mean vertical
            residual force; ``None`` does so only for measured loads without *contacts*.
        adjust_com: Shift ``body``'s mass centre to remove the mean horizontal
            residual moments; ``None`` does so only for measured loads without *contacts*.
        max_com_shift: Bound of the mass-centre shift's length [m].
        residual_fraction: Fraction of the residuals to keep, in [0, 1]: one value, or a
            pair for the force and for the moment about the whole-body mass centre.
            The results report the moment about the root's origin.
            Approximate with estimated contact forces, which change with the motion.
        root_kp: Position gain of the root [1/s^2], critically damped. What pulls the root
            back is itself a residual, so the effective gain is ``residual_fraction *
            root_kp``. Lower values let the root depart further from the input.
        feet: Bodies whose stance shift and slip :meth:`ResidualReductionResult.summary`
            reports.
        contacts: Static optimization that estimates the contact forces. ``None``
            estimates them with ``StaticOptimizationConfig(contact_forces=True)``
            without *external_qfrc*, and not at all with it. An unsolved frame is an
            error whatever ``on_failure`` says, since it would alter all later frames.

    Raises:
        ValueError: If a value is outside its range or *contacts* estimates no contact
            forces.
    """

    body: str = "torso"
    adjust_mass: bool | None = None
    adjust_com: bool | None = None
    max_com_shift: float = MAX_COM_SHIFT
    residual_fraction: float | tuple[float, float] = (0.1, 1.0)
    root_kp: float = 100.0
    feet: tuple[str, ...] = ()
    contacts: StaticOptimizationConfig | None = None

    def __post_init__(self) -> None:
        fraction = np.asarray(self.residual_fraction, dtype=float)
        in_range = ((fraction >= 0) & (fraction <= 1)).all()
        if fraction.shape not in ((), (2,)) or not in_range:
            raise ValueError(
                "residual_fraction must be one value or a pair in [0, 1], "
                f"got {self.residual_fraction}"
            )
        if not self.root_kp > 0:
            raise ValueError(f"root_kp must be positive, got {self.root_kp}")
        if self.contacts is not None and not self.contacts.contact_forces:
            raise ValueError("contacts needs contact_forces=True")


@dataclass(frozen=True)
class ResidualReductionResult:
    """Adjusted model and motion, with the residuals before and after.

    Attributes:
        adjustment: Step 1, with the adjusted model.
        kinematics: Adjusted motion; only the root differs from the input.
        residual_before: ``(T, 6)`` root residual of the input motion: world-frame
            force [N] and moment about the root's origin [N m].
        residual_after: ``(T, 6)`` root residual of the adjusted motion and model.
        root_change: ``(T, 6)`` adjusted minus input root: world-frame translation [m]
            and rotation vector about the world axes [rad].
        feet: Per foot of ``config.feet``, ``(shift, slip)`` [m] from :func:`foot_slip`.
    """

    adjustment: MassAdjustment
    kinematics: ClipKinematics
    residual_before: np.ndarray
    residual_after: np.ndarray
    root_change: np.ndarray
    feet: dict[str, tuple[np.ndarray, np.ndarray]]

    def summary(self) -> dict[str, float]:
        """RMS and maximum of the residual norms and of the changes of the motion."""
        out = {
            "mass_change_kg": self.adjustment.mass_change,
            "com_shift_mm": 1e3 * float(np.linalg.norm(self.adjustment.com_offset)),
        }

        def stats(name: str, x: np.ndarray) -> None:
            out[f"{name}_rms"] = float(np.sqrt((x**2).mean())) if x.size else 0.0
            out[f"{name}_max"] = float(np.abs(x).max(initial=0.0))

        residuals = {"before": self.residual_before, "after": self.residual_after}
        for when, r in residuals.items():
            stats(f"force_{when}_N", np.linalg.norm(r[:, :3], axis=1))
            stats(f"moment_{when}_Nm", np.linalg.norm(r[:, 3:], axis=1))
        stats("root_mm", 1e3 * np.linalg.norm(self.root_change[:, :3], axis=1))
        for axis, angle in zip("xyz", self.root_change[:, 3:].T, strict=True):
            stats(f"root_rot_{axis}_deg", np.degrees(angle))
        for name, (shift, slip) in self.feet.items():
            stats(f"{name}_shift_mm", 1e3 * shift)
            stats(f"{name}_slip_mm", 1e3 * slip)
        return out


class _Root:
    """The free joint that carries *body* and the rest of the subject."""

    def __init__(self, model: mujoco.MjModel, body: str) -> None:
        self.body = int(model.body_rootid[model.body(body).id])
        joint = model.body_jntadr[self.body]
        if joint < 0 or model.jnt_type[joint] != int(mujoco.mjtJoint.mjJNT_FREE):
            raise ValueError(f"no free joint above body {body!r}")
        dof, pos = model.jnt_dofadr[joint], model.jnt_qposadr[joint]
        self.dofs, self.qpos = slice(dof, dof + 6), slice(pos, pos + 7)
        self.pos, self.quat = slice(pos, pos + 3), slice(pos + 3, pos + 7)

    def world(self, qpos: np.ndarray, qfrc: np.ndarray) -> np.ndarray:
        """``(..., 6)`` world force and moment about the root's origin.

        The free joint's generalized moment is in the body frame.
        """
        force, moment = np.split(qfrc[..., self.dofs], 2, axis=-1)
        moment = rot_vec_quat(moment, qpos[..., self.quat])
        return np.concatenate([force, moment], axis=-1)


def _up(model: mujoco.MjModel) -> np.ndarray:
    """Unit vector against gravity."""
    gravity = np.linalg.norm(model.opt.gravity)
    if not gravity:
        raise ValueError("Residual reduction needs gravity")
    return -model.opt.gravity / gravity


def adjust_mass_properties(
    model: mujoco.MjModel,
    kinematics: ClipKinematics,
    external_qfrc: np.ndarray,
    *,
    body: str = "torso",
    adjust_mass: bool = True,
    adjust_com: bool = True,
    max_shift: float = MAX_COM_SHIFT,
) -> MassAdjustment:
    """Mass-centre shift and mass scale that give zero mean residuals.

    A frame's root residual is its rows of ``M qacc + qfrc_bias - qfrc_passive -
    external_qfrc``. Three Gauss-Newton steps (finite-difference Jacobian) zero the mean
    world-frame residual moments about the horizontal axes (with *adjust_com*) and,
    with *adjust_mass*, the mean vertical residual force. If *max_shift* cuts the shift,
    the moments remain in part and the force is only nearly zero (``residual_after``).
    The body keeps its inertia about its mass centre. The masses and inertias of the
    subject, the body tree of the free joint above *body*, scale together, as OpenSim
    distributes a mass change. Muscles keep their strength.

    The Jacobian is expressed in units of the static, gravity-borne effect (all that
    OpenSim's step uses): the body's weight per metre of shift, and the subject's weight.
    Its singular values are near 1 for a supported subject and near 0 for a falling one,
    whose mass properties stay unknown. Directions below 0.5 are left out.

    Args:
        model: Compiled model with a free joint; it is not modified.
        kinematics: Motion to analyse.
        external_qfrc: ``(T, nv)`` contact and external generalized forces, held fixed.
        body: Body whose mass centre is shifted.
        adjust_mass: Scale the masses.
        adjust_com: Shift the mass centre; its length is limited to *max_shift*.
        max_shift: Bound of the mass-centre shift [m].

    Returns:
        The adjusted model, the changes and the mean residuals before and after.

    Raises:
        ValueError: If no free joint carries *body*, the model has no gravity,
            *body* has no mass to shift or was compiled as ``simple``, *max_shift* is
            negative, or *external_qfrc* is not finite, has the wrong shape or does not
            support the subject.
    """
    root, up, b = _Root(model, body), _up(model), model.body(body).id
    if not max_shift >= 0:
        raise ValueError(f"max_shift must not be negative, got {max_shift}")
    if not np.isfinite(external_qfrc).all():
        raise ValueError("external_qfrc must be finite")
    subject = np.flatnonzero(model.body_rootid == root.body)
    mass = model.body_mass[subject].sum()
    horizontal = np.linalg.svd(up[None])[2][1:]  # two unit vectors normal to up
    goals = np.flatnonzero([adjust_com, adjust_com, adjust_mass])
    free = np.flatnonzero([adjust_com] * 3 + [adjust_mass])

    def with_properties(x: np.ndarray) -> mujoco.MjModel:
        """Copy with the mass centre shifted by ``x[:3]`` and the masses times ``1 + x[3]``."""
        shifted = shift_body_com(model, b, x[:3]) if adjust_com else model
        return scale_body_mass(shifted, (1.0 + x[3]) * mass, bodies=subject)

    def mean_residual(adjusted: mujoco.MjModel) -> np.ndarray:
        k = kinematics
        tau = inverse_dynamics(
            adjusted, k.qpos, k.qvel, k.qacc, external_qfrc=external_qfrc
        )
        return root.world(k.qpos, tau).mean(axis=0)

    def error(x: np.ndarray) -> np.ndarray:
        mean = mean_residual(with_properties(x))
        return np.r_[horizontal @ mean[3:], up @ mean[:3]][goals]

    x, identified, limited = np.zeros(4), True, False
    unit = np.linalg.norm(model.opt.gravity) * np.r_[[model.body_mass[b]] * 3, mass]
    # Nearly linear: the shift enters the inertial moments squared.
    for _ in range(3 if len(free) else 0):
        g = error(x)
        jac = np.empty((len(g), len(free)))
        for i, k in enumerate(free):
            step = np.zeros(4)
            step[k] = 1e-3
            jac[:, i] = (error(x + step) - g) / (1e-3 * unit[k])
        u, s, vt = np.linalg.svd(jac, full_matrices=False)
        keep = s > 0.5
        x[free] -= vt[keep].T @ (u[:, keep].T @ g / s[keep]) / unit[free]
        length = np.linalg.norm(x[:3])
        identified, limited = bool(keep.all()), bool(length > max_shift)
        if limited:
            x[:3] *= max_shift / length
        if x[3] <= -1.0:
            raise ValueError("external_qfrc does not support the subject's weight")
    adjusted = with_properties(x) if len(free) else copy.deepcopy(model)
    return MassAdjustment(
        model=adjusted,
        com_offset=x[:3].copy(),
        mass_change=float(x[3] * mass),
        residual_before=mean_residual(model),
        residual_after=mean_residual(adjusted),
        identified=identified,
        limited=limited,
    )


class _Residuals:
    """Root residuals of single frames, with measured loads or estimated contacts."""

    def __init__(
        self,
        model: mujoco.MjModel,
        root: _Root,
        kinematics: ClipKinematics,
        external_qfrc: np.ndarray | None,
        contacts: StaticOptimizationConfig | None,
    ) -> None:
        self.root, self.reference = root, kinematics
        shape = kinematics.qvel.shape
        self.loads = np.zeros(shape)
        if external_qfrc is not None:
            self.loads = np.asarray(external_qfrc, dtype=np.float64)
        if self.loads.shape != shape:
            raise ValueError(f"external_qfrc must be {shape}, got {self.loads.shape}")
        self.optimizer = None
        self.model, self.data = model, mujoco.MjData(model)
        if contacts is not None:
            contacts = replace(contacts, on_failure="raise")
            self.optimizer = StaticOptimizer(model, contacts)
            self.model, self.data = self.optimizer.model, self.optimizer.data

    def _load(self, t: int, qpos: np.ndarray) -> np.ndarray:
        """Loads of frame *t* on the root at *qpos*: they act at fixed world points."""
        root, load, start = self.root, self.loads[t].copy(), self.reference.qpos[t]
        wrench = root.world(start, load)
        moment = wrench[3:] + np.cross(start[root.pos] - qpos[root.pos], wrench[:3])
        load[root.dofs] = np.r_[wrench[:3], quat2mat(qpos[root.quat]).T @ moment]
        return load

    def frame(
        self, t: int, qpos: np.ndarray, qvel: np.ndarray, qacc: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """World-frame residual about the root's origin, and all known loads ``(nv,)``.

        ``data`` then holds the positions and the inertia of *qpos*.
        """
        load = self._load(t, qpos)
        if self.optimizer is not None:
            try:
                res = self.optimizer.solve(qpos, qvel, qacc, load)
            except StaticOptimizationError as error:
                raise StaticOptimizationError(f"frame {t}: {error}") from error
            residual, load = res.reserve, load + res.contact_qfrc
        else:
            self.data.qpos[:], self.data.qvel[:] = qpos, qvel
            mujoco.mj_fwdPosition(self.model, self.data)
            mujoco.mj_fwdVelocity(self.model, self.data)
            residual = required_qfrc(self.model, self.data, qacc) - load
        return self.root.world(qpos, residual), load

    def clip(self, kinematics: ClipKinematics) -> tuple[np.ndarray, np.ndarray]:
        """``(T, 6)`` residuals and ``(T, nv)`` known loads of a motion."""
        k = kinematics
        frames = zip(k.qpos, k.qvel, k.qacc, strict=True)
        residual, load = zip(*(self.frame(t, *f) for t, f in enumerate(frames)))
        return np.array(residual), np.array(load)


def _simulate_root(
    residuals: _Residuals, fraction: float | tuple[float, float], kp: float
) -> ClipKinematics:
    """The root's motion that keeps *fraction* of its residuals, joints as given."""
    model, data, ref = residuals.model, residuals.data, residuals.reference
    root, body = residuals.root.dofs, residuals.root.body
    remove_force, remove_moment = 1.0 - np.broadcast_to(fraction, 2)
    qpos, qvel, qacc = ref.qpos.copy(), ref.qvel.copy(), ref.qacc.copy()
    error, step = np.empty(model.nv), np.empty(model.nv)
    inertia, last = np.empty((model.nv, model.nv)), np.zeros(6)
    for t in range(len(qpos)):
        mujoco.mj_differentiatePos(model, error, 1.0, qpos[t], ref.qpos[t])
        if not np.abs(error[root]).max() < 1.0:  # [m] and [rad]
            raise RuntimeError(
                f"the simulated root left the input motion at frame {t}; raise "
                "root_kp or residual_fraction"
            )
        # The two body frames differ by the tracking error, which is small here.
        rate = ref.qvel[t, root] - qvel[t, root]
        qacc[t, root] += kp * error[root] + 2.0 * np.sqrt(kp) * rate
        wrench, _ = residuals.frame(t, qpos[t], qvel[t], qacc[t])
        # With its joints given the body is rigid: a force at the mass centre only
        # translates it, the moment about the mass centre only rotates it.
        lever = np.cross(data.subtree_com[body] - data.xpos[body], wrench[:3])
        moment = remove_force * lever + remove_moment * (wrench[3:] - lever)
        local = data.xmat[body].reshape(3, 3).T @ moment
        mujoco.mj_fullM(model, data, inertia)
        qacc[t, root] -= np.linalg.solve(
            inertia[root, root], np.r_[remove_force * wrench[:3], local]
        )
        # Velocity Verlet for the departure from the input only, so kept residuals leave
        # the input unchanged. The next frame completes the velocity.
        half = 0.5 * ref.dt * (qacc[t, root] - ref.qacc[t, root])
        if t:
            qvel[t, root] += half - last
        last = half
        if t + 1 < len(qpos):
            departure = qvel[t, root] - ref.qvel[t, root] + half
            qvel[t + 1, root] = ref.qvel[t + 1, root] + departure + half
            mujoco.mj_differentiatePos(model, step, ref.dt, *ref.qpos[t : t + 2])
            step[root] += departure
            pose = qpos[t].copy()
            mujoco.mj_integratePos(model, pose, step, ref.dt)
            qpos[t + 1, residuals.root.qpos] = pose[residuals.root.qpos]
    return ClipKinematics(qpos=qpos, qvel=qvel, qacc=qacc, dt=ref.dt)


def _root_change(root: _Root, before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """``(T, 6)`` world-frame translation and rotation vector from *before* to *after*."""
    angle, axis = quat_diff_to_vel(before[:, root.quat], after[:, root.quat], 1.0)
    return np.hstack([(after - before)[:, root.pos], angle[:, None] * axis])


def foot_slip(
    model: mujoco.MjModel,
    before: np.ndarray,
    after: np.ndarray,
    body: str,
    *,
    stance: np.ndarray | None = None,
    height_tol: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """How far a stance foot moves and slides between two motions.

    A foot is on the floor where its height in *before* is within *height_tol* of
    its lowest height over the clip (or where *stance* says so). With ``d(t)`` the
    horizontal offset of *body*'s origin between the motions:

    * *shift* is ``|d(t)|`` over the stance frames, how far the foot is from where
      the input has it;
    * *slip* is, per stance phase, ``max |d(t) - d(t0)|`` from the phase's first frame,
      the movement a planted foot gains (a rolling foot's own motion is in both).

    Args:
        model: Compiled model.
        before: ``(T, nq)`` input positions.
        after: ``(T, nq)`` adjusted positions.
        body: Foot body name.
        stance: Optional ``(T,)`` boolean stance mask.
        height_tol: Stance height band above the lowest height [m].

    Returns:
        ``shift`` ``(n_stance_frames,)`` and ``slip`` ``(n_phases,)`` [m].

    Raises:
        ValueError: If the model has no gravity or *stance* has another length.
    """
    b, data, up = model.body(body).id, mujoco.MjData(model), _up(model)
    pos = []
    for qpos in (before, after):
        out = np.empty((len(qpos), 3))
        for t in range(len(qpos)):
            data.qpos[:] = qpos[t]
            mujoco.mj_kinematics(model, data)
            out[t] = data.xpos[b]
        pos.append(out)
    height = pos[0] @ up
    if stance is None:
        stance = height <= height.min() + height_tol
    stance = np.asarray(stance, dtype=bool)
    if stance.shape != height.shape:
        raise ValueError(f"stance must be {height.shape}, got {stance.shape}")
    offset = pos[1] - pos[0]
    offset -= np.outer(offset @ up, up)
    shift = np.linalg.norm(offset[stance], axis=1)
    edges = np.diff(np.r_[0, stance.astype(int), 0])
    slip = [
        np.linalg.norm(offset[a:z] - offset[a], axis=1).max()
        for a, z in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
    ]
    return shift, np.array(slip)


def residual_reduction(
    model: mujoco.MjModel,
    kinematics: ClipKinematics,
    *,
    external_qfrc: np.ndarray | None = None,
    config: ResidualReductionConfig | None = None,
) -> ResidualReductionResult:
    """Adjust a model and a motion so that the motion needs smaller root residuals.

    Args:
        model: Compiled floating-base model; it is not modified.
        kinematics: Motion to adjust, e.g. from
            :func:`~myosuite.biomechanics.inverse_dynamics.clip_kinematics`; trim the
            filter's edge frames first.
        external_qfrc: Optional ``(T, nv)`` generalized forces of the measured ground
            reactions at the input motion, e.g. from
            :func:`~myosuite.biomechanics.opensim_grf.opensim_grf_to_qfrc`. Their
            points of application stay fixed in the world when the root moves.
        config: Settings (defaults if ``None``).

    Returns:
        The adjusted model and motion with the residuals before and after.

    Raises:
        ValueError: If no free joint carries ``config.body``, the model has no gravity,
            or *external_qfrc* has the wrong shape or does not support the subject.
        RuntimeError: If the simulated root departs from the input by 1 m or 1 rad, e.g.
            tips over because too little of the residual moment is left.
        StaticOptimizationError: If the contact forces of a frame are not solved.
    """
    cfg = config or ResidualReductionConfig()
    root = _Root(model, cfg.body)
    contacts, measured = cfg.contacts, False
    if contacts is None:
        measured = external_qfrc is not None
        contacts = None if measured else StaticOptimizationConfig(contact_forces=True)
    residuals = _Residuals(model, root, kinematics, external_qfrc, contacts)
    before, known = residuals.clip(kinematics)
    adjustment = adjust_mass_properties(
        model,
        kinematics,
        known,
        body=cfg.body,
        adjust_mass=measured if cfg.adjust_mass is None else cfg.adjust_mass,
        adjust_com=measured if cfg.adjust_com is None else cfg.adjust_com,
        max_shift=cfg.max_com_shift,
    )
    residuals = _Residuals(adjustment.model, root, kinematics, external_qfrc, contacts)
    motion = _simulate_root(residuals, cfg.residual_fraction, cfg.root_kp)
    qpos = kinematics.qpos
    return ResidualReductionResult(
        adjustment=adjustment,
        kinematics=motion,
        residual_before=before,
        residual_after=residuals.clip(motion)[0],
        root_change=_root_change(root, qpos, motion.qpos),
        feet={name: foot_slip(model, qpos, motion.qpos, name) for name in cfg.feet},
    )
