# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""Mass properties that agree with measured ground reactions (step 1 of OpenSim's RRA).

A floating-base motion needs residuals on its free root wherever the model, the motion and
the measured loads disagree. :func:`adjust_mass_properties` shifts one body's mass centre
and scales the subject's masses so that the mean residual moments about the horizontal axes
and the mean vertical residual force vanish, the loads held fixed.

Use it with measured ground reactions, e.g. from
:func:`~myosuite.biomechanics.opensim_grf.opensim_grf_to_qfrc`. Estimated contact forces
carry any weight and any moment, so they identify neither the total mass nor a mass centre.

RRA is part of OpenSim (Delp et al. 2007, https://doi.org/10.1109/TBME.2007.901024).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import mujoco
import numpy as np

from myosuite.biomechanics.inverse_dynamics import ClipKinematics, inverse_dynamics
from myosuite.core.body_scaling import scale_body_mass, shift_body_com
from myosuite.physics.quat_math import rot_vec_quat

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
