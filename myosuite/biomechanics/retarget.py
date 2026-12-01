# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Landmark IK of motion onto a body model, on the model's own joint couplings.

A :class:`ClipSource` turns a motion (AMASS SMPL+H: :mod:`myosuite.integrations.retarget_smplh`) into
landmark targets on the model; :class:`LandmarkIK` fits every frame on any ``MjModel``:

* targets: points on model bodies (an explicit :class:`LandmarkMap`: model sites or
  virtual sites, fixed offsets on a body) plus body orientations at a lower weight;
* unknowns: the free root and the independent joints only. Coupled joints follow the
  model's polynomials exactly (chain rule into the Jacobian, projection after every
  step), so the coupling residual is zero by construction. Couplings as soft costs
  (mink's ``EqualityConstraintTask``, as in GMR) leave clips off the model's couplings;
* solver: damped Gauss-Newton (Levenberg-Marquardt) with hard joint limits (active-set
  box steps), warm-started from the previous frames, with a small velocity-smoothing
  term (deviation from the constant-velocity prediction, so smooth motion is not
  biased towards standing still) and optional posture priors.

A new model version (myofullbody v2) is a rerun with its landmark map.

Solving the retargeting IK on the model's couplings with the motion's own body
placement as targets follows Mark Colley's ``refit_stale_couplings`` (MyoSuite PR
#651), extended from one limb to the whole body.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import mujoco
import numpy as np

from myosuite.motion.dataset import DatasetLicense, SourceTrial, ensure_redistributable
from myosuite.physics.joint_coupling import JointCouplings, project_joint_couplings


def geom_lowest_z(model: mujoco.MjModel, data: mujoco.MjData, index: int) -> float:
    """World height of the lowest point of geom *index*, after kinematics.

    Args:
        model: Compiled MuJoCo model.
        data: MuJoCo data after ``mj_kinematics``.
        index: Geom index in *model*.

    Returns:
        Minimum world-frame ``z`` coordinate (m) of the geom's surface.
    """
    kind = int(model.geom_type[index])
    size = model.geom_size[index]
    up = data.geom_xmat[index].reshape(3, 3)[2]  # world z in the geom's frame
    if kind == int(mujoco.mjtGeom.mjGEOM_MESH):
        mesh = int(model.geom_dataid[index])
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        vertices = model.mesh_vert[start : start + count]
        return float(data.geom_xpos[index, 2] + np.min(vertices @ up))
    if kind == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        extent = size[0]
    elif kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        extent = size[0] + size[1] * abs(up[2])
    elif kind == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        extent = size[1] * abs(up[2]) + size[0] * np.hypot(up[0], up[1])
    elif kind == int(mujoco.mjtGeom.mjGEOM_BOX):
        extent = np.abs(up) @ size
    elif kind == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        extent = np.linalg.norm(up * size)
    else:
        extent = 0.0
    return float(data.geom_xpos[index, 2] - extent)


REFIT_META_KEY = "refit_meta"
"""Key of the JSON metadata in a refitted clip's ``.npz``."""


@dataclass(frozen=True)
class Landmark:
    """A clip site tracked by a point of the model.

    Attributes:
        source: The clip's site name (``site_names``), whose ``site_xpos`` is the target.
        body: Model body carrying the point.
        site: Model site to use, if the model has it; otherwise a virtual site.
        pos: Offset of the virtual site in ``body``'s frame: the source body's site
            placement relative to the same-named body (checked against the clip).
        weight: Position weight (residual in metres times weight).
    """

    source: str
    body: str
    site: str | None = None
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    weight: float = 1.0


@dataclass(frozen=True)
class OrientationTarget:
    """A clip body orientation tracked by a model body.

    Attributes:
        source: The clip's body name (``body_names``), whose ``xquat`` is the target.
        body: Model body.
        weight: Metres of position error one radian is worth.
        axis: Body-frame unit axis (e.g. a limb's long axis) whose rotation component
            is weighted by ``axis_weight`` relative to the other two; ``None``: isotropic.
        axis_weight: Weight factor of the rotation about ``axis``.
    """

    source: str
    body: str
    weight: float = 0.05
    axis: tuple[float, float, float] | None = None
    axis_weight: float = 1.0


@dataclass(frozen=True)
class LandmarkMap:
    """Everything model-specific of a refit: targets, feet and the symmetry check.

    Attributes:
        name: Map name (dataset and model).
        version: Bumped whenever a target, offset or weight changes.
        landmarks: Site targets.
        orientations: Optional orientation targets.
        feet: ``(left, right)`` body tuples whose collision geoms are the soles;
            an empty tuple leaves that foot's metrics unavailable.
        twist_pairs: ``(left, right)`` bodies of the axial-twist symmetry check.
        twist_reference: Body the axial twist is measured against (heading).
        coupling_term: Dependent joint whose polynomial value the twist asymmetry is
            regressed on (#651's measure).
        period_joint: Joint whose autocorrelation gives the stride period.
        posture: ``(joint, value, weight)`` priors on independent joints (metres per
            radian), for joints the targets leave open (the plane of elevation of a
            hanging arm); a source may give per-frame values (:class:`ClipTargets`).
    """

    name: str
    version: str
    landmarks: tuple[Landmark, ...]
    orientations: tuple[OrientationTarget, ...] = ()
    feet: tuple[tuple[str, ...], tuple[str, ...]] = ((), ())
    twist_pairs: tuple[tuple[str, str], ...] = ()
    twist_reference: str = ""
    coupling_term: str = ""
    period_joint: str = ""
    posture: tuple[tuple[str, float, float], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        """JSON-serialisable form (stored in every refitted clip)."""
        return asdict(self)


@dataclass(frozen=True)
class RefitConfig:
    """Solver options of :class:`LandmarkIK`.

    Attributes:
        smooth_weight: Weight of the deviation from the constant-velocity prediction
            ``q_prev + (q_prev - q_prev2)`` (metres per radian or metre).
        damping: Initial Levenberg-Marquardt damping (relative to ``diag(J^T J)``).
        max_iters: Gauss-Newton steps per frame.
        step_tol: Stop when the largest step is below this (rad or m).
    """

    smooth_weight: float = 0.03
    damping: float = 1e-3
    max_iters: int = 30
    step_tol: float = 1e-6


@dataclass(frozen=True)
class RefitThresholds:
    """Per-clip acceptance limits of :func:`validate_refit` (flagged when exceeded).

    Attributes:
        landmark_rmse_mm: Landmark RMSE over all frames and sites. The defaults suit
            SMPL+H on myofullbody: the model cannot follow SMPL's knee varus and twist,
            its fixed neck or its shoulder centres, so 1-3 cm are the norm.
        landmark_max_mm: Largest landmark error.
        coupling_residual: Largest distance of a coupled joint from its polynomial.
        limit_violations: Independent-joint samples outside their range.
        penetration_mm: Deepest foot penetration of the ground (z = 0).
        sliding_mps: Mean horizontal foot speed over the source's contact frames.
        accel_spike_floor: A velocity spike is a joint acceleration (second difference)
            above this (rad/s^2 or m/s^2).
        velocity_spikes: Spikes allowed (away from the joint limits).
        limit_stops: Spikes allowed where a joint runs into its limit.
    """

    landmark_rmse_mm: float = 40.0
    landmark_max_mm: float = 150.0
    coupling_residual: float = 1e-8
    limit_violations: int = 0
    penetration_mm: float = 5.0
    sliding_mps: float = 0.3
    accel_spike_floor: float = 500.0
    velocity_spikes: int = 0
    limit_stops: int = 0


# ----------------------------------------------------------------------------- clips


@dataclass
class ClipTargets:
    """A clip's landmark targets.

    Attributes:
        frequency: Frame rate (Hz).
        pos: ``(T, L, 3)`` landmark positions.
        quat: ``(T, O, 4)`` target orientations (wxyz).
        seed: ``(nq,)`` start pose of the first frame.
        contact: ``(T, 2)`` left/right foot contact of the source.
        posture: ``(T, P)`` per-frame values of the map's posture priors, or ``None``
            (the map's fixed values).
        quat_mask: Optional ``(T, O)`` per-frame weight multiplier (or boolean mask)
            suppressing degenerate orientation targets.
        qpos: Optional ``(T, nq)`` joint-space trajectory already in model
            coordinates; :func:`refit_clip` then only projects it onto the
            couplings and limits (:meth:`LandmarkIK.project`) instead of fitting
            the landmarks (see :func:`joint_space_targets`).
    """

    frequency: float
    pos: np.ndarray
    quat: np.ndarray
    seed: np.ndarray
    contact: np.ndarray
    posture: np.ndarray | None = None
    quat_mask: np.ndarray | None = None
    qpos: np.ndarray | None = None


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's bytes."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_trial_sha256(trial: SourceTrial) -> str:
    """SHA-256 of a source trial's data: its file's hash for a single-file trial.

    Multi-file and in-memory trials hash the trial id, format, frame rate, world
    frame and subject sex, every named file's hash and every array's dtype, shape and bytes
    (object arrays as strings), in sorted key order.
    """
    if trial.path is not None and not trial.paths and not trial.arrays:
        return file_sha256(trial.path)
    h = hashlib.sha256()
    for part in (
        trial.trial_id,
        trial.format,
        trial.frequency_hz,
        trial.world_frame,
        trial.subject.sex,  # SMPL+H arrays take their body model from it
    ):
        h.update(f"{part}\0".encode())
    if trial.path is not None:
        h.update(file_sha256(trial.path).encode("ascii"))
    for key in sorted(trial.paths):
        h.update(key.encode("utf-8"))
        h.update(file_sha256(trial.paths[key]).encode("ascii"))
    for key in sorted(trial.arrays):
        arr = np.asarray(trial.arrays[key])
        if arr.dtype == object:  # e.g. names: hash the text, not the pointers
            arr = arr.astype(str)
        h.update(key.encode("utf-8"))
        h.update(f"{arr.dtype}{arr.shape}".encode("ascii"))
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


# ----------------------------------------------------------------------------- solver


def _so3_log_quat(q: np.ndarray) -> np.ndarray:
    """Axis-angle vector of a unit quaternion (wxyz)."""
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


class LandmarkIK:
    """Landmark IK over the free root and the independent joints of a model.

    Args:
        model: Compiled model (any body; its active joint equalities are the couplings).
        lmap: Landmark map naming the model's bodies and sites.
        config: Solver options.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        lmap: LandmarkMap,
        config: RefitConfig | None = None,
    ) -> None:
        self.model, self.lmap = model, lmap
        self.config = config or RefitConfig()
        self.data = mujoco.MjData(model)
        m = model
        # landmark points: (body, local offset); model sites take precedence
        site_names = {m.site(i).name for i in range(m.nsite)}
        self.lm_body = np.empty(len(lmap.landmarks), np.int64)
        self.lm_off = np.empty((len(lmap.landmarks), 3))
        for i, lm in enumerate(lmap.landmarks):
            if lm.site is not None and lm.site in site_names:
                s = m.site(lm.site)
                self.lm_body[i], self.lm_off[i] = s.bodyid[0], s.pos
            else:
                self.lm_body[i], self.lm_off[i] = m.body(lm.body).id, lm.pos
        self.lm_w = np.array([lm.weight for lm in lmap.landmarks])
        self.or_body = np.array(
            [m.body(o.body).id for o in lmap.orientations], np.int64
        )
        self.or_w = np.array([o.weight for o in lmap.orientations])
        # anisotropic orientation weights: (target index, body-frame axis, 1 - factor)
        self.or_axes = [
            (k, np.asarray(o.axis, np.float64), 1.0 - o.axis_weight)
            for k, o in enumerate(lmap.orientations)
            if o.axis is not None and o.axis_weight != 1.0
        ]
        # reduced coordinates: every dof that no coupling or lock sets
        self.couplings = JointCouplings.from_model(m)
        c = self.couplings
        driven = np.zeros(m.nv, bool)
        driven[c.dep_dof] = driven[c.locked_dof] = True
        self.red_dof = np.flatnonzero(~driven)
        self.nr = len(self.red_dof)
        col = np.full(m.nv, -1)
        col[self.red_dof] = np.arange(self.nr)
        # box limits of the reduced hinge/slide joints (qpos address per column)
        self.lo = np.full(self.nr, -np.inf)
        self.hi = np.full(self.nr, np.inf)
        self.red_qadr = np.full(self.nr, -1)
        for j in range(m.njnt):
            if int(m.jnt_type[j]) in (
                int(mujoco.mjtJoint.mjJNT_HINGE),
                int(mujoco.mjtJoint.mjJNT_SLIDE),
            ):
                k = col[m.jnt_dofadr[j]]
                if k >= 0:
                    self.red_qadr[k] = m.jnt_qposadr[j]
                    if m.jnt_limited[j]:
                        self.lo[k], self.hi[k] = m.jnt_range[j]
        self.bounded = np.flatnonzero(self.red_qadr >= 0)
        self.indep_qadr = self.red_qadr[self.bounded]
        self._jacp = np.empty((3, m.nv))
        self._jacr = np.empty((3, m.nv))
        # posture priors: (reduced column, qpos address, value, weight)
        self.post_col = np.array(
            [col[m.jnt_dofadr[m.joint(j).id]] for j, _, _ in lmap.posture], np.int64
        )
        self.post_qadr = np.array(
            [m.jnt_qposadr[m.joint(j).id] for j, _, _ in lmap.posture], np.int64
        )
        self.post_ref = np.array([v for _, v, _ in lmap.posture])
        self.post_w = np.array([w for _, _, w in lmap.posture])
        if (self.post_col < 0).any():
            raise ValueError("posture priors must be on independent joints")
        self.n_res = 3 * len(self.lm_body) + 3 * len(self.or_body) + len(self.post_w)

    # -- helpers
    def project(self, qpos: np.ndarray) -> np.ndarray:
        """``qpos`` with couplings on their polynomials and limits clamped (copy)."""
        q = np.array(qpos, np.float64)
        if len(self.bounded):
            a = self.indep_qadr
            q[..., a] = np.clip(q[..., a], self.lo[self.bounded], self.hi[self.bounded])
        project_joint_couplings(self.couplings, q)
        return q

    def _coupling_map(self, qpos: np.ndarray) -> np.ndarray:
        """``(nv, nr)`` derivative of the full dofs w.r.t. the reduced ones."""
        c, nv = self.couplings, self.model.nv
        C = np.zeros((nv, self.nr))
        C[self.red_dof, np.arange(self.nr)] = 1.0
        start = 0
        for end in c.level_ends:
            sl = slice(start, end)
            x = qpos[c.master_qpos[sl]] - c.master_ref[sl]
            coef = c.coef[sl]
            slope = coef[:, 1] + x * (
                2 * coef[:, 2] + x * (3 * coef[:, 3] + x * 4 * coef[:, 4])
            )
            C[c.dep_dof[sl]] = slope[:, None] * C[c.master_dof[sl]]
            start = end
        return C

    def landmarks(self, qpos: np.ndarray) -> np.ndarray:
        """``(L, 3)`` world landmark positions of a pose."""
        d = self.data
        d.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, d)
        R = d.xmat[self.lm_body].reshape(-1, 3, 3)
        return d.xpos[self.lm_body] + np.einsum("lij,lj->li", R, self.lm_off)

    def _evaluate(
        self, qpos: np.ndarray, pos: np.ndarray, quat: np.ndarray,
        prev: np.ndarray | None, jac: bool, posture: np.ndarray | None = None,
        quat_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:  # fmt: skip
        m, d = self.model, self.data
        d.qpos[:] = qpos
        mujoco.mj_kinematics(m, d)
        if jac:
            mujoco.mj_comPos(m, d)
        R = d.xmat[self.lm_body].reshape(-1, 3, 3)
        p = d.xpos[self.lm_body] + np.einsum("lij,lj->li", R, self.lm_off)
        res = [((p - pos) * self.lm_w[:, None]).ravel()]
        qerr = np.empty(4)
        # per orientation target: world-frame weight matrix (axial component rescaled)
        or_w = (
            self.or_w
            if quat_mask is None
            else self.or_w * np.asarray(quat_mask, np.float64)
        )
        W = or_w[:, None, None] * np.eye(3)
        for k, axis, drop in self.or_axes:
            a = d.xmat[self.or_body[k]].reshape(3, 3) @ axis
            W[k] -= or_w[k] * drop * np.outer(a, a)
        for k, b in enumerate(self.or_body):
            # world-frame rotation error R_model R_target^T
            neg = np.empty(4)
            mujoco.mju_negQuat(neg, quat[k])
            mujoco.mju_mulQuat(qerr, d.xquat[b], neg)
            res.append(W[k] @ _so3_log_quat(qerr))
        if len(self.post_w):
            ref = self.post_ref if posture is None else posture
            res.append(self.post_w * (qpos[self.post_qadr] - ref))
        if prev is not None:
            dq = np.empty(m.nv)
            mujoco.mj_differentiatePos(m, dq, 1.0, prev, qpos)
            res.append(self.config.smooth_weight * dq[self.red_dof])
        r = np.concatenate(res)
        if not jac:
            return r, None
        J = np.empty((self.n_res, m.nv))
        for i, b in enumerate(self.lm_body):
            mujoco.mj_jac(m, d, self._jacp, None, p[i], b)
            J[3 * i : 3 * i + 3] = self._jacp * self.lm_w[i]
        o = 3 * len(self.lm_body)
        for k, b in enumerate(self.or_body):
            mujoco.mj_jacBody(m, d, None, self._jacr, b)
            J[o + 3 * k : o + 3 * k + 3] = W[k] @ self._jacr
        Jr = J[: o + 3 * len(self.or_body)] @ self._coupling_map(qpos)
        if len(self.post_w):
            Jp = np.zeros((len(self.post_w), self.nr))
            Jp[np.arange(len(self.post_w)), self.post_col] = self.post_w
            Jr = np.vstack([Jr, Jp])
        if prev is not None:
            Jr = np.vstack([Jr, self.config.smooth_weight * np.eye(self.nr)])
        return r, Jr

    def _step(self, qpos: np.ndarray, delta: np.ndarray) -> np.ndarray:
        dq = np.zeros(self.model.nv)
        dq[self.red_dof] = delta
        # integrate the reduced dofs, then write the couplings exactly
        q = qpos.copy()
        mujoco.mj_integratePos(self.model, q, dq, 1.0)
        return self.project(q)

    def _box_step(self, H: np.ndarray, g: np.ndarray, qpos: np.ndarray) -> np.ndarray:
        """Minimise ``0.5 d^T H d + g^T d`` inside the joint limits (active set)."""
        lo = np.full(self.nr, -np.inf)
        hi = np.full(self.nr, np.inf)
        b = self.bounded
        lo[b] = self.lo[b] - qpos[self.indep_qadr]
        hi[b] = self.hi[b] - qpos[self.indep_qadr]
        free = np.ones(self.nr, bool)
        # start with joints at a limit that the gradient pushes outward held
        free[(lo >= -1e-12) & (g > 0)] = False
        free[(hi <= 1e-12) & (g < 0)] = False
        delta = np.zeros(self.nr)
        for _ in range(self.nr + 1):
            fixed = ~free
            delta[fixed] = np.where(delta[fixed] <= lo[fixed], lo[fixed],
                                    np.where(delta[fixed] >= hi[fixed], hi[fixed], 0.0))  # fmt: skip
            rhs = -(g[free] + H[np.ix_(free, fixed)] @ delta[fixed])
            delta[free] = np.linalg.solve(H[np.ix_(free, free)], rhs)
            low, high = free & (delta < lo), free & (delta > hi)
            if low.any() or high.any():
                delta[low], delta[high] = lo[low], hi[high]
                free[low | high] = False
                continue
            # release held joints whose multiplier has the wrong sign
            grad = H @ delta + g
            release = fixed & (
                ((delta <= lo) & (grad < 0)) | ((delta >= hi) & (grad > 0))
            )
            release &= np.isfinite(lo) | np.isfinite(hi)
            if not release.any():
                break
            free[release] = True
        return delta

    def solve(
        self, seed: np.ndarray, pos: np.ndarray, quat: np.ndarray,
        prev: np.ndarray | None = None, posture: np.ndarray | None = None,
        quat_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, int]:  # fmt: skip
        """Fit one frame.

        Args:
            seed: ``(nq,)`` start pose.
            pos: ``(L, 3)`` landmark targets.
            quat: ``(O, 4)`` orientation targets.
            prev: Predicted pose of the smoothing term (constant velocity from the
                previous frames), or ``None``.
            posture: ``(P,)`` values of the posture priors (``None``: the map's).
            quat_mask: Optional ``(O,)`` orientation target weight multiplier.

        Returns:
            ``(qpos, iterations)``.
        """
        cfg = self.config
        q = self.project(seed)
        r, J = self._evaluate(q, pos, quat, prev, True, posture, quat_mask)
        cost = r @ r
        lam = cfg.damping
        it = 0
        for it in range(1, cfg.max_iters + 1):
            H = J.T @ J
            g = J.T @ r
            Hd = H + lam * np.diag(np.diag(H)) + 1e-9 * np.eye(self.nr)
            delta = self._box_step(Hd, g, q)
            q_new = self._step(q, delta)
            r_new, J_new = self._evaluate(
                q_new, pos, quat, prev, True, posture, quat_mask
            )
            cost_new = r_new @ r_new
            if cost_new <= cost:
                q, r, J, cost = q_new, r_new, J_new, cost_new
                lam = max(lam / 3, 1e-7)
                if np.abs(delta).max() < cfg.step_tol:
                    break
            else:
                lam *= 5
                if lam > 1e6:
                    break
        return q, it

    def fit(
        self, pos: np.ndarray, quat: np.ndarray, seed: np.ndarray,
        posture: np.ndarray | None = None, quat_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """Fit a clip frame by frame, warm-started from the previous frame.

        Args:
            pos: ``(T, L, 3)`` landmark targets.
            quat: ``(T, O, 4)`` orientation targets.
            seed: ``(nq,)`` start pose of the first frame (later frames start from
                the constant-velocity prediction).
            posture: ``(T, P)`` per-frame posture values (``None``: the map's).
            quat_mask: Optional ``(T, O)`` orientation target weight multipliers.

        Returns:
            ``(qpos (T, nq), iterations (T,))``.
        """
        T = len(pos)
        out = np.empty((T, self.model.nq))
        iters = np.empty(T, np.int64)
        m = self.model
        vel = np.empty(m.nv)
        for t in range(T):
            if t == 0:
                pred = None
            elif t == 1:
                pred = out[0]
            else:  # constant-velocity prediction from the last two frames
                mujoco.mj_differentiatePos(m, vel, 1.0, out[t - 2], out[t - 1])
                pred = out[t - 1].copy()
                mujoco.mj_integratePos(m, pred, vel, 1.0)
            start = seed if pred is None else pred
            ref = None if posture is None else posture[t]
            mask = None if quat_mask is None else quat_mask[t]
            out[t], iters[t] = self.solve(start, pos[t], quat[t], pred, ref, mask)
        return out, iters


# ------------------------------------------------------------------------- validation


def _orientation_errors(
    ik: LandmarkIK, qpos: np.ndarray, quat: np.ndarray
) -> np.ndarray:
    """``(T, O)`` orientation errors (rad)."""
    m, d = ik.model, ik.data
    out = np.empty((len(qpos), len(ik.or_body)))
    qerr, neg = np.empty(4), np.empty(4)
    for t, q in enumerate(qpos):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        for k, b in enumerate(ik.or_body):
            mujoco.mju_negQuat(neg, quat[t, k])
            mujoco.mju_mulQuat(qerr, d.xquat[b], neg)
            out[t, k] = np.linalg.norm(_so3_log_quat(qerr))
    return out


def foot_kinematics(
    m: mujoco.MjModel, lmap: LandmarkMap, qpos: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Sole ``z`` ``(T, 2)`` and foot origins ``(T, 2, 3)``; missing geometry is NaN.

    Args:
        m: Compiled MuJoCo model.
        lmap: Landmark map defining ``(left, right)`` foot body names.
        qpos: Generalized coordinates of shape ``(T, nq)``.

    Returns:
        Tuple ``(sole_z, foot_origins)`` with lowest collision-geom ``z`` ``(T, 2)``
        and mean foot body positions ``(T, 2, 3)`` in world meters.
    """
    d = mujoco.MjData(m)
    feet = [[m.body(b).id for b in side] for side in lmap.feet]
    geoms = [
        [g for g in range(m.ngeom) if m.geom_bodyid[g] in ids
         and (m.geom_contype[g] or m.geom_conaffinity[g])]
        for ids in feet
    ]  # fmt: skip
    low = np.full((len(qpos), 2), np.nan)
    org = np.full((len(qpos), 2, 3), np.nan)
    for t, q in enumerate(qpos):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        for s in range(2):
            if geoms[s]:
                low[t, s] = min(geom_lowest_z(m, d, g) for g in geoms[s])
            if feet[s]:
                org[t, s] = d.xpos[feet[s]].mean(0)
    return low, org


def _sliding(org: np.ndarray, contact: np.ndarray, dt: float) -> float | None:
    """Mean foot-origin speed over known contacts; collision soles are not needed."""
    v = np.linalg.norm(np.gradient(org[..., :2], dt, axis=0), axis=-1)
    measured = contact & np.isfinite(v)
    return float(v[measured].mean()) if measured.any() else None


def _yaw(R: np.ndarray) -> np.ndarray:
    return np.arctan2(R[..., 1, 0], R[..., 0, 0])


def _stride_period(x: np.ndarray, dt: float) -> int | None:
    """Frames of one stride from the autocorrelation of ``x`` (0.5 - 2 s), or ``None``."""
    x = x - x.mean()
    lo, hi = int(0.5 / dt), min(int(2.0 / dt), len(x) // 2)
    if hi <= lo:
        return None
    ac = np.array([(x[:-k] * x[k:]).mean() for k in range(lo, hi)])
    k = int(np.argmax(ac))
    return lo + k if ac[k] > 0.3 * (x * x).mean() else None


def twist_asymmetry(
    m: mujoco.MjModel, lmap: LandmarkMap, qpos: np.ndarray, dt: float
) -> dict[str, Any] | None:
    """Left/right axial-twist asymmetry against the knee coupling term (#651's measure).

    Each segment's internal twist is its heading relative to the reference body (left
    mirrored). Left at ``t`` and right half a stride later are compared, and their
    difference is regressed on the left coupling term (the model's polynomial value of
    ``lmap.coupling_term``). A symmetric gait has slopes near zero.

    Returns:
        ``{"period_s", "slope": {left body: slope}, "x", "y": {...}}`` (the samples, for
        pooling), or ``None`` without a stride.
    """
    if not lmap.twist_pairs:
        return None
    jp = m.jnt_qposadr[m.joint(lmap.period_joint).id]
    period = _stride_period(qpos[:, jp], dt)
    if period is None:
        return None
    half = period // 2
    d = mujoco.MjData(m)
    names = [b for pair in lmap.twist_pairs for b in pair]
    ids = [m.body(b).id for b in names]
    ref = m.body(lmap.twist_reference).id
    yaw = np.empty((len(qpos), len(ids)))
    for t, q in enumerate(qpos):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        R = d.xmat[ids].reshape(-1, 3, 3)
        yaw[t] = _yaw(R) - _yaw(d.xmat[ref].reshape(3, 3))
    yaw = np.angle(np.exp(1j * yaw))
    proj = np.array(qpos, np.float64)
    project_joint_couplings(JointCouplings.from_model(m), proj)
    x = proj[:-half, m.jnt_qposadr[m.joint(lmap.coupling_term).id]]
    x = x - m.qpos0[m.jnt_qposadr[m.joint(lmap.coupling_term).id]]
    out: dict[str, Any] = {"period_s": period * dt, "slope": {}, "x": x, "y": {}}
    for i, (left, _right) in enumerate(lmap.twist_pairs):
        y = -yaw[:-half, 2 * i] - yaw[half:, 2 * i + 1]
        y = np.angle(np.exp(1j * y))
        A = np.stack([x, np.ones_like(x)], 1)
        out["slope"][left] = float(np.linalg.lstsq(A, y, rcond=None)[0][0])
        out["y"][left] = y
    return out


def validate_refit(
    ik: LandmarkIK,
    targets: ClipTargets,
    qpos: np.ndarray,
    thresholds: RefitThresholds | None = None,
) -> dict[str, Any]:
    """Per-clip checks of a fit against its targets.

    Args:
        ik: The solver (model and landmark map) the fit used.
        targets: The clip's targets and source contacts.
        qpos: ``(T, nq)`` fitted poses.
        thresholds: Limits; a failed check is listed in ``"flags"``.

    Returns:
        JSON-serialisable metrics and ``"flags"`` (empty when the assessed checks
        pass). Unavailable metrics are ``None``, not measured zero: orientation
        needs targets, penetration needs collision soles, sliding needs foot bodies
        and source contacts, contact float needs soles and contacts, and joint speed
        needs independent scalar joints.
    """
    th = thresholds or RefitThresholds()
    m, lmap = ik.model, ik.lmap
    dt = 1.0 / targets.frequency
    err = np.stack([np.linalg.norm(ik.landmarks(q) - p, axis=-1)
                    for q, p in zip(qpos, targets.pos)]) * 1e3  # fmt: skip
    ori = np.degrees(_orientation_errors(ik, qpos, targets.quat))
    ori_vals = (
        ori[np.asarray(targets.quat_mask) > 0]
        if targets.quat_mask is not None
        else ori.ravel()
    )
    c = ik.couplings
    proj = qpos.copy()
    project_joint_couplings(c, proj)
    coupling = float(np.abs(proj - qpos).max())
    a = ik.indep_qadr
    lo, hi = ik.lo[ik.bounded], ik.hi[ik.bounded]
    viol = int(((qpos[:, a] < lo - 1e-9) | (qpos[:, a] > hi + 1e-9)).sum())
    # dependent joints the polynomials carry outside their own range (informational)
    if len(c.dep_qpos) > 0:
        dep_j = [int(np.flatnonzero(m.jnt_qposadr == q)[0]) for q in c.dep_qpos]
        dep_lim = np.array([m.jnt_limited[j] for j in dep_j], bool)
        dep_lo, dep_hi = m.jnt_range[dep_j].T
        dq = qpos[:, c.dep_qpos]
        dep_viol = int((dep_lim & ((dq < dep_lo - 1e-6) | (dq > dep_hi + 1e-6))).sum())
    else:
        dep_viol = 0
    # feet: penetration of the ground plane (z = 0), sliding and floating in contact
    low, org = foot_kinematics(m, lmap, qpos)
    contact = np.asarray(targets.contact, bool)
    soles = low[np.isfinite(low)]
    pen = float(max(0.0, -soles.min()) * 1e3) if soles.size else None
    slide = _sliding(org, contact, dt) if len(qpos) >= 2 else None
    float_mm = np.maximum(low[contact & np.isfinite(low)], 0.0) * 1e3
    # velocity spikes: joint accelerations above the floor, off and at the limits
    v = (
        np.gradient(qpos[:, a], dt, axis=0)
        if len(qpos) >= 2
        else np.zeros_like(qpos[:, a])
    )
    if len(qpos) >= 3:
        acc = np.abs(np.diff(qpos[:, a], 2, axis=0)) / dt**2
        at = (qpos[:, a] <= lo + 1e-9) | (qpos[:, a] >= hi - 1e-9)
        at_limit = at[:-2] | at[1:-1] | at[2:]  # frames of each second difference
        spikes = int(((acc > th.accel_spike_floor) & ~at_limit).sum())
        stops = int(((acc > th.accel_spike_floor) & at_limit).sum())
    else:
        spikes = 0
        stops = 0
    out: dict[str, Any] = {
        "frames": len(qpos),
        "landmark_rmse_mm": float(np.sqrt((err**2).mean())),
        "landmark_max_mm": float(err.max()),
        "landmark_max_by_site_mm": {
            lm.source: float(e) for lm, e in zip(lmap.landmarks, err.max(0))
        },
        "orientation_mean_deg": float(ori_vals.mean()) if ori_vals.size else None,
        "orientation_max_deg": float(ori_vals.max()) if ori_vals.size else None,
        "coupling_residual": coupling,
        "limit_violations": viol,
        "dependent_limit_violations": dep_viol,
        "penetration_mm": pen,
        "sliding_mps": slide,
        "contact_float_mm_median": float(np.median(float_mm))
        if float_mm.size
        else None,
        "contact_float_mm_p95": float(np.percentile(float_mm, 95))
        if float_mm.size
        else None,
        "joint_speed_max_rps": float(np.abs(v).max()) if v.size else None,
        "velocity_spikes": spikes,
        "limit_stops": stops,
    }
    checks = {
        "landmark_rmse": out["landmark_rmse_mm"] > th.landmark_rmse_mm,
        "landmark_max": out["landmark_max_mm"] > th.landmark_max_mm,
        "coupling_residual": coupling > th.coupling_residual,
        "limit_violations": viol > th.limit_violations,
        "penetration": pen is not None and pen > th.penetration_mm,
        "sliding": slide is not None and slide > th.sliding_mps,
        "velocity_spikes": spikes > th.velocity_spikes,
        "limit_stops": stops > th.limit_stops,
    }
    flags = [k for k, bad in checks.items() if bad]
    out["flags"] = flags
    return out


# ----------------------------------------------------------------------- sources


class ClipSource(Protocol):
    """Where a fit's targets come from (e.g. :class:`myosuite.integrations.retarget_smplh.SMPLHSource`).

    Attributes:
        name: Source format tag stored in the metadata.
    """

    name: str

    def targets(
        self, path: Any, model: mujoco.MjModel, lmap: LandmarkMap
    ) -> ClipTargets:
        """The clip's targets on *model*.

        *path* is a clip file, or a :class:`~myosuite.motion.dataset.SourceTrial`
        for sources that read dataset trials.
        """
        ...

    def finish(
        self, ik: LandmarkIK, targets: ClipTargets, qpos: np.ndarray
    ) -> tuple[np.ndarray, ClipTargets, dict[str, Any]]:
        """Post-process a fit (e.g. ground height); returns qpos, targets and metadata."""
        ...


def joint_space_targets(
    ik: LandmarkIK,
    qpos: np.ndarray,
    frequency: float,
    contact: np.ndarray | None = None,
) -> ClipTargets:
    """Targets of a trajectory already in model coordinates.

    Projects *qpos* onto the couplings and limits and evaluates the landmark
    positions and orientation-target body quaternions (``wxyz``) on it, so
    :func:`validate_refit` scores the projected motion itself. :func:`refit_clip`
    skips the landmark fit for such targets.

    Args:
        ik: Solver of the target model and landmark map.
        qpos: ``(T, nq)`` poses in model order (radians / metres).
        frequency: Frame rate (Hz).
        contact: ``(T, 2)`` left/right foot contact; no contact when ``None``.

    Returns:
        :class:`ClipTargets` with ``qpos`` set to the projected poses.
    """
    raw = np.asarray(qpos, np.float64)
    if raw.ndim != 2 or raw.shape[1] != ik.model.nq:
        raise ValueError(f"qpos must have shape (T, {ik.model.nq}), got {raw.shape}")
    if not np.isfinite(raw).all():  # before project(), which would clip +-inf
        bad = np.flatnonzero(~np.isfinite(raw).all(axis=1))
        raise ValueError(f"qpos is not finite in frames {bad[:10].tolist()}")
    if contact is not None and np.shape(contact) != (len(raw), 2):
        raise ValueError(
            f"contact must have shape ({len(raw)}, 2), got {np.shape(contact)}"
        )
    q = ik.project(raw)
    pos = np.empty((len(q), len(ik.lm_body), 3))
    quat = np.empty((len(q), len(ik.or_body), 4))
    for t, qt in enumerate(q):
        pos[t] = ik.landmarks(qt)  # also runs mj_kinematics for xquat
        quat[t] = ik.data.xquat[ik.or_body]
    return ClipTargets(
        frequency=float(frequency),
        pos=pos,
        quat=quat,
        seed=q[0].copy(),
        contact=(
            np.zeros((len(q), 2), bool)
            if contact is None
            else np.asarray(contact, bool)
        ),
        qpos=q,
    )


def interpolate_gaps(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fill invalid frames of ``(T, ...)`` *values* by linear interpolation over time.

    Frames before the first or after the last valid frame hold the nearest valid
    value. Returns *values* itself when every frame is valid, else a copy.

    Args:
        values: ``(T, ...)`` samples.
        valid: ``(T,)`` boolean mask of valid frames (at least one).
    """
    if valid.all():
        return values
    out = np.array(values, copy=True)
    t = np.arange(len(values), dtype=np.float64)
    ok, flat = t[valid], out.reshape(len(values), -1)
    for col in range(flat.shape[1]):
        flat[:, col] = np.interp(t, ok, flat[valid, col])
    return out


# ------------------------------------------------------------------ source helpers


def segment_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle (rad) between the segments ``a->b`` and ``b->c``.

    Args:
        a: Proximal 3D point(s) ``(..., 3)``.
        b: Joint/middle 3D point(s) ``(..., 3)``.
        c: Distal 3D point(s) ``(..., 3)``.

    Returns:
        Exterior bend angle(s) in radians ``(...)``, ``0`` when collinear.
    """
    u, v = b - a, c - b
    denom = np.maximum(np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-12)
    return np.arccos(np.clip((u * v).sum(-1) / denom, -1.0, 1.0))


def hinge_table(
    m: mujoco.MjModel, d: mujoco.MjData, q: np.ndarray, h: Any
) -> np.ndarray:
    """``(2, 181)`` hinge values and model segment angles over ``h.joint``'s range.

    Args:
        m: Compiled MuJoCo model.
        d: Scratch MuJoCo data buffer.
        q: Reference generalized coordinates ``(nq,)``.
        h: Hinge calibration descriptor with ``joint`` name and ``model`` body triple.

    Returns:
        Array of shape ``(2, 181)`` stacking joint values ``phi`` and monotone
        segment angles ``theta`` (rad).
    """
    j = m.joint(h.joint).id
    prox, mid, dist = (m.body(b).id for b in h.model)
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    tip = d.xmat[mid].reshape(3, 3).T @ (d.xpos[dist] - d.xpos[mid])
    phi = np.linspace(*m.jnt_range[j], 181)
    theta = np.empty_like(phi)
    x = q.copy()
    for k, v in enumerate(phi):
        x[m.jnt_qposadr[j]] = v
        d.qpos[:] = x
        mujoco.mj_kinematics(m, d)
        end = d.xpos[mid] + d.xmat[mid].reshape(3, 3) @ tip
        theta[k] = segment_angle(d.xpos[prox], d.xpos[mid], end)
    if np.any(np.diff(theta) <= 0):
        raise ValueError(f"{h.joint}: segment angle not increasing over the range")
    return np.stack([phi, theta])


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert ``(..., 3, 3)`` rotation matrices to ``(..., 4)`` ``wxyz`` quaternions via ``mju_mat2Quat``.

    Preserves MuJoCo's C ``mju_mat2Quat`` sign convention so retargeted clip outputs
    reproduce existing reference clips identically, whereas
    :func:`myosuite.physics.quat_math.mat2quat` and
    :func:`myosuite.core.terms.mimic_track.mat_to_quat` canonicalize ``w >= 0``
    (hemisphere continuity across frames is handled separately in :func:`smooth_quat`).

    Args:
        R: Rotation matrices of shape ``(..., 3, 3)``.

    Returns:
        Unit ``wxyz`` quaternions of shape ``(..., 4)``.
    """
    out = np.empty((*R.shape[:-2], 4))
    flat_R, flat_q = R.reshape(-1, 9), out.reshape(-1, 4)
    for i in range(len(flat_R)):
        mujoco.mju_mat2Quat(flat_q[i], flat_R[i])
    return out


def smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing along axis 0 (edge-padded).

    Args:
        x: Time-indexed array of shape ``(T, ...)``.
        sigma: Gaussian standard deviation in frames (no-op when ``sigma <= 0``).

    Returns:
        Smoothed array of the same shape as *x*.
    """
    if sigma <= 0:
        return x
    r = max(1, int(round(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(x, [(r, r)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    return np.apply_along_axis(lambda c: np.convolve(c, k, mode="valid"), 0, pad)


def smooth_quat(
    quat: np.ndarray, sigma: float, mask: np.ndarray | None = None
) -> np.ndarray:
    """Hemisphere-continuous Gaussian smoothing of ``(T, O, 4)`` quaternions.

    Args:
        quat: ``wxyz`` quaternion trajectory of shape ``(T, O, 4)``.
        sigma: Gaussian standard deviation in frames (no-op when ``sigma <= 0``).
        mask: Optional validity mask ``(T, O)``; invalid frames copy the nearest valid sample.

    Returns:
        Renormalized ``wxyz`` quaternion trajectory of shape ``(T, O, 4)``.
    """
    if sigma <= 0:
        return quat
    q = quat.copy()
    if mask is not None:
        valid = np.asarray(mask) > 0
        t_idx = np.arange(len(q))
        for k in range(q.shape[1]):
            ok = valid[:, k]
            if ok.any() and not ok.all():
                nearest = t_idx[ok][
                    np.clip(np.searchsorted(t_idx[ok], t_idx), 0, int(ok.sum()) - 1)
                ]
                q[~ok, k] = q[nearest[~ok], k]
    sign = np.cumprod(np.where((q[1:] * q[:-1]).sum(-1) < 0, -1.0, 1.0), axis=0)
    q[1:] *= sign[..., None]
    q = smooth(q, sigma)
    return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)


def calibration_pose(
    m: mujoco.MjModel, calibration: dict[str, float]
) -> tuple[mujoco.MjData, np.ndarray]:
    """Evaluate *m* at ``qpos0`` overridden by *calibration* and projected onto couplings.

    Args:
        m: Compiled MuJoCo model.
        calibration: Mapping from joint name to calibration joint angle/position.

    Returns:
        Tuple ``(data, qpos)`` with updated kinematics on *data* and coupled ``qpos``.
    """
    d = mujoco.MjData(m)
    q = m.qpos0.copy()
    for name, v in calibration.items():
        q[m.jnt_qposadr[m.joint(name).id]] = v
    project_joint_couplings(JointCouplings.from_model(m), q)
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    return d, q


def body_landmarks(
    m: mujoco.MjModel, d: mujoco.MjData, points: Sequence[Any], pos: np.ndarray
) -> tuple[Landmark, ...]:
    """Build body-local :class:`Landmark` entries for weighted calibration points.

    Args:
        m: Compiled MuJoCo model.
        d: MuJoCo data evaluated at the calibration pose.
        points: Sequence of point specs carrying ``name``, ``body``, and ``weight``.
        pos: World-frame calibration point coordinates ``(N, 3)``.

    Returns:
        Tuple of body-local :class:`Landmark` definitions for entries with ``weight > 0``.
    """
    out = []
    for k, p in enumerate(points):
        if p.weight > 0:
            b = m.body(p.body).id
            off = d.xmat[b].reshape(3, 3).T @ (pos[k] - d.xpos[b])
            out.append(Landmark(p.name, p.body, None, tuple(map(float, off)), p.weight))
    return tuple(out)


def orientation_targets(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    specs: Sequence[Any],
    source_attr: str = "name",
) -> tuple[OrientationTarget, ...]:
    """Build :class:`OrientationTarget` entries with body-local long axes.

    Args:
        m: Compiled MuJoCo model.
        d: MuJoCo data evaluated at the calibration pose.
        specs: Sequence of orientation specs with ``body``, ``weight``, ``axis_to``, ``axis_weight``.
        source_attr: Attribute name on each spec naming the source orientation channel.

    Returns:
        Tuple of :class:`OrientationTarget` entries.
    """
    out = []
    for o in specs:
        axis = None
        if o.axis_to is not None:
            b = m.body(o.body).id
            a = d.xmat[b].reshape(3, 3).T @ (d.xpos[m.body(o.axis_to).id] - d.xpos[b])
            axis = tuple(map(float, a / np.linalg.norm(a)))
        out.append(
            OrientationTarget(
                getattr(o, source_attr), o.body, o.weight, axis, o.axis_weight
            )
        )
    return tuple(out)


def foot_contacts(
    sole: np.ndarray,
    sole_floor: np.ndarray,
    fps: float,
    n_left: int,
    contact_height: float,
    contact_speed: float,
) -> np.ndarray:
    """``(T, 2)`` left/right foot contact mask from sole height and horizontal speed.

    Args:
        sole: World-frame sole marker positions ``(T, K, 3)`` ordered left then right.
        sole_floor: Per-marker floor height baseline ``(K,)`` or broadcastable array.
        fps: Sampling frequency in Hz.
        n_left: Number of left-foot sole markers in ``sole[:, :n_left]``.
        contact_height: Height threshold (m) above *sole_floor* for contact.
        contact_speed: Horizontal speed threshold (m/s) for contact.

    Returns:
        Boolean contact array of shape ``(T, 2)`` for ``(left, right)`` feet.
    """
    h = sole[..., 2] - sole_floor
    v = np.linalg.norm(np.gradient(sole[..., :2], 1.0 / fps, axis=0), axis=-1)
    near = (h < contact_height) & (v < contact_speed)
    return np.stack([near[:, :n_left].any(1), near[:, n_left:].any(1)], axis=1)


def start_pose(
    m: mujoco.MjModel,
    cal_qpos: np.ndarray,
    root_model_pos: np.ndarray,
    pelvis_pos: np.ndarray,
    quat0: np.ndarray,
    lmap: LandmarkMap,
) -> np.ndarray:
    """Place the calibration pose onto the first frame's pelvis position and orientation.

    Args:
        m: Compiled MuJoCo model with a free root joint.
        cal_qpos: Calibration generalized coordinates ``(nq,)``.
        root_model_pos: Calibration-frame pelvis/root reference point in world meters ``(3,)``.
        pelvis_pos: First-frame target pelvis world position ``(3,)``.
        quat0: First-frame target ``wxyz`` orientations ``(O, 4)``.
        lmap: Landmark map containing the ``pelvis`` orientation entry.

    Returns:
        Initial generalized coordinate vector ``(nq,)`` aligned to frame 0.
    """
    q = cal_qpos.copy()
    k = [o.body for o in lmap.orientations].index("pelvis")
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    Rp = np.empty(9)
    mujoco.mju_quat2Mat(Rp, quat0[k])
    R_delta = Rp.reshape(3, 3) @ d.xmat[m.body("pelvis").id].reshape(3, 3).T
    root_jnt = next(
        j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
    )
    root_body = int(m.jnt_bodyid[root_jnt])
    qr = np.empty(4)
    mujoco.mju_mat2Quat(qr, (R_delta @ d.xmat[root_body].reshape(3, 3)).ravel())
    adr = int(m.jnt_qposadr[root_jnt])
    q[adr + 3 : adr + 7] = qr
    q[adr : adr + 3] = pelvis_pos - R_delta @ (root_model_pos - d.xpos[root_body])
    return q


def ground_clip(
    m: mujoco.MjModel,
    lmap: LandmarkMap,
    targets: ClipTargets,
    qpos: np.ndarray,
    contact: np.ndarray,
    ground_sigma: float,
) -> tuple[np.ndarray, ClipTargets, np.ndarray]:
    """Shift free-joint root height and target ``z`` so standing feet touch ``z = 0``.

    Args:
        m: Compiled MuJoCo model with a free root joint.
        lmap: Landmark map defining foot collision bodies.
        targets: Unshifted clip targets.
        qpos: Unshifted generalized coordinates ``(T, nq)``.
        contact: Foot contact boolean mask ``(T, 2)``.
        ground_sigma: Smoothing window in seconds for vertical offset ``dz``.

    Returns:
        Tuple ``(qpos_out, targets_out, dz)`` with vertically shifted trajectory,
        shifted :class:`ClipTargets`, and per-frame vertical shift ``dz`` ``(T,)``.
    """
    low, _ = foot_kinematics(m, lmap, qpos)
    if not np.isfinite(low).any():
        dz = np.zeros(len(qpos))
    else:
        valid_c = contact & np.isfinite(low)
        any_c = valid_c.any(1)
        dz = np.full(len(qpos), np.nan)
        dz[any_c] = -np.where(valid_c, low, np.inf)[any_c].min(1)
        if any_c.any():
            t = np.arange(len(qpos))
            dz = np.interp(t, t[any_c], dz[any_c])
        else:
            dz[:] = -np.nanmin(low)
        lift = -np.nanmin(low, axis=1)
        dz = np.maximum(
            smooth(np.maximum(dz, lift), ground_sigma * targets.frequency), lift
        )
    root_jnt = next(
        j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
    )
    qpos_out = qpos.copy()
    qpos_out[:, int(m.jnt_qposadr[root_jnt]) + 2] += dz
    pos_out = targets.pos.copy()
    pos_out[..., 2] += dz[:, None]
    targets_out = ClipTargets(
        targets.frequency,
        pos_out,
        targets.quat,
        targets.seed,
        targets.contact,
        targets.posture,
        targets.quat_mask,
        qpos_out if targets.qpos is not None else None,
    )
    return qpos_out, targets_out, dz


def knee_flexion_meta(
    knee_flexion: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    """Summary statistics of per-side source knee flexion (hyperextension check).

    Args:
        knee_flexion: Mapping from side label (e.g. ``"left"``, ``"right"``) to
            per-frame flexion angles in radians.

    Returns:
        Per-side dictionary with ``min`` (deg) and fractions of frames below ``-2``
        and ``-5`` degrees.
    """
    return {
        side: {
            "min": float(np.degrees(f.min())),
            "frames_below_minus2": float((f < np.radians(-2)).mean()),
            "frames_below_minus5": float((f < np.radians(-5)).mean()),
        }
        for side, f in knee_flexion.items()
    }


# ----------------------------------------------------------------------- output files


def model_tag(model_name: str, version: str) -> str:
    """Cache folder of a model version: ``<model>-<version>``."""
    return f"{model_name}-{version}"


def default_cache_root(model_name: str, version: str) -> Path:
    """``~/.cache/myosuite/mimic/<model>-<version>`` (the refitted clips' root)."""
    return (
        Path.home() / ".cache" / "myosuite" / "mimic" / model_tag(model_name, version)
    )


def find_cache_root(
    model_name: str, version: str, fingerprint: str, probe: str
) -> tuple[Path | None, list[Path]]:
    """The cache folder holding clips that fit the installed body.

    Folders keep the ``<model>-<version>`` name they were fitted under. A release of
    the model package that leaves the body's kinematics alone (same
    :func:`kinematic_fingerprint`) keeps its clips valid, so when the current version's
    folder lacks *probe*, the sibling ``<model>-*`` folders are scanned (sorted) for
    one whose *probe* clip carries *fingerprint* in its metadata.

    Args:
        model_name: Model name.
        version: The installed model version (the myo_sim version).
        fingerprint: The installed body's kinematic fingerprint.
        probe: A clip path relative to the root (e.g. the first listed clip).

    Returns:
        ``(root, tried)``: the folder (``None`` if none fits) and every folder looked at.
    """
    cache = default_cache_root(model_name, version)
    tried = [cache]
    if (cache / probe).is_file():
        return cache, tried
    for sib in sorted(cache.parent.glob(f"{model_name}-*")):
        if sib == cache or not sib.is_dir():
            continue
        tried.append(sib)
        clip = sib / probe
        if clip.is_file() and clip_fits(clip, model_name, fingerprint):
            return sib, tried
    return None, tried


def clip_fits(path: str | Path, model_name: str, fingerprint: str) -> bool:
    """Whether a clip was refitted on *model_name* with kinematic *fingerprint*."""
    meta = read_refit_meta(path) or {}
    return (
        meta.get("model") == model_name and meta.get("model_fingerprint") == fingerprint
    )


def save_refit(
    path: str | Path, model: mujoco.MjModel, qpos: np.ndarray, frequency: float,
    meta: dict[str, Any], *, require_redistributable: bool = False,
) -> None:  # fmt: skip
    """Write a refitted clip in the MuscleMimic trajectory layout the motion library reads.

    Args:
        path: Output ``.npz``.
        model: The model the clip is fitted on (joint names and types).
        qpos: ``(T, nq)`` poses.
        frequency: Frame rate (Hz).
        meta: Metadata stored as JSON under :data:`REFIT_META_KEY`.
        require_redistributable: Refuse to write unless ``meta["license"]``
            allows redistributing derived clips (for files meant to be published).

    Raises:
        PermissionError: With *require_redistributable*, if the licence is missing
            or forbids redistribution (see
            :func:`~myosuite.motion.dataset.ensure_redistributable`).
    """
    if require_redistributable:
        ensure_redistributable(meta.get("license"))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.stem}.",
        suffix=".npz",
        delete=False,
    ) as fh:
        tmp = Path(fh.name)
    try:
        np.savez_compressed(
            tmp,
            qpos=qpos.astype(np.float64),
            joint_names=np.array([model.joint(j).name for j in range(model.njnt)]),
            jnt_type=model.jnt_type.astype(np.int32),
            frequency=np.float64(frequency),
            split_points=np.array([0, len(qpos)], np.int32),
            **{REFIT_META_KEY: np.array(json.dumps(meta, sort_keys=True))},
        )
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def read_refit_meta(path: str | Path) -> dict[str, Any] | None:
    """A clip's refit metadata, or ``None`` for a clip that is not a refit."""
    with np.load(path, allow_pickle=False) as d:
        if REFIT_META_KEY not in d.files:
            return None
        return json.loads(str(d[REFIT_META_KEY]))


def check_refit_meta(
    path: str | Path, model_name: str, version: str, fingerprint: str | None = None
) -> None:
    """Refuse a clip without refit metadata, refitted on another model, or on a body
    whose kinematics differ.

    A clip carrying ``model_fingerprint`` is accepted when it equals *fingerprint*,
    whatever version it was fitted under. A clip without one (fitted before the
    fingerprint was recorded), or a check without *fingerprint*, falls back to the
    version. Either mismatch names the myo_sim version the clip was fitted for.

    Args:
        path: Clip ``.npz``.
        model_name: The env's model name.
        version: The env's model version (the installed myo_sim version).
        fingerprint: The env body's :func:`kinematic_fingerprint`.

    Raises:
        ValueError: On missing metadata or a mismatch.
    """
    meta = read_refit_meta(path)
    if meta is None:
        raise ValueError(f"{path}: not a refitted clip (no {REFIT_META_KEY})")
    got, got_v = meta.get("model"), meta.get("model_version")
    if got != model_name:
        raise ValueError(
            f"{path}: refitted on {got} {got_v}, the env runs {model_name} {version}"
        )
    got_fp = meta.get("model_fingerprint")
    script = "scripts/mimic/retarget_amass.py"
    if fingerprint is not None and got_fp is not None:
        if got_fp == fingerprint:
            return
        why = (f"its body (kinematic fingerprint {got_fp}) differs from the installed "
               f"one ({fingerprint})")  # fmt: skip
        fix = f"retarget the clips again ({script})"
    elif got_v == version:
        return
    else:
        why = "the clip carries no kinematic fingerprint to show that the body is unchanged"
        fix = (f"with myo_sim {got_v} installed, record the fingerprint "
               f"({script} --stamp-fingerprint <clip folder>)")  # fmt: skip
    raise ValueError(
        f"{path}: refitted on {model_name} from myo_sim {got_v}, but myo_sim {version} "
        f"is installed and {why}. Install myo_sim=={got_v}, or {fix}."
    )


def kinematic_fingerprint(
    m: mujoco.MjModel,
    landmark_bodies: Sequence[str],
    feet: Sequence[Sequence[str]],
) -> str:
    """Hash of everything that makes a refitted clip valid for a compiled body.

    A clip stores qpos fitted to the body's geometry, so the hash covers:

    * joints, in qpos order: name, type, ``jnt_qposadr``, body, anchor (``jnt_pos``),
      axis, limited flag and range; and ``qpos0``;
    * the body tree: name, parent and ``pos``/``quat`` offset of every body;
    * the coupling equalities: every active ``mjEQ_JOINT`` with its two joint names and
      polynomial coefficients;
    * the landmark bodies (the retargeting targets' carriers): world position and
      orientation in the default pose;
    * the foot collision geoms (the soles the ground height is fitted to): name, body,
      type, size, pos and quat.

    Dynamics that leave a clip's meaning alone (masses, inertia, muscles, tendons,
    actuators, contact solver parameters, colours) are left out, as are the source's
    inputs (recorded separately, e.g. ``smplh_map_version``). Floats are rounded to
    1e-6 (integers of micro-units), so MuJoCo versions and platforms agree.

    Args:
        m: The compiled body.
        landmark_bodies: Bodies carrying the landmark and orientation targets.
        feet: Body groups whose collision geoms are the soles.

    Returns:
        The first 16 hex digits of the SHA-256 of a sorted-key JSON serialisation.
    """

    def r(x: Any) -> list[int]:
        return (
            np.rint(np.asarray(x, np.float64) * 1e6).astype(np.int64).ravel().tolist()
        )

    def name(obj: mujoco.mjtObj, i: int) -> str | None:
        return mujoco.mj_id2name(m, obj, int(i)) if i >= 0 else None

    J, B = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_BODY
    joints = sorted(range(m.njnt), key=lambda j: int(m.jnt_qposadr[j]))
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    foot_ids = {m.body(b).id for side in feet for b in side}
    doc = {
        "joints": [
            [name(J, j), int(m.jnt_type[j]), int(m.jnt_qposadr[j]),
             name(B, m.jnt_bodyid[j]), r(m.jnt_pos[j]), r(m.jnt_axis[j]),
             int(m.jnt_limited[j]), r(m.jnt_range[j])]
            for j in joints
        ],
        "qpos0": r(m.qpos0),
        "bodies": [
            [name(B, b), int(m.body_parentid[b]), r(m.body_pos[b]), r(m.body_quat[b])]
            for b in range(m.nbody)
        ],
        "couplings": [
            [name(J, m.eq_obj1id[e]), name(J, m.eq_obj2id[e]), r(m.eq_data[e, :5])]
            for e in range(m.neq)
            if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and m.eq_active0[e]
        ],
        "landmarks": [
            [b, r(d.xpos[m.body(b).id]), r(d.xquat[m.body(b).id])]
            for b in sorted(set(landmark_bodies))
        ],
        "feet": [
            [m.geom(g).name, name(B, m.geom_bodyid[g]), int(m.geom_type[g]),
             r(m.geom_size[g]), r(m.geom_pos[g]), r(m.geom_quat[g])]
            for g in range(m.ngeom)
            if m.geom_bodyid[g] in foot_ids
            and (m.geom_contype[g] or m.geom_conaffinity[g])
        ],
    }  # fmt: skip
    blob = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def stamp_fingerprint(
    path: str | Path, model_name: str, version: str, fingerprint: str
) -> bool:
    """Record *fingerprint* in a clip's metadata without refitting it.

    Only a clip refitted on *model_name* at *version* (the installed one, whose body
    *fingerprint* describes) is stamped; every array is rewritten unchanged and the
    qpos is checked byte for byte before the file is replaced.

    Args:
        path: Clip ``.npz``.
        model_name: Model name.
        version: The installed model version (the myo_sim version).
        fingerprint: The installed body's :func:`kinematic_fingerprint`.

    Returns:
        ``True`` if the clip was stamped, ``False`` if it already carried *fingerprint*.

    Raises:
        ValueError: For a clip without refit metadata, of another model or version, or
            carrying another fingerprint.
    """
    path = Path(path)
    meta = read_refit_meta(path)
    if meta is None:
        raise ValueError(f"{path}: not a refitted clip (no {REFIT_META_KEY})")
    if (meta.get("model"), meta.get("model_version")) != (model_name, version):
        raise ValueError(
            f"{path}: refitted on {meta.get('model')} {meta.get('model_version')}, "
            f"not on the installed {model_name} {version}"
        )
    if "model_fingerprint" in meta:
        if meta["model_fingerprint"] == fingerprint:
            return False
        raise ValueError(
            f"{path}: already carries fingerprint {meta['model_fingerprint']}"
        )
    meta["model_fingerprint"] = fingerprint
    with np.load(path, allow_pickle=False) as d:
        arrays = {k: d[k] for k in d.files}
    arrays[REFIT_META_KEY] = np.array(json.dumps(meta, sort_keys=True))
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.stem}.",
        suffix=".npz",
        delete=False,
    ) as fh:
        tmp = Path(fh.name)
    try:
        np.savez_compressed(tmp, **arrays)
        with np.load(tmp, allow_pickle=False) as d:
            q = d["qpos"]
            same = q.dtype == arrays["qpos"].dtype and q.shape == arrays["qpos"].shape
            if not (same and q.tobytes() == arrays["qpos"].tobytes()):
                raise RuntimeError(f"{path}: qpos changed on rewrite; left untouched")
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return True


def refit_clip(
    src: Any,
    model: mujoco.MjModel,
    model_name: str,
    model_version: str,
    lmap: LandmarkMap,
    source: ClipSource,
    config: RefitConfig | None = None,
    thresholds: RefitThresholds | None = None,
    ik: LandmarkIK | None = None,
    model_fingerprint: str | None = None,
    source_path: str | Path | None = None,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Fit one clip onto the model and validate it.

    Args:
        src: Source clip path, :class:`~myosuite.motion.dataset.SourceTrial`, or
            pre-loaded clip object accepted by *source*.
        model: Target model.
        model_name: Its name (metadata).
        model_version: Its version (metadata, e.g. the myo_sim version).
        lmap: Landmark map.
        source: Target source.
        config: Solver options.
        thresholds: Validation limits.
        ik: A solver to reuse (built from *model*, *lmap*, *config* otherwise).
        model_fingerprint: The body's :func:`kinematic_fingerprint` (metadata).
        source_path: Optional file path hashed for ``source_sha256`` when *src* is an
            in-memory sub-clip dictionary.

    Returns:
        ``(qpos, frequency, meta)``; ``meta`` holds the source, its hash, the model
        (name, version and fingerprint),
        the landmark map version, solver stats and :func:`validate_refit`'s metrics,
        plus ``license``: the :class:`~myosuite.motion.dataset.SourceTrial`'s, or the
        licence embedded in a refitted source clip (``extra["source_license"]``)
        when the trial has none or the embedded one forbids redistribution. Joint-space targets (``targets.qpos`` set) are projected,
        not fitted, and report zero iterations.
    """
    import time  # noqa: PLC0415

    ik = ik or LandmarkIK(model, lmap, config)
    targets = source.targets(src, model, lmap)
    t0 = time.perf_counter()
    if targets.qpos is not None:
        qpos = ik.project(targets.qpos)
        iters = np.zeros(len(qpos), np.int32)
    else:
        qpos, iters = ik.fit(
            targets.pos, targets.quat, targets.seed, targets.posture, targets.quat_mask
        )
    qpos, targets, extra = source.finish(ik, targets, qpos)
    seconds = time.perf_counter() - t0
    metrics = validate_refit(ik, targets, qpos, thresholds)
    if source_path is None and isinstance(src, SourceTrial):
        src_label, src_hash = src.source_label(), source_trial_sha256(src)
    else:
        hash_src = source_path if source_path is not None else src
        src_label, src_hash = str(hash_src), file_sha256(hash_src)
    lic = (
        src.license.as_dict() if isinstance(src, SourceTrial) and src.license else None
    )
    # A refitted source clip's own licence wins when it forbids redistribution
    # (or when the trial has none), so a restriction cannot be relabelled away.
    embedded = extra.pop("source_license", None)
    if embedded is not None and (
        lic is None
        or not DatasetLicense.from_mapping(embedded).redistributable_derivatives
    ):
        lic = dict(embedded)
    meta = {
        "source": src_label,
        "source_format": source.name,
        "source_sha256": src_hash,
        "model": model_name,
        "model_version": model_version,
        **({"model_fingerprint": model_fingerprint} if model_fingerprint else {}),
        "landmark_map": lmap.name,
        "landmark_map_version": lmap.version,
        "solver": asdict(ik.config),
        "fit_seconds": seconds,
        "iterations_mean": float(iters.mean()),
        "iterations_max": int(iters.max()),
        "metrics": metrics,
        **({"license": lic} if lic is not None else {}),
        **extra,
    }
    return qpos, targets.frequency, meta


def merge_quality_flags(*flag_lists: Sequence[str] | None) -> list[str]:
    """Order-preserving union of clip and curation quality-flag lists."""
    seen: dict[str, None] = {}
    for flags in flag_lists:
        if flags:
            for item in flags:
                seen.setdefault(str(item), None)
    return list(seen)


def summarize(metas: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate measured metrics, their clip counts, and the flagged list.

    Each statistic has a ``count`` of clips with that measurement. If none is
    available, its median, p95 and max are ``None``.
    """
    ms = [x["metrics"] for x in metas]

    def col(k: str) -> np.ndarray:
        return np.array([x[k] for x in ms if x[k] is not None], np.float64)

    keys = ("landmark_rmse_mm", "landmark_max_mm", "orientation_mean_deg",
            "coupling_residual", "limit_violations", "penetration_mm", "sliding_mps",
            "contact_float_mm_median", "contact_float_mm_p95", "velocity_spikes",
            "limit_stops", "joint_speed_max_rps")  # fmt: skip
    stats = {}
    for k in keys:
        values = col(k)
        stats[k] = {
            "count": len(values),
            "median": float(np.median(values)) if values.size else None,
            "p95": float(np.percentile(values, 95)) if values.size else None,
            "max": float(values.max()) if values.size else None,
        }
    frames = sum(x["frames"] for x in ms)
    flagged = [
        {
            "source": x["source"],
            "flags": merge_quality_flags(x["metrics"]["flags"], x.get("quality_flags")),
        }
        for x in metas
        if x["metrics"]["flags"] or x.get("quality_flags")
    ]
    return {
        "clips": len(metas),
        "frames": frames,
        "fit_ms_per_frame": 1e3 * sum(x["fit_seconds"] for x in metas) / max(frames, 1),
        "stats": stats,
        "flagged": flagged,
    }


def is_cached_refit(
    dst: str | Path,
    src: str | Path,
    *,
    fingerprint: str,
    model_version: str,
    landmark_map_version: str,
    solver: dict[str, Any],
    extra_checks: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Return existing refit metadata at *dst* if up to date for *src*, else ``None``."""
    dst_path = Path(dst)
    if not dst_path.exists():
        return None
    meta = read_refit_meta(dst_path)
    if not meta:
        return None
    same_body = (
        meta["model_fingerprint"] == fingerprint
        if "model_fingerprint" in meta
        else meta.get("model_version") == model_version
    )
    if not (
        same_body
        and meta.get("source_sha256") == file_sha256(src)
        and meta.get("landmark_map_version") == landmark_map_version
        and meta.get("solver") == solver
    ):
        return None
    if extra_checks and any(meta.get(k) != v for k, v in extra_checks.items()):
        return None
    return meta


def pooled_twist(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pooled regression of left-minus-right axial twist on the knee coupling term."""
    out: dict[str, Any] = {}
    tw = [r["twist"] for r in results if r.get("twist")]
    for key in ("fit",):
        xs = [t[key]["x"] for t in tw if key in t]
        if not xs:
            continue
        x = np.concatenate(xs)
        row = {}
        for body in tw[0][key]["y"]:
            y = np.concatenate([t[key]["y"][body] for t in tw if key in t])
            A = np.stack([x, np.ones_like(x)], 1)
            slope = float(np.linalg.lstsq(A, y, rcond=None)[0][0])
            per = np.array([t[key]["slope"][body] for t in tw if key in t])
            row[body] = {"pooled_slope": slope, "clip_median": float(np.median(per)),
                         "clips_positive": int((per > 0).sum()), "clips": len(per)}  # fmt: skip
        out[key] = row
    return out


def summary_markdown(summary: dict[str, Any], title: str = "Retarget") -> str:
    """Render a batch retargeting summary dictionary as Markdown."""
    s = summary
    lines = [
        f"# {title}: {s['model']} {s['model_version']} ({s['landmark_map']} v{s['landmark_map_version']})",
        "",
        f"{s['clips']} clips, {s['frames']} frames, {s['fit_ms_per_frame']:.2f} ms/frame per worker, "
        f"{s['wall_s']:.1f} s wall on {s['workers']} workers. Errors: {len(s['errors'])}. "
        f"Flagged: {len(s['flagged'])}.",
        "",
        "| metric | median | p95 | max |",
        "|---|---|---|---|",
    ]

    def _fmt(val: float | None) -> str:
        return "-" if val is None else f"{val:.4g}"

    for k, v in s["stats"].items():
        lines.append(
            f"| {k} | {_fmt(v['median'])} | {_fmt(v['p95'])} | {_fmt(v['max'])} |"
        )
    lines += [
        "",
        "Thresholds: " + ", ".join(f"{k}={v}" for k, v in s["thresholds"].items()),
        "",
    ]
    if s.get("twist"):
        lines += ["## Left/right axial-twist asymmetry (straight walks)",
                  "Slope of left-minus-right internal twist (half a stride apart) on the left "
                  "knee coupling term; 0 is symmetric.", "",
                  "| pose | " + " | ".join(next(iter(s["twist"].values()))) + " |",
                  "|---|" + "---|" * len(next(iter(s["twist"].values())))]  # fmt: skip
        for key, row in s["twist"].items():
            cells = [f"{v['pooled_slope']:+.2f} ({v['clips_positive']}/{v['clips']} > 0)"
                     for v in row.values()]  # fmt: skip
            lines.append(f"| {key} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Flagged clips", ""]
    lines += [f"- {f['source']}: {', '.join(f['flags'])}" for f in s["flagged"]] or [
        "none"
    ]
    if s["errors"]:
        lines += ["", "## Errors", ""] + [
            f"- {e['source']}: {e['error']}" for e in s["errors"]
        ]
    return "\n".join(lines) + "\n"


def write_refit_report(
    report_dir: str | Path,
    summary: dict[str, Any],
    metas: Sequence[dict[str, Any]],
    *,
    title: str = "Retarget",
) -> str:
    """Write ``retarget_summary.{json,md}`` and ``retarget_clips.jsonl`` into *report_dir*."""
    report = Path(report_dir)
    report.mkdir(parents=True, exist_ok=True)
    md = summary_markdown(summary, title=title)
    (report / "retarget_summary.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8"
    )
    (report / "retarget_summary.md").write_text(md, encoding="utf-8")
    with (report / "retarget_clips.jsonl").open("w", encoding="utf-8") as f:
        for m in sorted(metas, key=lambda m: m["source"]):
            f.write(json.dumps(m) + "\n")
    return md


def stamp_tree(
    root: str | Path,
    model_name: str,
    version: str,
    fingerprint: str,
    *,
    skip_suffixes: tuple[str, ...] = (".tmp.npz", "_muscles.npz"),
) -> int:
    """Record *fingerprint* across all refitted clips under *root*; return count refused."""
    counts = {"stamped": 0, "already": 0}
    refused = []
    for f in sorted(Path(root).rglob("*.npz")):
        if f.name.endswith(skip_suffixes):
            continue
        try:
            key = (
                "stamped"
                if stamp_fingerprint(f, model_name, version, fingerprint)
                else "already"
            )
            counts[key] += 1
        except ValueError as err:
            refused.append(str(err))
    print(
        f"{model_name} myo_sim {version}, fingerprint {fingerprint}: {counts['stamped']} "
        f"stamped, {counts['already']} already stamped, {len(refused)} refused"
    )
    for msg in refused:
        print("  " + msg)
    return len(refused)


def _mem_available_gb() -> float:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    if sys.platform == "win32":
        import ctypes  # noqa: PLC0415

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MemoryStatusEx(dwLength=ctypes.sizeof(_MemoryStatusEx))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return float(stat.ullAvailPhys) / 2**30
    return float("inf")


def choose_workers(
    requested: int,
    *,
    max_workers: int = 12,
    min_free_gb: float = 12.0,
    worker_gb: float = 0.6,
    verbose: bool = True,
) -> int:
    """Choose worker count within CPU load and available RAM headroom."""
    cores = os.cpu_count() or 1
    load_fn = getattr(os, "getloadavg", None)
    load = float(load_fn()[0]) if load_fn is not None else 0.0
    idle = cores - math.ceil(load) - 4 if load_fn is not None else cores
    mem = _mem_available_gb()
    ram = int((mem - min_free_gb) / worker_gb) if math.isfinite(mem) else max_workers
    n = max(1, min(requested, max_workers, max(1, idle), max(1, ram)))
    if verbose:
        print(
            f"cores {cores}, load {load:.1f}, MemAvailable {mem:.1f} GB -> {n} workers",
            flush=True,
        )
    return n


def collect_clip_files(
    input_path: str | Path,
    *,
    default_dataset: str = "",
    limit: int = 0,
    skip_suffixes: tuple[str, ...] = (".tmp.npz", "_muscles.npz"),
) -> tuple[list[Path], Path, str]:
    """Resolve a single ``.npz`` clip, directory or ``.txt`` list to ``(files, base, dataset)``."""
    src = Path(input_path).expanduser()
    if src.is_file() and src.suffix == ".txt":
        files = [
            Path(line.split("#", 1)[0].strip())
            for line in src.read_text(encoding="utf-8").splitlines()
            if line.split("#", 1)[0].strip()
        ]
        base = Path(os.path.commonpath([str(f.parent) for f in files]))
        dataset = default_dataset or base.name
    elif src.is_file() and src.suffix == ".npz":
        files, base = [src], src.parent
        dataset = default_dataset or base.name
    elif src.is_dir():
        files = [
            f for f in sorted(src.rglob("*.npz")) if not f.name.endswith(skip_suffixes)
        ]
        base = src
        dataset = default_dataset or src.name
    else:
        raise FileNotFoundError(f"input not found or unsupported format: {src}")
    if limit > 0:
        files = files[:limit]
    return files, base, dataset


def empty_summary() -> dict[str, Any]:
    """Empty summary dictionary when zero clips succeeded."""
    return {
        "clips": 0,
        "frames": 0,
        "fit_ms_per_frame": 0.0,
        "stats": {},
        "flagged": [],
        "thresholds": dataclasses.asdict(RefitThresholds()),
    }


__all__ = [
    "ClipSource",
    "ClipTargets",
    "Landmark",
    "LandmarkIK",
    "LandmarkMap",
    "OrientationTarget",
    "REFIT_META_KEY",
    "RefitConfig",
    "RefitThresholds",
    "body_landmarks",
    "calibration_pose",
    "check_refit_meta",
    "choose_workers",
    "clip_fits",
    "collect_clip_files",
    "default_cache_root",
    "empty_summary",
    "file_sha256",
    "find_cache_root",
    "foot_contacts",
    "foot_kinematics",
    "geom_lowest_z",
    "ground_clip",
    "hinge_table",
    "interpolate_gaps",
    "is_cached_refit",
    "joint_space_targets",
    "kinematic_fingerprint",
    "knee_flexion_meta",
    "mat_to_quat",
    "merge_quality_flags",
    "model_tag",
    "orientation_targets",
    "pooled_twist",
    "read_refit_meta",
    "refit_clip",
    "save_refit",
    "segment_angle",
    "smooth",
    "smooth_quat",
    "source_trial_sha256",
    "stamp_fingerprint",
    "stamp_tree",
    "start_pose",
    "summarize",
    "summary_markdown",
    "twist_asymmetry",
    "validate_refit",
    "write_refit_report",
]
