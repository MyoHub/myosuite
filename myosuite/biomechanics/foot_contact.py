# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Foot-contact cleanup of retargeted motion clips.

Retargeted clips let stance feet slide and hover. :func:`clean_foot_contact` shifts each
foot without turning it and fits the leg to it with
:func:`~myosuite.biomechanics.inverse_kinematics.solve_ik` (footskate cleanup, Kovar et
al., SCA 2002).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import numpy as np
from numpy.typing import ArrayLike
from scipy.ndimage import convolve1d, label, maximum_filter1d, minimum_filter1d

from myosuite.biomechanics.inverse_kinematics import solve_ik
from myosuite.core.retargeting import _collision_geoms, _geom_bottom
from myosuite.physics.joint_coupling import JointCouplings, project_joint_couplings

_ROUND = (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE)
_SCALAR = (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)


@dataclass(frozen=True)
class FootContactConfig:
    """Settings of :func:`clean_foot_contact`.

    Attributes:
        max_hover: A foot in contact that hovers by less than this is in stance [m]. A
            higher foot is in the air, whatever the contact mask says.
        blend_time: Half width of the window that averages the joint changes [s].
    """

    max_hover: float = 0.03
    blend_time: float = 0.05


@dataclass(frozen=True)
class SoleModel:
    """A model with sites at the sole points of its feet.

    Attributes:
        model: The model with the sites. Its ``qpos`` layout is unchanged.
        feet: Body names of each foot.
        sites: Site names of each foot.
        radius: Height of each site above the floor when its geom touches it [m].
    """

    model: mujoco.MjModel
    feet: tuple[tuple[str, ...], ...]
    sites: tuple[tuple[str, ...], ...]
    radius: tuple[tuple[float, ...], ...]

    @classmethod
    def from_spec(cls, spec: mujoco.MjSpec, feet: Sequence[Sequence[str]]) -> SoleModel:
        """Put sites at the centres of the feet's collision spheres and capsule ends.

        Collision geoms of other types, such as the heel pad of myofullbody, get no site
        and count only for the height of the foot.

        Args:
            spec: Spec of the model. It is not modified.
            feet: Body names of each foot (:attr:`~.retarget.LandmarkMap.feet`).

        Returns:
            The compiled model with its sole sites.

        Raises:
            ValueError: If a foot has no collision sphere or capsule.
        """
        spec = spec.copy()
        model = spec.compile()
        feet = tuple(map(tuple, feet))
        sites, radii = [], []
        for foot, bodies in enumerate(feet):
            points = {}
            for geom in map(model.geom, _collision_geoms(model, bodies)):
                if geom.type[0] not in _ROUND:
                    continue
                radius, half_length, _ = geom.size
                if geom.type[0] == mujoco.mjtGeom.mjGEOM_SPHERE:
                    half_length = 0.0  # MuJoCo keeps unused size values.
                axis = np.empty(3)
                mujoco.mju_rotVecQuat(axis, np.array([0, 0, half_length]), geom.quat)
                for end in (axis, -axis) if half_length else (axis,):
                    name = f"sole_{foot}_{len(points)}"
                    body = spec.body(model.body(geom.bodyid[0]).name)
                    body.add_site(name=name, pos=geom.pos + end)
                    points[name] = float(radius)
            if not points:
                raise ValueError(f"No collision sphere or capsule on {list(bodies)}.")
            sites.append(tuple(points))
            radii.append(tuple(points.values()))
        return cls(spec.compile(), feet, tuple(sites), tuple(radii))


def clean_foot_contact(
    soles: SoleModel,
    qpos: ArrayLike,
    dt: float,
    contact: ArrayLike,
    config: FootContactConfig | None = None,
) -> np.ndarray:
    """Keep stance feet from sliding and hovering, and every foot out of the floor.

    The floor is the plane ``z = 0``. A stance is a run of frames in which a foot is in
    *contact* and lower than ``max_hover``.

    * In each stance, the lowest point of the foot stops sliding and stays at its mean
      position. The foot may still roll. The shift is interpolated across the swings.
    * A stance foot is lowered to the floor, and a foot below the floor is lifted. Each
      frame uses the lowest height within ``blend_time``, because the average below
      would otherwise push the foot into the floor. A large shift can still leave
      penetration, which :func:`~.retarget.validate_refit` measures.
    * The joints between the root and the feet follow. Their changes are averaged over
      ``blend_time``, which avoids velocity spikes. Their hinges and slides stay within
      their ranges, and all coupled joints of the model are put on their couplings. The
      rest of the pose is the clip's.

    Args:
        soles: The model with its sole sites. Its root should be a free joint, which
            keeps its pose. Other root joints move like those of the legs.
        qpos: Clip positions ``(T, nq)``.
        dt: Frame interval [s].
        contact: Contact of each foot ``(T, len(soles.sites))``, such as
            :attr:`~.retarget.ClipTargets.contact`.
        config: Settings (defaults if ``None``).

    Returns:
        The cleaned positions ``(T, nq)``.

    Raises:
        ValueError: If *contact* has the wrong shape.
    """
    cfg = config or FootContactConfig()
    model = soles.model
    out = np.array(qpos, dtype=float)
    mask = np.asarray(contact, dtype=bool)
    shape = (len(out), len(soles.sites))
    if mask.shape != shape:
        raise ValueError(f"contact must have shape {shape}, got {mask.shape}.")
    window = np.hanning(2 * round(cfg.blend_time / dt) + 3)[1:-1]
    feet = zip(soles.feet, soles.sites, soles.radius, mask.T)
    goals = [_foot_goals(model, out, *f, len(window), cfg.max_hover) for f in feet]
    goals = np.concatenate(goals, axis=1)
    sites = [name for foot in soles.sites for name in foot]
    joints = _leg_joints(model, sites)
    names = [model.joint(j).name for j in joints]
    change = np.zeros((len(out), model.nv))
    for pose, goal, delta in zip(out, goals, change):
        targets = dict(zip(sites, goal))
        solved = solve_ik(
            model, targets, joints=names, qpos=pose, strict=False, retry=False
        )
        mujoco.mj_differentiatePos(model, delta, 1.0, pose, solved)
    change = convolve1d(change, window / window.sum(), axis=0, mode="nearest")
    for pose, delta in zip(out, change):
        mujoco.mj_integratePos(model, pose, delta, 1.0)
    limited = [
        j for j in joints if model.jnt_limited[j] and model.jnt_type[j] in _SCALAR
    ]
    adr = model.jnt_qposadr[limited]
    out[:, adr] = np.clip(out[:, adr], *model.jnt_range[limited].T)
    project_joint_couplings(JointCouplings.from_model(model), out)
    return out


def _foot_goals(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    bodies: Sequence[str],
    sites: Sequence[str],
    radius: Sequence[float],
    contact: np.ndarray,
    window: int,
    max_hover: float,
) -> np.ndarray:
    """Positions ``(T, S, 3)`` of the sole *sites* of one foot after its shift."""
    data = mujoco.MjData(model)
    ids = [model.site(name).id for name in sites]
    geoms = _collision_geoms(model, bodies)
    frames = np.arange(len(qpos))
    pos = np.empty((len(qpos), len(ids), 3))
    rot = np.empty((len(qpos), len(ids), 3, 3))
    height = np.empty(len(qpos))
    for t, pose in enumerate(qpos):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        pos[t] = data.site_xpos[ids]
        rot[t] = data.site_xmat[ids].reshape(-1, 3, 3)
        height[t] = min(_geom_bottom(model, data, geom) for geom in geoms)
    lowest = (pos[..., 2] - radius).argmin(axis=1)
    stance = contact & (height < max_hover)

    # Each frame adds the motion of the now lowest point of the foot since the frame
    # before, which is zero for a rolling foot.
    path = np.zeros((len(qpos), 2))
    for t in frames[1:]:
        s = lowest[t]
        down = np.array([0, 0, -radius[s]])
        before = pos[t - 1, s] + rot[t - 1, s] @ rot[t, s].T @ down
        path[t] = path[t - 1] + (pos[t, s] + down - before)[:2]
    stances, count = label(stance)
    for i in range(1, count + 1):
        path[stances == i] -= path[stances == i].mean(axis=0)

    shift = np.zeros((len(qpos), 3))
    if count:
        for axis in range(2):
            shift[:, axis] = -np.interp(frames, frames[stance], path[stance, axis])
    floor = minimum_filter1d(height, window)
    planted = maximum_filter1d(stance, window)
    shift[:, 2] = np.where(planted, -floor, np.maximum(-floor, 0))
    return pos + shift[:, None]


def _leg_joints(model: mujoco.MjModel, sites: Sequence[str]) -> list[int]:
    """Joints between the free root and the *sites*."""
    bodies = {int(model.site(name).bodyid[0]) for name in sites}
    for body in range(model.nbody - 1, 0, -1):  # children have higher ids
        if body in bodies:
            bodies.add(int(model.body_parentid[body]))
    free = mujoco.mjtJoint.mjJNT_FREE
    return [
        j
        for j in range(model.njnt)
        if model.jnt_bodyid[j] in bodies and model.jnt_type[j] != free
    ]
