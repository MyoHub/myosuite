# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""Generic trajectory IO helpers for MuJoCo-based playback."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from myosuite.core.hf_io import default_musclemimic_cache_root
from myosuite.core.model_names import resolve_model_names

_QPOS_NAME_KEYS: tuple[str, ...] = ("qpos_names", "qpos_joint_names", "joint_names")
_QVEL_NAME_KEYS: tuple[str, ...] = ("qvel_names", "qvel_joint_names", "joint_names")


@dataclass(frozen=True)
class MotionClip:
    """Trajectory clip loaded from NPZ.

    ``weights`` is an optional per-frame weight ``(T,)`` (e.g. to down-weight noisy
    frames of a hand-authored trajectory); nothing in MyoSuite reads it, it only
    travels with the clip. ``metadata`` likewise travels with the clip, e.g. the
    per-frame marker error that :func:`myosuite.core.retargeting.retarget` records.
    """

    qpos: np.ndarray
    qvel: np.ndarray | None
    site_xpos: np.ndarray | None
    site_names: list[str] | None
    qpos_joint_names: list[str] | None = None
    qvel_joint_names: list[str] | None = None
    qpos_model_indices: np.ndarray | None = None
    qvel_model_indices: np.ndarray | None = None
    frequency_hz: float | None = None
    source_path: Path | None = None
    weights: np.ndarray | None = None
    site_xmat: np.ndarray | None = None
    site_velocity: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def num_frames(self) -> int:
        return int(self.qpos.shape[0])

    def to_mjdata(self, model: Any, frame: int = 0) -> Any:
        """Return a new ``MjData`` posed at *frame* (``qpos``, ``qvel`` if any), forwarded.

        Args:
            model: Compiled ``mujoco.MjModel`` whose ``qpos``/``qvel`` layout the clip uses.
            frame: Clip frame to start from.

        Returns:
            A new ``mujoco.MjData`` at that frame, after ``mj_forward``.
        """
        import mujoco

        data = mujoco.MjData(model)
        data.qpos[:] = self.qpos[frame]
        if self.qvel is not None and self.qvel.shape[0] > frame:
            data.qvel[:] = self.qvel[frame]
        mujoco.mj_forward(model, data)
        return data

    def __post_init__(self) -> None:
        if self.weights is not None:
            frames = next(
                (
                    int(a.shape[0])
                    for a in (self.qpos, self.qvel, self.site_xpos)
                    if a is not None
                ),
                None,
            )
            if self.weights.ndim != 1 or (
                frames is not None and int(self.weights.shape[0]) != frames
            ):
                raise ValueError(
                    f"MotionClip.weights must have shape ({frames},), "
                    f"got {self.weights.shape}."
                )
        if (
            self.qpos is not None
            and self.qpos_model_indices is None
            and self.qpos_joint_names is None
        ):
            object.__setattr__(
                self,
                "qpos_model_indices",
                np.arange(self.qpos.shape[1], dtype=np.int32),
            )
        if (
            self.qvel is not None
            and self.qvel_model_indices is None
            and self.qvel_joint_names is None
        ):
            object.__setattr__(
                self,
                "qvel_model_indices",
                np.arange(self.qvel.shape[1], dtype=np.int32),
            )


def read_npz_names(npz: np.lib.npyio.NpzFile, key: str) -> list[str]:
    """Return the names stored under *key* of an NPZ opened without pickle.

    Motion files often come from downloads, so they are opened with
    ``allow_pickle=False``: names must be a string (or bytes) array, and a
    pickled object array is refused instead of unpickled.

    Args:
        npz: File returned by ``np.load(path, allow_pickle=False)``.
        key: Key of the name array.

    Returns:
        The names as ``str`` (bytes are decoded as UTF-8).

    Raises:
        ValueError: If *key* holds a pickled object array.
    """
    try:
        raw = np.asarray(npz[key]).reshape(-1)
    except ValueError as err:
        if "allow_pickle" not in str(err):
            raise
        source = getattr(getattr(npz, "zip", None), "filename", None) or "the file"
        raise ValueError(
            f"{key!r} in {source} is a pickled object array, and motion files are "
            "loaded without pickle. Re-save the names as strings: "
            f"np.savez(..., {key}=np.asarray(names, dtype=str))."
        ) from err
    return [n.decode() if isinstance(n, bytes) else str(n) for n in raw.tolist()]


def _decode_name_list(
    npz: np.lib.npyio.NpzFile,
    candidate_keys: tuple[str, ...],
) -> list[str] | None:
    for key in candidate_keys:
        if key not in npz.files:
            continue
        values = read_npz_names(npz, key)
        if not values:
            raise ValueError(f"Motion file metadata key {key!r} is empty.")
        return values
    return None


def _joint_qpos_size(jnt_type: int) -> int:
    import mujoco

    if jnt_type == int(mujoco.mjtJoint.mjJNT_FREE):
        return 7
    if jnt_type == int(mujoco.mjtJoint.mjJNT_BALL):
        return 4
    return 1


def _joint_qvel_size(jnt_type: int) -> int:
    import mujoco

    if jnt_type == int(mujoco.mjtJoint.mjJNT_FREE):
        return 6
    if jnt_type == int(mujoco.mjtJoint.mjJNT_BALL):
        return 3
    return 1


def _build_model_joint_index_map(
    mj_model: Any,
    *,
    use_qvel: bool,
) -> dict[str, np.ndarray]:
    import mujoco

    index_map: dict[str, np.ndarray] = {}
    for joint_id in range(int(mj_model.njnt)):
        joint_name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        if not joint_name:
            continue
        joint_type = int(mj_model.jnt_type[joint_id])
        if use_qvel:
            start = int(mj_model.jnt_dofadr[joint_id])
            size = _joint_qvel_size(joint_type)
        else:
            start = int(mj_model.jnt_qposadr[joint_id])
            size = _joint_qpos_size(joint_type)
        index_map[joint_name] = np.arange(start, start + size, dtype=np.int32)
    return index_map


def _resolve_model_indices(
    *,
    clip_width: int,
    expected_width: int,
    joint_names: list[str] | None,
    mj_model: Any,
    field_name: str,
    use_qvel: bool,
) -> np.ndarray:
    if joint_names is None:
        if clip_width != expected_width:
            raise ValueError(
                f"{field_name} width mismatch: expected {expected_width}, got {clip_width}. "
                f"Provide {field_name}_names/{field_name}_joint_names or joint_names metadata."
            )
        return np.arange(expected_width, dtype=np.int32)

    index_map = _build_model_joint_index_map(mj_model, use_qvel=use_qvel)
    joint_names = resolve_model_names(joint_names, index_map, field_name=field_name)
    missing = sorted(set(joint_names) - set(index_map))
    if missing:
        raise ValueError(
            f"Motion clip {field_name} metadata references unknown model joints: {missing}."
        )

    if len(joint_names) == clip_width:
        counters = {name: 0 for name in joint_names}
        resolved: list[int] = []
        for joint_name in joint_names:
            joint_indices = index_map[joint_name]
            offset = counters[joint_name]
            if offset >= len(joint_indices):
                raise ValueError(
                    f"Motion clip {field_name} metadata over-specifies joint {joint_name!r}."
                )
            resolved.append(int(joint_indices[offset]))
            counters[joint_name] = offset + 1
        incomplete = sorted(
            name for name, count in counters.items() if count != len(index_map[name])
        )
        if incomplete:
            raise ValueError(
                f"Coordinate-level {field_name} metadata must cover complete joints; "
                f"got incomplete coverage for {incomplete}."
            )
        return np.asarray(resolved, dtype=np.int32)

    if len(set(joint_names)) != len(joint_names):
        raise ValueError(
            f"Joint-level {field_name} metadata must not repeat joint names: {joint_names}."
        )
    resolved_arr = np.concatenate([index_map[name] for name in joint_names])
    if int(resolved_arr.size) != clip_width:
        raise ValueError(
            f"{field_name} width {clip_width} does not match the selected model coordinates "
            f"{int(resolved_arr.size)} for joints {joint_names}."
        )
    return resolved_arr.astype(np.int32)


def _default_state(mj_model: Any, *, use_qvel: bool) -> np.ndarray:
    if use_qvel:
        if getattr(mj_model, "key_qvel", None) is not None and int(mj_model.nkey) > 0:
            return np.asarray(mj_model.key_qvel[0], dtype=np.float64)
        return np.zeros(int(mj_model.nv), dtype=np.float64)
    if getattr(mj_model, "key_qpos", None) is not None and int(mj_model.nkey) > 0:
        return np.asarray(mj_model.key_qpos[0], dtype=np.float64)
    return np.asarray(mj_model.qpos0, dtype=np.float64)


def _expand_state_field(
    partial_values: np.ndarray,
    *,
    mj_model: Any,
    model_indices: np.ndarray,
    use_qvel: bool,
) -> np.ndarray:
    default = _default_state(mj_model, use_qvel=use_qvel)
    expanded = np.repeat(default[None, :], partial_values.shape[0], axis=0)
    expanded[:, model_indices] = partial_values
    return expanded


def _resolve_clip_field(
    values: np.ndarray,
    model_indices: np.ndarray | None,
    joint_names: list[str] | None,
    *,
    mj_model: Any,
    field_name: str,
    use_qvel: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(model-ordered values, model indices of the clip columns)``.

    A full-width field that already carries model indices (positional clips get
    ``arange`` in :class:`MotionClip`, expanded clips keep theirs) is in model
    order.  Otherwise the columns are mapped by joint name, at any width, and
    scattered into the model's default state.
    """
    width = int(values.shape[1])
    expected_width = int(mj_model.nv if use_qvel else mj_model.nq)
    if width == expected_width and model_indices is not None:
        return values, np.asarray(model_indices, dtype=np.int32)
    resolved = _resolve_model_indices(
        clip_width=width,
        expected_width=expected_width,
        joint_names=joint_names,
        mj_model=mj_model,
        field_name=field_name,
        use_qvel=use_qvel,
    )
    expanded = _expand_state_field(
        values, mj_model=mj_model, model_indices=resolved, use_qvel=use_qvel
    )
    return expanded, resolved


def expand_motion_clip_to_model(
    clip: MotionClip,
    mj_model: Any,
) -> MotionClip:
    """Map a clip's qpos/qvel columns onto the model by joint name.

    Clips with ``qpos_names`` / ``qvel_names`` or shared ``joint_names``
    metadata are resolved by name at any width: a full-width clip whose joints
    are stored in another order is reordered, and a partial clip is expanded
    to the full model width (missing coordinates take the model's default
    state). Known full-body aliases (including prefixed agent names) are used
    only when the exact joint name is absent. Clips without names must already
    be in model order. The result
    is idempotent: ``expanded.qpos[:, expanded.qpos_model_indices]`` equals the
    clip's own columns.
    """

    expanded_qpos, qpos_indices = clip.qpos, clip.qpos_model_indices
    if clip.qpos is not None:
        expanded_qpos, qpos_indices = _resolve_clip_field(
            clip.qpos,
            clip.qpos_model_indices,
            clip.qpos_joint_names,
            mj_model=mj_model,
            field_name="qpos",
            use_qvel=False,
        )
    expanded_qvel, qvel_indices = clip.qvel, clip.qvel_model_indices
    if clip.qvel is not None:
        expanded_qvel, qvel_indices = _resolve_clip_field(
            clip.qvel,
            clip.qvel_model_indices,
            clip.qvel_joint_names,
            mj_model=mj_model,
            field_name="qvel",
            use_qvel=True,
        )

    return MotionClip(
        qpos=expanded_qpos,
        qvel=expanded_qvel,
        site_xpos=clip.site_xpos,
        site_names=clip.site_names,
        qpos_joint_names=clip.qpos_joint_names,
        qvel_joint_names=clip.qvel_joint_names,
        qpos_model_indices=qpos_indices,
        qvel_model_indices=qvel_indices,
        frequency_hz=clip.frequency_hz,
        source_path=clip.source_path,
        weights=clip.weights,
        site_xmat=clip.site_xmat,
        site_velocity=clip.site_velocity,
        metadata=clip.metadata,
    )


def resolve_motion_path(
    motion_path: str,
    env_name: str = "MyoFullBody",
    cache_root: Path | None = None,
) -> Path:
    """Resolve motion path from absolute, relative, or cache layout."""
    raw = motion_path.strip()
    if not raw:
        raise ValueError("motion_path is empty")
    p = Path(raw).expanduser()
    if p.is_file():
        return p.resolve()
    cwd = Path.cwd() / raw
    if cwd.is_file():
        return cwd.resolve()
    base = cache_root or default_musclemimic_cache_root()
    cached = base / env_name / "gmr" / raw
    if cached.is_file():
        return cached.resolve()
    if not raw.endswith(".npz"):
        cached_npz = cached.with_suffix(".npz")
        if cached_npz.is_file():
            return cached_npz.resolve()
    raise FileNotFoundError(
        "Could not resolve motion_path. Expected absolute/cwd-relative file, "
        f"or cache file under {cached.parent}. "
        "For bundled MyoFullBody demos install huggingface_hub and run "
        "`myosuite-musclemimic-setup-demo-cache --env_name MyoFullBody`, or call "
        "`setup_demo_for_myo_fullbody()` from "
        "`myosuite.integrations.musclemimic.hf_demo_cache`."
    )


def load_motion_clip(
    path: Path,
    expected_nq: int,
    expected_nv: int,
) -> MotionClip:
    """Load motion NPZ and validate core tensor shapes.

    Full-width qpos/qvel arrays are accepted as before. Reduced-width arrays are
    also accepted when the NPZ contains ``qpos_names`` / ``qvel_names`` or
    shared ``joint_names`` metadata.  A clip with such names (at any width)
    must be resolved against a concrete MuJoCo model via
    :func:`expand_motion_clip_to_model` before its columns are used as model
    qpos/qvel. Arrays share a positive frame count; optional ``site_xpos`` has
    shape ``(T, S, 3)``.
    """
    with np.load(path, allow_pickle=False) as npz:
        if "qpos" not in npz.files:
            raise KeyError(f"Motion file missing required key 'qpos': {path}")
        qpos = np.asarray(npz["qpos"], dtype=np.float64)
        if qpos.ndim != 2:
            raise ValueError(f"qpos must be rank-2, got shape {qpos.shape}")
        if qpos.shape[0] == 0:
            raise ValueError("qpos must contain at least one frame")
        qpos_joint_names = _decode_name_list(npz, _QPOS_NAME_KEYS)
        if qpos.shape[1] != expected_nq and qpos_joint_names is None:
            raise ValueError(
                f"qpos width mismatch: expected nq={expected_nq}, got {qpos.shape[1]}"
            )
        qvel: np.ndarray | None = None
        qvel_joint_names: list[str] | None = None
        if "qvel" in npz.files:
            qvel_arr = np.asarray(npz["qvel"], dtype=np.float64)
            qvel_joint_names = _decode_name_list(npz, _QVEL_NAME_KEYS)
            if qvel_arr.ndim != 2:
                raise ValueError(f"qvel must be rank-2, got shape {qvel_arr.shape}")
            if qvel_arr.shape[1] != expected_nv and qvel_joint_names is None:
                raise ValueError(
                    f"qvel width mismatch: expected nv={expected_nv}, got {qvel_arr.shape}"
                )
            qvel = qvel_arr
        site_xpos: np.ndarray | None = None
        if "site_xpos" in npz.files:
            site_xpos = np.asarray(npz["site_xpos"], dtype=np.float64)
            if site_xpos.ndim != 3 or site_xpos.shape[2] != 3:
                raise ValueError(
                    f"site_xpos must have shape (T, S, 3), got {site_xpos.shape}"
                )
        for name, values in (("qvel", qvel), ("site_xpos", site_xpos)):
            if values is not None and values.shape[0] != qpos.shape[0]:
                raise ValueError(
                    f"{name} frame count mismatch: expected {qpos.shape[0]}, got {values.shape[0]}"
                )
        site_names: list[str] | None = None
        if "site_names" in npz.files:
            try:
                site_names = read_npz_names(npz, "site_names")
            except Exception as exc:
                import warnings

                warnings.warn(
                    f"Could not decode site_names from motion file: {exc}", stacklevel=2
                )
                site_names = None
        frequency_hz: float | None = None
        if "frequency" in npz.files:
            try:
                frequency_hz = float(np.asarray(npz["frequency"]).reshape(()))
            except Exception as exc:
                import warnings

                warnings.warn(
                    f"Could not decode frequency from motion file: {exc}", stacklevel=2
                )
                frequency_hz = None
        weights: np.ndarray | None = None
        if "weights" in npz.files:
            weights = np.asarray(npz["weights"], dtype=np.float64).reshape(-1)
    return MotionClip(
        qpos=qpos,
        qvel=qvel,
        site_xpos=site_xpos,
        site_names=site_names,
        qpos_joint_names=qpos_joint_names,
        qvel_joint_names=qvel_joint_names,
        frequency_hz=frequency_hz,
        source_path=path.resolve(),
        weights=weights,
    )


def check_clip_rate(
    frequency_hz: float | None, ctrl_dt: float, name: str = "clip"
) -> None:
    """Warn when a clip's frame rate differs from the control rate.

    Clips play back one frame per control step, so a clip recorded at another
    rate would run too fast or too slow.

    Args:
        frequency_hz: Clip frame rate, or ``None`` if the clip does not record it.
        ctrl_dt: Control timestep in seconds.
        name: Label used in the warning.
    """
    if frequency_hz is None:
        return
    if abs(frequency_hz * ctrl_dt - 1.0) > 1e-3:
        warnings.warn(
            f"{name} is recorded at {frequency_hz:g} Hz but plays back at the control "
            f"rate {1.0 / ctrl_dt:g} Hz (one frame per step); playback will be "
            "time-scaled.",
            stacklevel=2,
        )


__all__ = [
    "MotionClip",
    "motion_clip_from_states",
    "check_clip_rate",
    "expand_motion_clip_to_model",
    "load_motion_clip",
    "read_npz_names",
    "resolve_motion_path",
]


def _quaternion_norms(
    qpos: np.ndarray, address: int | None, name: str = "qpos"
) -> np.ndarray:
    """Norms ``(T, 1)`` of valid rotations, with the first invalid frame identified."""
    import mujoco  # noqa: PLC0415

    with np.errstate(over="ignore", under="ignore"):
        quat = qpos if address is None else qpos[:, address : address + 4]
        norms = np.linalg.norm(quat, axis=1, keepdims=True)
    invalid = ~np.isfinite(norms[:, 0]) | (norms[:, 0] < mujoco.mjMINVAL)
    if invalid.any():
        frame = int(np.flatnonzero(invalid)[0])
        location = "" if address is None else f", qpos address {address}"
        raise ValueError(
            f"{name} quaternion at frame {frame}{location} must have "
            f"a finite norm >= {mujoco.mjMINVAL:g}; got {norms[frame, 0]:g}"
        )
    return norms


def _frame_velocities(model: Any, qpos: np.ndarray, dt: float) -> np.ndarray:
    """Average adjacent MuJoCo velocities, using one interval at each endpoint."""
    import mujoco  # noqa: PLC0415

    qvel = np.zeros((len(qpos), model.nv))
    if len(qpos) > 1:
        # Differentiate each interval before averaging so a two-frame turn
        # greater than pi cannot reverse the local angular velocity.
        step = np.empty((len(qpos) - 1, model.nv))
        for t in range(len(step)):
            mujoco.mj_differentiatePos(model, step[t], dt, qpos[t], qpos[t + 1])
        qvel[0], qvel[-1] = step[0], step[-1]
        qvel[1:-1] = 0.5 * (step[:-1] + step[1:])
    return qvel


def motion_clip_from_states(
    model: Any,
    qpos: np.ndarray,
    dt: float,
    sites: tuple[str, ...],
    *,
    qvel: np.ndarray | None = None,
) -> MotionClip:
    """Build site kinematics; supplied qvel preserves the reference states exactly."""
    import mujoco  # noqa: PLC0415

    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    if (
        np.asarray(qpos).ndim != 2
        or np.asarray(qpos).shape[1] != model.nq
        or len(qpos) == 0
        or not np.isfinite(qpos).all()
    ):
        raise ValueError("qpos must contain finite model states")
    supplied_qvel = qvel is not None
    if qvel is not None and (
        np.asarray(qvel).shape != (len(qpos), model.nv) or not np.isfinite(qvel).all()
    ):
        raise ValueError("qvel must contain finite velocities matching qpos")
    original_qvel = qvel
    qpos_f64 = np.asarray(qpos, dtype=np.float64)
    if supplied_qvel:
        qpos = qpos_f64.copy()
        qvel = np.asarray(original_qvel, dtype=float).copy()
    else:
        qvel = _frame_velocities(model, qpos_f64, dt)
        qpos = qpos_f64.astype(np.float32).astype(float)
        qvel = qvel.astype(np.float32).astype(float)
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, n) for n in sites]
    if min(ids, default=0) < 0:
        raise ValueError("Reference site is missing from model")
    data = mujoco.MjData(model)
    xpos = np.zeros((len(qpos), len(sites), 3))
    xmat = np.zeros((len(qpos), len(sites), 3, 3))
    velocity = np.zeros((len(qpos), len(sites), 6))
    for t, q in enumerate(qpos):
        data.qpos[:] = q
        data.qvel[:] = qvel[t]
        mujoco.mj_forward(model, data)
        xpos[t] = data.site_xpos[ids]
        xmat[t] = data.site_xmat[ids[: len(sites)]].reshape(-1, 3, 3)
        for j, sid in enumerate(ids[: len(sites)]):
            mujoco.mj_objectVelocity(
                model, data, mujoco.mjtObj.mjOBJ_SITE, sid, velocity[t, j], 0
            )
    return MotionClip(
        qpos=qpos,
        qvel=qvel,
        site_xpos=xpos[:, : len(sites)],
        site_names=list(sites),
        frequency_hz=1 / dt,
        site_xmat=xmat,
        site_velocity=velocity,
    )
