# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Readers and datasets for motion-capture sources, on :mod:`myosuite.motion.dataset`.

Format readers (:class:`~myosuite.biomechanics.retarget.ClipSource`):

* :class:`JointSpaceClipSource` - trajectories already in joint space: OpenSim
  ``.mot`` / ``.sto`` coordinates, retargeted ``.npz`` clips, or in-memory ``qpos``.
  They are projected onto the model's couplings and limits, not landmark-fitted.
* :class:`MarkerClipSource` - optical markers (``.trc``, ``.c3d``; a landmark
  ``.csv`` only as a trial with ``frequency_hz``) or in-memory marker arrays,
  fitted with landmark IK, with an optional static trial.

Datasets (:class:`~myosuite.motion.dataset.TrialCatalog` subclasses):
:class:`AMASSMotionDataset`, :class:`OpenSimMotDataset`, :class:`MarkerMotionDataset`,
:class:`RetargetedNPZDataset`, and :func:`load_manifest_dataset` for JSON manifests.
Retarget their trials with :func:`myosuite.biomechanics.retarget_dataset.retarget_trial`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from myosuite.biomechanics.retarget import (
    ClipSource,
    ClipTargets,
    LandmarkIK,
    LandmarkMap,
    collect_clip_files,
    interpolate_gaps,
    joint_space_targets,
    read_refit_meta,
)
from myosuite.integrations.capture.markers import _read_markers
from myosuite.integrations.citations import AMASS_CITATION, KIT_MOTION_DATABASE_CITATION
from myosuite.integrations.opensim_motion import (
    GAIT2392_SIGNS,
    GROUND_Y_UP,
    opensim_ground_quat,
    opensim_motion_to_qpos,
    read_opensim_motion,
)
from myosuite.integrations.smplh import load_amass
from myosuite.motion.dataset import (
    DatasetLicense,
    ManifestMotionDataset,
    SourceTrial,
    SubjectMetadata,
    TrialCatalog,
)
from myosuite.motion.io import (
    MotionClip,
    expand_motion_clip_to_model,
    load_motion_clip,
)
from myosuite.motion.transforms import points_to_z_up

# AMASS data is distributed under the AMASS licence after registration on the
# project site. Derived clips are marked non-redistributable here; check the
# licence for what applies to your use.
AMASS_RESEARCH_LICENSE = DatasetLicense(
    name="AMASS License",
    url=AMASS_CITATION.project_url,
    citation=AMASS_CITATION.bibtex,
    redistributable_derivatives=False,
    requires_registration=True,
)
# The KIT subset as distributed by AMASS: AMASS terms, both citations.
KIT_AMASS_LICENSE = DatasetLicense(
    name="AMASS License (KIT subset)",
    url=AMASS_CITATION.project_url,
    citation=f"{AMASS_CITATION.bibtex}\n\n{KIT_MOTION_DATABASE_CITATION.bibtex}",
    redistributable_derivatives=False,
    requires_registration=True,
)


def _trial_ids(files: list[Path], base: Path) -> list[str]:
    """Trial ids: paths below *base* without suffix; with it where stems collide.

    Files outside *base* use their stem (or name, on a collision).
    """

    def tid(f: Path, keep_suffix: bool) -> str:
        rel = f.relative_to(base) if f.is_relative_to(base) else Path(f.name)
        return (rel if keep_suffix else rel.with_suffix("")).as_posix()

    short = [tid(f, False) for f in files]
    counts = Counter(short)
    return [
        tid(f, True) if counts[s] > 1 else s for f, s in zip(files, short, strict=True)
    ]


def _check_rate(trial: SourceTrial | None, file_hz: float | None) -> float:
    """Frame rate of a trial and/or its file; they must agree when both are set."""
    trial_hz = None if trial is None else trial.frequency_hz
    if trial_hz is not None and file_hz is not None:
        if not np.isclose(trial_hz, file_hz):
            raise ValueError(
                f"Trial {trial.trial_id!r}: frequency_hz {trial_hz} contradicts "
                f"the file's {file_hz} Hz"
            )
    hz = trial_hz if trial_hz is not None else file_hz
    if hz is None:
        raise ValueError("Trial has no frame rate; set frequency_hz")
    return float(hz)


@dataclass
class JointSpaceClipSource:
    """A :class:`~myosuite.biomechanics.retarget.ClipSource` for joint-space motions.

    Reads OpenSim ``.mot`` / ``.sto`` files (:func:`~myosuite.integrations.opensim_motion.opensim_motion_to_qpos`),
    ``.npz`` clips (:func:`~myosuite.motion.io.load_motion_clip`, mapped by joint
    name when they carry ``joint_names``), or a :class:`~myosuite.motion.dataset.SourceTrial`
    with ``arrays["qpos"]`` (optional ``joint_names``, ``contact``). Unnamed
    coordinates take the model's default pose (``key_qpos[0]``, else ``qpos0``;
    ``qpos0`` for OpenSim files). :func:`~myosuite.biomechanics.retarget.refit_clip`
    projects the motion onto the couplings and limits instead of fitting landmarks;
    ``meta["projection"]`` reports the joints this changed. A retargeted clip's
    embedded licence is returned as ``meta["source_license"]``.

    Attributes:
        rate: OpenSim files only: resample to this rate (Hz); ``None`` uses the
            trial's ``frequency_hz``, else the file's frames.
        root_body: OpenSim files only: body placed by the pelvis coordinates.
        ground_quat: OpenSim files only: OpenSim's ground in the world (``wxyz``).
            The default :data:`~myosuite.integrations.opensim_motion.GROUND_Y_UP`
            keeps OpenSim's x axis, as :func:`~myosuite.motion.transforms.points_to_z_up`
            does for markers of the same lab; ``None`` turns it to the root body's
            heading (``opensim_motion_to_qpos``'s default).
        signs: OpenSim files only: per-coordinate sign into the model convention.
        name: Format tag recorded in the refit metadata.
    """

    rate: float | None = None
    root_body: str | None = "pelvis"
    ground_quat: tuple[float, float, float, float] | None = GROUND_Y_UP
    signs: Mapping[str, float] = field(default_factory=lambda: dict(GAIT2392_SIGNS))
    name: str = "joint-space"
    _last_extra: dict[str, Any] = field(default_factory=dict, init=False, repr=False)

    def targets(
        self, clip: str | Path | SourceTrial, model: mujoco.MjModel, lmap: LandmarkMap
    ) -> ClipTargets:
        """Projected joint-space targets (``ClipTargets.qpos`` set) on *model*."""
        trial = clip if isinstance(clip, SourceTrial) else None
        contact = None
        if trial is not None and "qpos" in trial.arrays:
            names = trial.arrays.get("joint_names")
            raw = MotionClip(
                qpos=np.asarray(trial.arrays["qpos"], np.float64),
                qvel=None,
                site_xpos=None,
                site_names=None,
                qpos_joint_names=None if names is None else [str(n) for n in names],
            )
            qpos = expand_motion_clip_to_model(raw, model).qpos
            hz = _check_rate(trial, None)
            contact = trial.arrays.get("contact")
            self._last_extra = {"joint_space_kind": "memory-qpos"}
        else:
            path = trial.path if trial is not None else Path(clip)
            if path is None:
                raise ValueError(
                    f"Trial {trial.trial_id!r} has no arrays['qpos'] or path"
                )
            suffix = path.suffix.lower()
            if suffix in (".mot", ".sto"):
                if trial is not None and trial.world_frame != "y_up":
                    raise ValueError(
                        f"OpenSim trial {trial.trial_id!r} must be tagged "
                        f"world_frame='y_up' (OpenSim's ground), got {trial.world_frame!r}"
                    )
                rate = self.rate or (trial.frequency_hz if trial is not None else None)
                ground = self.ground_quat
                if ground is None and self.root_body is not None:
                    ground = tuple(
                        opensim_ground_quat(model, model.body(self.root_body).id)
                    )
                mapped = opensim_motion_to_qpos(
                    model,
                    read_opensim_motion(path),
                    rate=rate,
                    root_body=self.root_body,
                    ground_quat=ground,
                    signs=self.signs,
                    project_couplings=False,  # projected below, and reported
                )
                qpos, hz = mapped.qpos, float(round(1.0 / mapped.dt, 6))
                self._last_extra = {
                    "joint_space_kind": "opensim",
                    "mapped_coordinates": list(mapped.coordinates),
                    "unmapped_coordinates": list(mapped.unmapped),
                    "ground_quat": None if ground is None else list(map(float, ground)),
                }
            elif suffix == ".npz":
                loaded = load_motion_clip(path, model.nq, model.nv)
                qpos = expand_motion_clip_to_model(loaded, model).qpos
                hz = _check_rate(trial, loaded.frequency_hz)
                refit = read_refit_meta(path) or {}
                self._last_extra = {
                    "joint_space_kind": "npz",
                    # carried over so a re-read keeps the licence and the valid_mask
                    **(
                        {"source_license": refit["license"]}
                        if refit.get("license")
                        else {}
                    ),
                    **(
                        {"filled_frames": refit["filled_frames"]}
                        if refit.get("filled_frames")
                        else {}
                    ),
                }
            else:
                raise ValueError(f"Unsupported joint-space motion file: {path}")
        ik = LandmarkIK(model, lmap)
        targets = joint_space_targets(ik, qpos, hz, contact)
        self._last_extra["projection"] = _projection_report(ik, qpos, targets.qpos)
        return targets

    def finish(
        self, ik: LandmarkIK, targets: ClipTargets, qpos: np.ndarray
    ) -> tuple[np.ndarray, ClipTargets, dict[str, Any]]:
        """Return *qpos* unchanged with the mapping metadata of the last :meth:`targets`."""
        return qpos, targets, dict(self._last_extra)


def _projection_report(
    ik: LandmarkIK, raw: np.ndarray, projected: np.ndarray, tol: float = 1e-6
) -> dict[str, dict[str, float]]:
    """Largest change per hinge/slide joint made by the coupling/limit projection.

    ``clamped`` lists independent joints moved into their range (a large value
    points at wrong signs or units); ``coupled`` lists joints set by a coupling.
    Values are in radians or metres; joints changed by at most *tol* are omitted.
    """
    m = ik.model
    indep = {int(a) for a in ik.indep_qadr}
    report: dict[str, dict[str, float]] = {"clamped": {}, "coupled": {}}
    for j in range(m.njnt):
        if int(m.jnt_type[j]) not in (
            int(mujoco.mjtJoint.mjJNT_HINGE),
            int(mujoco.mjtJoint.mjJNT_SLIDE),
        ):
            continue
        adr = int(m.jnt_qposadr[j])
        change = float(np.max(np.abs(projected[:, adr] - raw[:, adr])))
        if change > tol:
            kind = "clamped" if adr in indep else "coupled"
            report[kind][m.joint(j).name] = round(change, 6)
    return report


def _fill_gaps(
    pos: np.ndarray, sources: list[str]
) -> tuple[np.ndarray, np.ndarray, dict[str, dict[str, float]]]:
    """Linearly interpolate missing (NaN) landmark samples over time.

    Args:
        pos: ``(T, L, 3)`` positions, NaN where a marker is missing.
        sources: Marker name of each landmark.

    Returns:
        Filled positions (edges hold the nearest sample), the ``(T, L)`` mask of
        filled samples, and per marker the filled fraction and longest gap (frames).
    """
    filled = ~np.isfinite(pos).all(axis=-1)
    out = pos.copy()
    gaps: dict[str, dict[str, float]] = {}
    for i, name in enumerate(sources):
        ok = ~filled[:, i]
        if not ok.any():
            raise ValueError(f"Marker {name!r} is missing in every frame")
        out[:, i] = interpolate_gaps(pos[:, i], ok)
        runs = np.diff(np.flatnonzero(np.diff(np.r_[0, filled[:, i], 0])))[::2]
        gaps[name] = {
            "fraction": round(float(filled[:, i].mean()), 4),
            "longest_frames": int(runs.max(initial=0)),
        }
    return out, filled, gaps


@dataclass
class MarkerClipSource:
    """A :class:`~myosuite.biomechanics.retarget.ClipSource` for optical marker trials.

    Reads markers in metres (:func:`~myosuite.integrations.capture.markers._read_markers`,
    or ``trial.arrays["markers"]`` ``(T, M, 3)`` with ``marker_names``) and rotates
    them from the trial's ``world_frame`` into the Z-up model world. Each landmark's
    ``source`` names its marker. Missing samples (NaN) are linearly interpolated
    over time before the fit (the nearest sample before the first and after the
    last); ``meta["marker_gaps"]`` records each marker's filled fraction and
    longest gap, and ``meta["filled_frames"]`` the frames with any filled marker,
    which :func:`~myosuite.biomechanics.retarget_dataset.retarget_trial` marks
    invalid in the trial's ``valid_mask``. A trial with ``paths["static"]`` records the static
    trial's median marker positions (``meta["static_marker_medians_m"]``, Z-up) for
    segment-scale checks; the static trial does not change the fit.

    This is landmark IK (:class:`~myosuite.biomechanics.retarget.LandmarkIK`, couplings
    exact); :func:`myosuite.integrations.marker_retarget.retarget` is the site-IK
    alternative.

    Attributes:
        world_frame: Frame of plain file paths (trials carry their own).
        name: Format tag recorded in the refit metadata.
    """

    world_frame: str = "z_up"
    name: str = "markers"
    _last_extra: dict[str, Any] = field(default_factory=dict, init=False, repr=False)

    def targets(
        self, clip: str | Path | SourceTrial, model: mujoco.MjModel, lmap: LandmarkMap
    ) -> ClipTargets:
        """Landmark targets ``(T, L, 3)`` on *model* from the marker trajectories."""
        frame, static, file_hz = self.world_frame, {}, None
        if isinstance(clip, SourceTrial):
            frame = clip.world_frame
            if "markers" in clip.arrays:
                names = [str(x) for x in clip.arrays["marker_names"]]
                positions = np.asarray(clip.arrays["markers"], np.float64)
                if positions.ndim != 3 or positions.shape[1:] != (len(names), 3):
                    raise ValueError(
                        f"markers must have shape (T, {len(names)}, 3), got {positions.shape}"
                    )
                if len(set(names)) != len(names) or not all(names):
                    raise ValueError("marker_names must be unique and nonempty")
            else:
                path = clip.paths.get("dynamic", clip.path)
                if path is None:
                    raise ValueError(
                        f"Marker trial {clip.trial_id!r} has no file or arrays"
                    )
                data = _read_markers(path)
                names, positions, file_hz = list(data.names), data.positions, data.rate
            if "static" in clip.paths:
                sdata = _read_markers(clip.paths["static"])
                spos = points_to_z_up(sdata.positions, frame)
                seen = np.isfinite(spos).all(axis=-1).any(axis=0)
                med = np.nanmedian(spos[:, seen], axis=0)  # markers never seen: omitted
                static = {
                    n: [round(float(v), 5) for v in m]
                    for n, m in zip(np.asarray(sdata.names)[seen], med, strict=True)
                }
        else:
            data = _read_markers(clip)
            names, positions, file_hz = list(data.names), data.positions, data.rate
        hz = _check_rate(clip if isinstance(clip, SourceTrial) else None, file_hz)

        positions = points_to_z_up(positions, frame)
        index = {n: i for i, n in enumerate(names)}
        sources = [lm.source for lm in lmap.landmarks]
        missing = [s for s in sources if s not in index]
        if missing:
            raise KeyError(f"Marker trial lacks LandmarkMap sources: {missing}")
        pos, filled, gaps = _fill_gaps(
            positions[:, [index[s] for s in sources]], sources
        )

        T, n_or = len(pos), len(lmap.orientations)
        quat = np.zeros((T, n_or, 4))
        quat[..., 0] = 1.0  # markers give no orientation targets: weight 0 below
        seed = model.qpos0.copy()
        free = [
            j
            for j in range(model.njnt)
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
        ]
        if free:  # root at its first-frame landmark, else above the landmarks' centroid
            adr, root = int(model.jnt_qposadr[free[0]]), int(model.jnt_bodyid[free[0]])
            on_root = [
                i
                for i, lm in enumerate(lmap.landmarks)
                if model.body(lm.body).id == root
            ]
            if on_root:
                seed[adr : adr + 3] = pos[0, on_root[0]]
            else:
                seed[adr : adr + 2] = pos[0].mean(axis=0)[:2]
        self._last_extra = {
            "marker_count": len(names),
            "world_frame_source": frame,
            "marker_gaps": gaps,
            "filled_frames": np.flatnonzero(filled.any(axis=1)).tolist(),
            **({"static_marker_medians_m": static} if static else {}),
        }
        return ClipTargets(
            frequency=float(hz),
            pos=pos,
            quat=quat,
            seed=seed,
            contact=np.zeros((T, 2), bool),
            quat_mask=np.zeros((T, n_or)) if n_or else None,
        )

    def finish(
        self, ik: LandmarkIK, targets: ClipTargets, qpos: np.ndarray
    ) -> tuple[np.ndarray, ClipTargets, dict[str, Any]]:
        """Return *qpos* unchanged with the marker metadata of the last :meth:`targets`."""
        return qpos, targets, dict(self._last_extra)


class AMASSMotionDataset(TrialCatalog):
    """AMASS SMPL+H clips (a folder, ``.txt`` list or one ``.npz``) as a dataset.

    Trial ids are the paths below the root without suffix (``subject/clip``); the
    subject is the clip's parent folder. :meth:`get_trial` reads the clip's gender and
    frame rate. Trials are Z-up (AMASS's world).

    Args:
        root: Folder, ``.txt`` list or single clip.
        name: Dataset name. A name or root folder ``kit`` (any case) selects
            :data:`KIT_AMASS_LICENSE`.
        smplh_source: The :class:`~myosuite.integrations.retarget_smplh.SMPLHSource`
            (``smplh_source(model, body_models)[0]``) serving ``"amass-smplh"``.
        splits: Trial id to split; others get *default_split*.
        default_split: Split of unlisted trials.
        license_meta: Licence; defaults to the AMASS licence (see above).
        limit: Keep only the first *limit* clips (0: all).
    """

    def __init__(
        self,
        root: str | Path,
        *,
        name: str = "amass",
        smplh_source: ClipSource | None = None,
        splits: Mapping[str, str] | None = None,
        default_split: str = "train",
        license_meta: DatasetLicense | None = None,
        limit: int = 0,
    ) -> None:
        files, base, _ = collect_clip_files(
            root,
            default_dataset=name,
            limit=limit,
            # AMASS's per-subject shape.npz is not a clip; skipped before *limit*
            skip_suffixes=(".tmp.npz", "_muscles.npz", "shape.npz"),
        )
        is_kit = "kit" in (name.lower(), base.name.lower())
        lic = license_meta or (KIT_AMASS_LICENSE if is_kit else AMASS_RESEARCH_LICENSE)
        trials = []
        for f, tid in zip(files, _trial_ids(files, base), strict=True):
            trials.append(
                SourceTrial(
                    trial_id=tid,
                    format="amass-smplh",
                    path=f,
                    subject=SubjectMetadata(subject_id=f.parent.name),
                    split=(splits or {}).get(tid, default_split),
                    license=lic,
                )
            )
        sources = {"amass-smplh": smplh_source} if smplh_source is not None else {}
        super().__init__(name, lic, trials, sources=sources)

    def get_trial(self, trial_id: str) -> SourceTrial:
        """The trial with the clip's gender and frame rate read from its file."""
        trial = super().get_trial(trial_id)
        raw = load_amass(trial.path)
        subject = replace(
            trial.subject,
            sex=str(raw["gender"]),
            metadata={"num_betas": int(np.asarray(raw["betas"]).size)},
        )
        return replace(trial, frequency_hz=float(raw["fps"]), subject=subject)


def _files(root: Path, suffixes: tuple[str, ...]) -> tuple[list[Path], Path]:
    """Files under *root* with one of *suffixes* (any case, sorted) and their base folder."""
    if not root.exists():
        raise FileNotFoundError(f"input not found: {root}")
    if root.is_dir():
        found = [f for f in root.rglob("*") if f.suffix.lower() in suffixes]
        return sorted(f for f in found if f.is_file()), root
    if root.suffix.lower() not in suffixes:
        raise ValueError(f"{root.name}: expected one of {suffixes}")
    return [root], root.parent


class OpenSimMotDataset(TrialCatalog):
    """A folder of OpenSim ``.mot`` / ``.sto`` coordinate files as a dataset.

    The first path component of a trial id is its subject. Trials are tagged
    ``world_frame="y_up"`` (OpenSim's ground); :class:`JointSpaceClipSource`
    places that ground in the Z-up world.

    Args:
        root: Folder or single file.
        name: Dataset name.
        license_meta: Licence of the data.
        rate: Resample to this rate (Hz); ``None`` keeps the file's frames.
        signs: Per-coordinate sign into the model convention (gait2392 default).
        splits: Trial id to split (default ``"train"``).
        subjects: Subject id to metadata.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        name: str = "opensim-mot",
        license_meta: DatasetLicense,
        rate: float | None = None,
        signs: Mapping[str, float] = GAIT2392_SIGNS,
        splits: Mapping[str, str] | None = None,
        subjects: Mapping[str, SubjectMetadata] | None = None,
    ) -> None:
        files, base = _files(Path(root), (".mot", ".sto"))
        trials = []
        for f, tid in zip(files, _trial_ids(files, base), strict=True):
            sid = tid.split("/")[0]
            trials.append(
                SourceTrial(
                    trial_id=tid,
                    format="opensim-mot",
                    path=f,
                    subject=(subjects or {}).get(sid, SubjectMetadata(subject_id=sid)),
                    world_frame="y_up",
                    split=(splits or {}).get(tid, "train"),
                    license=license_meta,
                )
            )
        src = JointSpaceClipSource(rate=rate, signs=signs, name="opensim-mot")
        super().__init__(
            name, license_meta, trials, sources={"opensim-mot": src, "joint-space": src}
        )


class MarkerMotionDataset(TrialCatalog):
    """A folder of ``.trc`` / ``.c3d`` marker trials as a dataset.

    Files named ``*static*`` or listed in *static_trials* are calibration trials,
    not trials; *static_trials* maps a trial id or subject id (first path
    component) to the static trial paired with it.

    Args:
        root: Folder or single file.
        name: Dataset name.
        license_meta: Licence of the data.
        world_frame: Frame of the marker positions (``"z_up"`` or ``"y_up"``).
        static_trials: Trial or subject id to static trial file.
        splits: Trial id to split (default ``"train"``).
        subjects: Subject id to metadata.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        name: str = "markers",
        license_meta: DatasetLicense,
        world_frame: str = "z_up",
        static_trials: Mapping[str, str | Path] | None = None,
        splits: Mapping[str, str] | None = None,
        subjects: Mapping[str, SubjectMetadata] | None = None,
    ) -> None:
        files, base = _files(Path(root), (".trc", ".c3d"))
        static = {k: Path(v) for k, v in (static_trials or {}).items()}
        static_resolved = {p.resolve() for p in static.values()}
        files = [
            f
            for f in files
            if f.resolve() not in static_resolved and "static" not in f.stem.lower()
        ]
        trials = []
        for f, tid in zip(files, _trial_ids(files, base), strict=True):
            sid = tid.split("/")[0]
            paths = {"dynamic": f}
            if (pair := static.get(tid, static.get(sid))) is not None:
                paths["static"] = pair
            trials.append(
                SourceTrial(
                    trial_id=tid,
                    format="markers",
                    paths=paths,
                    subject=(subjects or {}).get(sid, SubjectMetadata(subject_id=sid)),
                    world_frame=world_frame,
                    split=(splits or {}).get(tid, "train"),
                    license=license_meta,
                )
            )
        super().__init__(
            name, license_meta, trials, sources={"markers": MarkerClipSource()}
        )


class RetargetedNPZDataset(TrialCatalog):
    """Already-retargeted ``.npz`` clips (e.g. :func:`~myosuite.biomechanics.retarget.save_refit` output).

    A clip whose refit metadata carries a licence that forbids redistribution
    keeps that licence in :func:`~myosuite.biomechanics.retarget_dataset.retarget_trial`
    even when *license_meta* allows it.

    Args:
        root: Folder, ``.txt`` list or single clip.
        name: Dataset name.
        license_meta: Licence of the source data the clips derive from.
        splits: Trial id to split (default ``"train"``).
        limit: Keep only the first *limit* clips (0: all).
    """

    def __init__(
        self,
        root: str | Path,
        *,
        name: str = "retargeted-npz",
        license_meta: DatasetLicense,
        splits: Mapping[str, str] | None = None,
        limit: int = 0,
    ) -> None:
        files, base, _ = collect_clip_files(root, default_dataset=name, limit=limit)
        trials = [
            SourceTrial(
                trial_id=tid,
                format="retargeted-npz",
                path=f,
                split=(splits or {}).get(tid, "train"),
                license=license_meta,
            )
            for f, tid in zip(files, _trial_ids(files, base), strict=True)
        ]
        src = JointSpaceClipSource(name="retargeted-npz")
        super().__init__(
            name,
            license_meta,
            trials,
            sources={"retargeted-npz": src, "joint-space": src},
        )


def load_manifest_dataset(
    manifest: str | Path | Mapping[str, Any],
    *,
    root_dir: str | Path | None = None,
    sources: Mapping[str, ClipSource] | None = None,
) -> ManifestMotionDataset:
    """A JSON manifest dataset with the default readers registered.

    ``"markers"`` reads with :class:`MarkerClipSource`; ``"joint-space"``,
    ``"opensim-mot"`` and ``"retargeted-npz"`` with :class:`JointSpaceClipSource`.
    *sources* adds or replaces readers (e.g. ``"amass-smplh"``).

    Args:
        manifest: Manifest file or parsed content (schema:
            :class:`~myosuite.motion.dataset.ManifestMotionDataset`).
        root_dir: Folder relative trial paths resolve against.
        sources: Extra format readers.
    """
    readers: dict[str, ClipSource] = {
        "markers": MarkerClipSource(),
        "joint-space": JointSpaceClipSource(),
        "opensim-mot": JointSpaceClipSource(name="opensim-mot"),
        "retargeted-npz": JointSpaceClipSource(name="retargeted-npz"),
        **(sources or {}),
    }
    return ManifestMotionDataset(manifest, root_dir=root_dir, sources=readers)


__all__ = [
    "AMASS_RESEARCH_LICENSE",
    "KIT_AMASS_LICENSE",
    "AMASSMotionDataset",
    "JointSpaceClipSource",
    "MarkerClipSource",
    "MarkerMotionDataset",
    "OpenSimMotDataset",
    "RetargetedNPZDataset",
    "load_manifest_dataset",
]
