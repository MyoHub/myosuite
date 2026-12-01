# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Composable kinematic and EMG trial contracts for MyoSuite motion datasets.

Supports kinematics-only trajectories (:class:`KinematicTrial`), standalone
surface/intramuscular **EMG-only** recordings (:class:`EMGTrial` with
``kinematics=None``, e.g. NinaPro or GRABMyo), and synchronized multimodal
mocap + EMG trials (:class:`EMGTrial` with ``kinematics`` attached).

The dataset layer describes recordings *before* they are in model coordinates:

* :class:`SourceTrial` points at one recording in its source format (files or
  in-memory arrays: SMPL+H poses, markers, OpenSim coordinates, joint-space qpos)
  with its subject, split, world frame and licence. Retargeting a source trial
  onto a model (:func:`myosuite.biomechanics.retarget_dataset.retarget_trial`)
  yields a model-coordinate :class:`KinematicTrial`.
* :class:`MotionDataset` enumerates source trials by split;
  :class:`TrialCatalog` and :class:`ManifestMotionDataset` implement it for a
  fixed trial list or a declarative JSON manifest.
* :class:`DatasetLicense` and :func:`ensure_redistributable` carry and enforce
  whether derived clips may be redistributed.

This module stays free of the retargeting layer: format readers
(``ClipSource`` objects) are stored and returned untyped and resolved by
:mod:`myosuite.biomechanics` / :mod:`myosuite.integrations`.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from myosuite.motion.io import MotionClip


@dataclass(frozen=True)
class KinematicTrial:
    """Model-coordinate kinematic trial with explicit frame, timing, and validity metadata.

    Args:
        clip: Underlying :class:`~myosuite.motion.io.MotionClip` trajectory.
        trial_id: Unique identifier within a dataset or session.
        frequency_hz: Sampling frequency in Hz when ``clip.frequency_hz`` is unset;
            must agree with ``clip.frequency_hz`` when both are provided.
        world_frame: World-frame convention (default ``"z_up"``).
        quat_order: Quaternion component ordering (default ``"wxyz"``).
        valid_mask: Optional boolean mask of shape ``(T,)`` marking valid frames.
        subject_id: Optional subject identifier.
        license: Optional SPDX or upstream dataset license identifier.
        metadata: Additional provenance or diagnostic metadata.
    """

    clip: MotionClip
    trial_id: str = ""
    frequency_hz: float | None = None
    world_frame: str = "z_up"
    quat_order: str = "wxyz"
    valid_mask: np.ndarray | None = None
    subject_id: str | None = None
    license: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            self.frequency_hz is not None
            and self.clip.frequency_hz is not None
            and not np.isclose(
                self.frequency_hz, self.clip.frequency_hz, rtol=1e-6, atol=1e-9
            )
        ):
            raise ValueError(
                f"frequency_hz ({self.frequency_hz!r}) contradicts "
                f"clip.frequency_hz ({self.clip.frequency_hz!r})"
            )
        resolved_hz = (
            self.frequency_hz
            if self.frequency_hz is not None
            else self.clip.frequency_hz
        )
        if resolved_hz is not None and (
            not np.isfinite(resolved_hz) or resolved_hz <= 0.0
        ):
            raise ValueError(
                f"frequency_hz must be positive and finite, got {resolved_hz!r}"
            )
        object.__setattr__(self, "frequency_hz", resolved_hz)

        n_frames = self.clip.num_frames
        if self.valid_mask is not None:
            mask = np.asarray(self.valid_mask, dtype=bool)
            if mask.shape != (n_frames,):
                raise ValueError(
                    f"valid_mask shape {mask.shape} does not match n_frames ({n_frames},)"
                )
            object.__setattr__(self, "valid_mask", mask)

    @property
    def n_frames(self) -> int:
        """Number of kinematic frames ``T``."""
        return self.clip.num_frames

    @property
    def duration_s(self) -> float | None:
        """Trial duration in seconds when ``frequency_hz`` is known."""
        if self.frequency_hz is None or self.n_frames <= 1:
            return 0.0 if self.n_frames <= 1 and self.frequency_hz else None
        return float(self.n_frames - 1) / float(self.frequency_hz)


@dataclass(frozen=True)
class EMGTrial:
    """Composable EMG recording supporting both EMG-only and synchronized kinematic trials.

    Args:
        signals: Array of shape ``(T_emg, C)`` holding raw or envelope EMG samples.
        channels: Channel names of length ``C`` matching ``signals.shape[1]``.
        sampling_rate_hz: Positive EMG sampling frequency in Hz.
        trial_id: Unique identifier within a dataset or session.
        kinematics: Optional synchronized :class:`KinematicTrial`; ``None`` for
            standalone **EMG-only** trials (e.g. isometric or un-mocapped sEMG).
        units: Signal unit convention (default ``"unknown"``; e.g. ``"mV"``,
            ``"uV"``, ``"peak_normalized"``, ``"mvc_normalized"``).
        muscle_map: Optional mapping from EMG channel name to model actuator/muscle name.
        valid_mask: Optional boolean mask of shape ``(T_emg,)`` or ``(T_emg, C)``.
        time_offset_s: Start time of EMG sample 0 relative to ``kinematics`` frame 0.
        subject_id: Optional subject identifier.
        license: Optional SPDX or upstream dataset license identifier.
        metadata: Additional provenance or calibration metadata.
    """

    signals: np.ndarray
    channels: tuple[str, ...]
    sampling_rate_hz: float
    trial_id: str = ""
    kinematics: KinematicTrial | None = None
    units: str = "unknown"
    muscle_map: dict[str, str] | None = None
    valid_mask: np.ndarray | None = None
    time_offset_s: float = 0.0
    subject_id: str | None = None
    license: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        arr = np.asarray(self.signals, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(
                f"signals must have non-empty 2D shape (T, C), got {arr.shape}"
            )
        ch_tuple = tuple(self.channels)
        if len(ch_tuple) != arr.shape[1]:
            raise ValueError(
                f"len(channels)={len(ch_tuple)} does not match signals.shape[1]={arr.shape[1]}"
            )
        if len(set(ch_tuple)) != len(ch_tuple) or not all(ch_tuple):
            raise ValueError("EMG channel names must be non-empty and unique.")
        if not np.isfinite(self.sampling_rate_hz) or self.sampling_rate_hz <= 0.0:
            raise ValueError(
                f"sampling_rate_hz must be positive and finite, got {self.sampling_rate_hz!r}"
            )
        if not np.isfinite(self.time_offset_s):
            raise ValueError(
                f"time_offset_s must be finite, got {self.time_offset_s!r}"
            )

        object.__setattr__(self, "signals", arr)
        object.__setattr__(self, "channels", ch_tuple)

        if self.valid_mask is not None:
            mask = np.asarray(self.valid_mask, dtype=bool)
            if mask.shape not in {(arr.shape[0],), arr.shape}:
                raise ValueError(
                    f"valid_mask shape {mask.shape} must be ({arr.shape[0]},) or {arr.shape}"
                )
            object.__setattr__(self, "valid_mask", mask)

    @property
    def is_emg_only(self) -> bool:
        """True when no kinematic trajectory is attached to this trial."""
        return self.kinematics is None

    @property
    def n_samples(self) -> int:
        """Number of EMG time samples ``T_emg``."""
        return int(self.signals.shape[0])

    @property
    def n_channels(self) -> int:
        """Number of EMG channels ``C``."""
        return int(self.signals.shape[1])

    @property
    def duration_s(self) -> float:
        """Duration of the EMG recording in seconds."""
        if self.n_samples <= 1:
            return 0.0
        return float(self.n_samples - 1) / float(self.sampling_rate_hz)

    @property
    def timestamps_s(self) -> np.ndarray:
        """Sample timestamps in seconds relative to ``kinematics`` frame 0."""
        return self.time_offset_s + np.arange(self.n_samples, dtype=np.float64) / float(
            self.sampling_rate_hz
        )

    def select_channels(self, names: Sequence[str]) -> EMGTrial:
        """Return a new ``EMGTrial`` restricted to *names* in the requested order."""
        index = {ch: idx for idx, ch in enumerate(self.channels)}
        missing = [ch for ch in names if ch not in index]
        if missing:
            raise KeyError(f"Unknown EMG channel(s): {missing}")
        cols = [index[ch] for ch in names]
        sub_mask = (
            self.valid_mask[:, cols]
            if self.valid_mask is not None and self.valid_mask.ndim == 2
            else self.valid_mask
        )
        sub_map = (
            {ch: self.muscle_map[ch] for ch in names if ch in self.muscle_map}
            if self.muscle_map is not None
            else None
        )
        return EMGTrial(
            signals=self.signals[:, cols],
            channels=tuple(names),
            sampling_rate_hz=self.sampling_rate_hz,
            trial_id=self.trial_id,
            kinematics=self.kinematics,
            units=self.units,
            muscle_map=sub_map,
            valid_mask=sub_mask,
            time_offset_s=self.time_offset_s,
            subject_id=self.subject_id,
            license=self.license,
            metadata=dict(self.metadata),
        )


# Source world frames: "z_up" (MuJoCo, AMASS) or "y_up" (OpenSim, most marker labs).
WORLD_FRAMES: tuple[str, ...] = ("z_up", "y_up")


@dataclass(frozen=True)
class SubjectMetadata:
    """Anthropometric and demographic metadata of a recorded subject.

    Args:
        subject_id: Dataset-local subject identifier.
        height_m: Stature in metres, if known.
        mass_kg: Body mass in kilograms, if known.
        sex: Sex or body-model gender tag (e.g. ``"female"``, ``"male"``, ``"neutral"``).
        age_years: Age in years, if known.
        metadata: Further subject attributes (e.g. limb lengths, SMPL ``betas`` count).
    """

    subject_id: str = ""
    height_m: float | None = None
    mass_kg: float | None = None
    sex: str | None = None
    age_years: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation."""
        return asdict(self)


@dataclass(frozen=True)
class DatasetLicense:
    """Licence, registration and derivative-redistribution terms of a motion dataset.

    The flags record what the dataset's licence allows; they are set by whoever
    configures the dataset and are not checked against the licence text.

    Args:
        name: SPDX identifier (e.g. ``"CC-BY-4.0"``) or the upstream licence name.
        url: Licence or project URL.
        citation: Citation (e.g. BibTeX) requested by the dataset authors.
        redistributable_derivatives: Whether clips derived from the data (e.g.
            retargeted trajectories) may be published or redistributed.
        requires_registration: Whether downloading the source data requires
            registration or credentials.
    """

    name: str
    url: str = ""
    citation: str = ""
    redistributable_derivatives: bool = False
    requires_registration: bool = False

    def as_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation."""
        return asdict(self)

    @classmethod
    def from_mapping(cls, doc: Mapping[str, Any]) -> DatasetLicense:
        """Build from :meth:`as_dict` output or a manifest's ``license`` entry.

        Raises:
            TypeError: If a flag is not a JSON boolean (``"false"`` would be truthy).
        """
        flags = {}
        for key in ("redistributable_derivatives", "requires_registration"):
            value = doc.get(key, False)
            if not isinstance(value, (bool, np.bool_)):
                raise TypeError(f"License {key} must be a boolean, got {value!r}")
            flags[key] = bool(value)
        return cls(
            name=str(doc["name"]),
            url=str(doc.get("url", "")),
            citation=str(doc.get("citation", "")),
            **flags,
        )


def ensure_redistributable(
    license_meta: DatasetLicense | Mapping[str, Any] | None,
) -> None:
    """Raise unless *license_meta* allows redistributing derived clips.

    Args:
        license_meta: A :class:`DatasetLicense` or its :meth:`~DatasetLicense.as_dict`
            form (e.g. ``meta["license"]`` of a refitted clip).

    Raises:
        PermissionError: If *license_meta* is missing or sets
            ``redistributable_derivatives=False``.
    """
    if license_meta is None:
        raise PermissionError(
            "Clip carries no dataset licence metadata; refusing redistributable export."
        )
    lic = (
        license_meta
        if isinstance(license_meta, DatasetLicense)
        else DatasetLicense.from_mapping(
            {"name": "unknown licence", **dict(license_meta)}
        )
    )
    if not lic.redistributable_derivatives:
        raise PermissionError(
            f"Dataset licence {lic.name!r} sets redistributable_derivatives=False; "
            "derived clips may be cached locally but must not be redistributed."
        )


@dataclass(frozen=True)
class SourceTrial:
    """One recording of a :class:`MotionDataset`, in its source format.

    A source trial is a lazy descriptor: files are read, and the data mapped onto
    a model, only by the ``ClipSource`` that serves its *format*. It is distinct
    from :class:`KinematicTrial`, which holds model-coordinate ``qpos``.

    Args:
        trial_id: Unique identifier within the dataset.
        format: Format key resolved by the dataset's ``clip_source(format)``
            (e.g. ``"amass-smplh"``, ``"opensim-mot"``, ``"retargeted-npz"``,
            ``"markers"``, ``"joint-space"``).
        frequency_hz: Frame rate in Hz; ``None`` to read it from the file.
        path: Primary file of a single-file trial.
        paths: Named files of a multi-file trial (e.g. ``{"dynamic": ..., "static": ...}``
            for a marker trial with its static calibration trial).
        arrays: In-memory data instead of files. Keys depend on the format:
            ``qpos`` ``(T, nq)`` in radians/metres with optional ``joint_names``
            (model joint names, as :class:`~myosuite.motion.io.MotionClip`
            ``qpos_joint_names``) and ``contact`` ``(T, 2)`` bool;
            ``markers`` ``(T, M, 3)`` in metres (NaN where a marker is missing)
            with ``marker_names`` ``(M,)``; or AMASS ``poses``/``betas``/``trans``/``gender``.
        subject: Subject metadata.
        world_frame: Frame the source positions are expressed in, one of
            :data:`WORLD_FRAMES`. Readers convert to the Z-up model world.
        split: Dataset split tag (e.g. ``"train"``, ``"val"``, ``"test"``).
        objects: Optional object trajectories of hand-object datasets: positions in
            metres in *world_frame*, orientations as ``wxyz`` quaternions.
        metadata: Further per-trial metadata (curation flags, trim bounds, camera IDs).
        license: Trial-level licence; ``None`` defers to the dataset's licence.
    """

    trial_id: str
    format: str
    frequency_hz: float | None = None
    path: Path | None = None
    paths: dict[str, Path] = field(default_factory=dict)
    arrays: dict[str, Any] = field(default_factory=dict)
    subject: SubjectMetadata = field(default_factory=SubjectMetadata)
    world_frame: str = "z_up"
    split: str = "train"
    objects: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    license: DatasetLicense | None = None

    def __post_init__(self) -> None:
        if self.frequency_hz is not None and (
            not np.isfinite(self.frequency_hz) or self.frequency_hz <= 0.0
        ):
            raise ValueError(
                f"frequency_hz must be positive and finite, got {self.frequency_hz!r}"
            )
        if self.world_frame not in WORLD_FRAMES:
            raise ValueError(
                f"world_frame must be one of {WORLD_FRAMES}, got {self.world_frame!r}"
            )
        if self.path is not None:
            object.__setattr__(self, "path", Path(self.path))
        object.__setattr__(
            self, "paths", {str(k): Path(v) for k, v in self.paths.items()}
        )

    def source_label(self) -> str:
        """Provenance string recorded as a refit's ``meta["source"]``."""
        if self.path is not None:
            return str(self.path)
        if "dynamic" in self.paths:
            return str(self.paths["dynamic"])
        return f"memory://{self.trial_id}"


@runtime_checkable
class MotionDataset(Protocol):
    """A collection of :class:`SourceTrial` recordings with one licence.

    Attributes:
        name: Dataset name recorded in derived clips' metadata.
        license: Dataset licence; a trial's own ``license`` overrides it.
    """

    name: str
    license: DatasetLicense

    def trial_ids(self, split: str | None = None) -> tuple[str, ...]:
        """Ordered trial identifiers, optionally only those of *split*."""
        ...

    def get_trial(self, trial_id: str) -> SourceTrial:
        """The :class:`SourceTrial` named *trial_id*."""
        ...


class TrialCatalog:
    """A :class:`MotionDataset` over a fixed list of trials and their format readers.

    Args:
        name: Dataset name.
        license: Dataset licence.
        trials: Source trials; ``trial_id`` values must be unique.
        sources: Format key to ``ClipSource``
            (:class:`myosuite.biomechanics.retarget.ClipSource`) serving it.
    """

    def __init__(
        self,
        name: str,
        license: DatasetLicense,
        trials: Iterable[SourceTrial],
        *,
        sources: Mapping[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.license = license
        self._trials: dict[str, SourceTrial] = {}
        for trial in trials:
            if trial.trial_id in self._trials:
                raise ValueError(
                    f"Duplicate trial_id {trial.trial_id!r} in dataset {name!r}"
                )
            self._trials[trial.trial_id] = trial
        self._sources: dict[str, Any] = dict(sources or {})

    def trial_ids(self, split: str | None = None) -> tuple[str, ...]:
        """Ordered trial identifiers, optionally only those of *split*."""
        if split is None:
            return tuple(self._trials)
        return tuple(tid for tid, tr in self._trials.items() if tr.split == split)

    def get_trial(self, trial_id: str) -> SourceTrial:
        """The :class:`SourceTrial` named *trial_id*."""
        try:
            return self._trials[trial_id]
        except KeyError:
            raise KeyError(
                f"Unknown trial_id {trial_id!r} in dataset {self.name!r}"
            ) from None

    def clip_source(self, format_name: str) -> Any:
        """The ``ClipSource`` registered for *format_name*."""
        try:
            return self._sources[format_name]
        except KeyError:
            raise KeyError(
                f"Dataset {self.name!r} has no ClipSource for format {format_name!r}; "
                f"registered: {sorted(self._sources)}"
            ) from None


class ManifestMotionDataset(TrialCatalog):
    """A :class:`TrialCatalog` read from a declarative JSON manifest.

    Relative trial paths resolve against *root_dir* (default: the manifest's
    folder, or the working directory for an in-memory manifest). Schema::

        {
          "name": "lab_gait_pilot",
          "license": {"name": "CC-BY-4.0", "url": "...", "citation": "...",
                      "redistributable_derivatives": true,
                      "requires_registration": false},
          "world_frame": "z_up",
          "subjects": {"S01": {"height_m": 1.75, "mass_kg": 72.0, "sex": "female"}},
          "trials": [
            {"trial_id": "S01_walk_01", "format": "markers",
             "paths": {"dynamic": "trials/S01_walk_01.trc",
                       "static": "trials/S01_static.trc"},
             "world_frame": "y_up", "subject_id": "S01", "split": "train"},
            {"trial_id": "S01_walk_01_ik", "format": "opensim-mot",
             "path": "trials/S01_walk_01.mot", "world_frame": "y_up",
             "subject_id": "S01", "split": "train"}
          ]
        }

    A trial may give ``path`` or ``paths`` (named files), ``frequency_hz``, and its
    own ``world_frame`` (default: the manifest's), ``license``, ``objects`` and
    ``metadata``.
    OpenSim trials must be ``"y_up"``.

    Args:
        manifest: Manifest file or its parsed content.
        root_dir: Folder relative trial paths resolve against.
        sources: Format key to ``ClipSource``; see
            :func:`myosuite.integrations.motion_datasets.load_manifest_dataset`
            for a loader with the default readers registered.
    """

    def __init__(
        self,
        manifest: str | Path | Mapping[str, Any],
        *,
        root_dir: str | Path | None = None,
        sources: Mapping[str, Any] | None = None,
    ) -> None:
        if isinstance(manifest, (str, Path)):
            manifest_path = Path(manifest)
            doc = json.loads(manifest_path.read_text(encoding="utf-8"))
            base = Path(root_dir) if root_dir is not None else manifest_path.parent
        else:
            doc = dict(manifest)
            base = Path(root_dir) if root_dir is not None else Path.cwd()

        lic = DatasetLicense.from_mapping(doc["license"])
        default_frame = str(doc.get("world_frame", "z_up"))
        subjects = {
            str(sid): SubjectMetadata(
                subject_id=str(sid),
                height_m=row.get("height_m"),
                mass_kg=row.get("mass_kg"),
                sex=row.get("sex"),
                age_years=row.get("age_years"),
                metadata=dict(row.get("metadata", {})),
            )
            for sid, row in doc.get("subjects", {}).items()
        }
        trials: list[SourceTrial] = []
        for row in doc.get("trials", ()):
            sid = str(row.get("subject_id", ""))
            freq = row.get("frequency_hz")
            trials.append(
                SourceTrial(
                    trial_id=str(row["trial_id"]),
                    format=str(row["format"]),
                    frequency_hz=float(freq) if freq is not None else None,
                    path=base / row["path"] if row.get("path") is not None else None,
                    paths={str(k): base / v for k, v in row.get("paths", {}).items()},
                    subject=subjects.get(sid, SubjectMetadata(subject_id=sid)),
                    world_frame=str(row.get("world_frame", default_frame)),
                    split=str(row.get("split", "train")),
                    objects=dict(row.get("objects", {})),
                    metadata=dict(row.get("metadata", {})),
                    license=(
                        DatasetLicense.from_mapping(row["license"])
                        if "license" in row
                        else lic
                    ),
                )
            )
        super().__init__(str(doc["name"]), lic, trials, sources=sources)


__all__ = [
    "WORLD_FRAMES",
    "DatasetLicense",
    "EMGTrial",
    "KinematicTrial",
    "ManifestMotionDataset",
    "MotionDataset",
    "SourceTrial",
    "SubjectMetadata",
    "TrialCatalog",
    "ensure_redistributable",
]
