# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Retarget the trials of a :class:`~myosuite.motion.dataset.MotionDataset` onto a model.

:func:`retarget_trial` reads one :class:`~myosuite.motion.dataset.SourceTrial`
with the dataset's ``ClipSource`` for its format, fits (or, for joint-space
sources, projects) it with :func:`~myosuite.biomechanics.retarget.refit_clip`, and
returns a model-coordinate :class:`~myosuite.motion.dataset.KinematicTrial` whose
metadata records the dataset, trial, split, subject and licence next to the
refit's provenance and quality metrics.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import mujoco
import numpy as np

from myosuite.biomechanics.retarget import (
    ClipSource,
    LandmarkIK,
    LandmarkMap,
    RefitConfig,
    RefitThresholds,
    refit_clip,
)
from myosuite.motion.dataset import DatasetLicense, KinematicTrial, MotionDataset
from myosuite.motion.io import MotionClip


@runtime_checkable
class RetargetableDataset(MotionDataset, Protocol):
    """A :class:`~myosuite.motion.dataset.MotionDataset` that names a reader per format."""

    def clip_source(self, format_name: str) -> ClipSource:
        """The :class:`~myosuite.biomechanics.retarget.ClipSource` reading *format_name*."""
        ...


def retarget_trial(
    dataset: MotionDataset,
    trial_id: str,
    model: mujoco.MjModel,
    model_name: str,
    model_version: str,
    lmap: LandmarkMap,
    *,
    source: ClipSource | None = None,
    config: RefitConfig | None = None,
    thresholds: RefitThresholds | None = None,
    ik: LandmarkIK | None = None,
    model_fingerprint: str | None = None,
) -> KinematicTrial:
    """Retarget one trial of *dataset* onto *model*.

    Args:
        dataset: The dataset holding *trial_id*.
        trial_id: Trial to retarget.
        model: Target model.
        model_name: Its name (metadata).
        model_version: Its version (metadata).
        lmap: Landmark map of the model.
        source: Reader for the trial's format; defaults to
            ``dataset.clip_source(trial.format)`` (:class:`RetargetableDataset`).
        config: Solver options.
        thresholds: Validation limits.
        ik: A solver to reuse.
        model_fingerprint: The body's kinematic fingerprint (metadata).

    Returns:
        A :class:`~myosuite.motion.dataset.KinematicTrial` with ``(T, nq)`` qpos in
        *model*'s order (radians / metres, root quaternion ``wxyz``, Z-up world).
        Every frame is fitted; ``valid_mask`` is ``False`` on the frames the source
        lists in ``meta["filled_frames"]`` (e.g. interpolated marker gaps) and
        ``None`` when there are none. Fit quality is in ``metadata["metrics"]``. ``license`` is the licence name; ``metadata`` is
        the :func:`~myosuite.biomechanics.retarget.refit_clip` meta plus
        ``dataset``, ``trial_id``, ``split``, ``world_frame`` (of the source),
        ``subject`` and ``license`` (a :class:`~myosuite.motion.dataset.DatasetLicense`
        dict: the trial's or dataset's, or the source clip's embedded licence when
        that forbids redistribution; it is what :func:`~myosuite.biomechanics.retarget.save_refit` checks with
        ``require_redistributable=True``). Save it with
        ``save_refit(path, model, trial.clip.qpos, trial.frequency_hz, trial.metadata)``.

    Raises:
        TypeError: If *source* is ``None`` and *dataset* has no ``clip_source``.
    """
    trial = dataset.get_trial(trial_id)
    if source is None:
        if not isinstance(dataset, RetargetableDataset):
            raise TypeError(
                f"Dataset {dataset.name!r} has no clip_source(); pass source=..."
            )
        source = dataset.clip_source(trial.format)
    qpos, freq, meta = refit_clip(
        trial,
        model=model,
        model_name=model_name,
        model_version=model_version,
        lmap=lmap,
        source=source,
        config=config,
        thresholds=thresholds,
        ik=ik,
        model_fingerprint=model_fingerprint,
    )
    lic = trial.license or dataset.license
    fitted = meta.get("license")  # refit_clip keeps a source clip's restriction
    if (
        fitted is not None
        and not DatasetLicense.from_mapping(fitted).redistributable_derivatives
    ):
        lic = DatasetLicense.from_mapping(fitted)
    meta.update(
        dataset=dataset.name,
        trial_id=trial.trial_id,
        split=trial.split,
        world_frame=trial.world_frame,
        subject=trial.subject.as_dict(),
        license=lic.as_dict(),
    )
    if trial.objects:
        meta["objects"] = sorted(trial.objects)
    joint_names = [model.joint(j).name for j in range(model.njnt)]
    clip = MotionClip(
        qpos=qpos,
        qvel=None,
        site_xpos=None,
        site_names=None,
        # named joints let expand_motion_clip_to_model check the joint order
        qpos_joint_names=joint_names if all(joint_names) else None,
        frequency_hz=float(freq),
        source_path=trial.path,
    )
    valid_mask = None
    if meta.get("filled_frames"):
        valid_mask = np.ones(len(qpos), bool)
        valid_mask[meta["filled_frames"]] = False
    return KinematicTrial(
        clip=clip,
        trial_id=trial.trial_id,
        valid_mask=valid_mask,
        subject_id=trial.subject.subject_id or None,
        license=lic.name,
        metadata=meta,
    )


__all__ = ["RetargetableDataset", "retarget_trial"]
