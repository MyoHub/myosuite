# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""MyoSuite's scaling entry points build ``myo_sim.scale_spec``'s model and replay clips.

A labelled static trial gives the subject's factors, and a motion is retargeted to the scaled
body before it is replayed. The same motion retargeted to the nominal body fails the same checks.

That ``make_env(..., scales=...)`` simulates this model is checked in
``test_scaled_env.py``; the scaling rules and their OpenSim comparison are
tested in myo_sim (``tests/test_scaling.py``, ``tests/test_scale_groups.py``,
``tests/test_opensim_comparison.py``, ``tests/test_opensim_pose_comparison.py``).
"""

from __future__ import annotations

import functools
from pathlib import Path

import mujoco
import numpy as np
import pytest

import myo_sim
from myo_sim.markersets import add_markerset, markerset_path
from myo_sim.physics.joint_coupling import JointCouplings, project_joint_couplings
from myo_sim.scaling import scale_report

from myosuite import make_env
from myosuite.core.body_scaling import scale_model, scale_spec
from myosuite.core.model_builder import ModelBuilder
from myosuite.core.retargeting import retarget
from myosuite.core.trajectory_io import (
    MotionClip,
    expand_motion_clip_to_model,
)
from myosuite.tests.support.optional_deps import (
    build_fullbody_spec,
)
from myosuite.tests.test_scaled_env import _floor_clearance
from myosuite.utils import gym

pytestmark = pytest.mark.tier1

ENV_ID = "myoLegWalk-v0"
FACTORS = {"femur_r": [1.02, 1.07, 0.98], "tibia_l": 1.04}
SEGMENTS = {"femur_r": (1.02, 1.07, 0.98), "tibia_l": (1.04, 1.04, 1.04)}
TOTAL_MASS = 70.0


def _scale_set(path: Path) -> Path:
    rows = "".join(
        f"<Scale><scales>{' '.join(map(repr, values))}</scales>"
        f"<segment>{name}</segment><apply>true</apply></Scale>"
        for name, values in SEGMENTS.items()
    )
    path.write_text(
        "<OpenSimDocument Version='40000'><ScaleSet><objects>"
        f"{rows}</objects></ScaleSet></OpenSimDocument>"
    )
    return path


@pytest.fixture(scope="module")
def spec() -> mujoco.MjSpec:
    return ModelBuilder.from_xml_file(
        gym.spec(ENV_ID).kwargs["model_path"]
    ).build_spec()


@pytest.fixture(params=["factors", "scale_set"])
def scales(request: pytest.FixtureRequest, tmp_path: Path) -> dict[str, object] | Path:
    return FACTORS if request.param == "factors" else _scale_set(tmp_path / "s.xml")


def test_public_entry_points_give_the_library_model(
    spec: mujoco.MjSpec, scales: dict[str, object] | Path
) -> None:
    expected = myo_sim.scale_spec(spec, scales, total_mass=TOTAL_MASS).compile()
    from_spec = scale_spec(spec, scales, total_mass=TOTAL_MASS).compile()
    model = scale_model(spec, scales, total_mass=TOTAL_MASS)
    digest = myo_sim.model_digest(expected)
    assert myo_sim.model_digest(from_spec) == digest
    assert myo_sim.model_digest(model) == digest
    assert digest != myo_sim.model_digest(spec.copy().compile())
    assert model.body_mass.sum() == pytest.approx(TOTAL_MASS)


def test_named_motion_replays_on_scaled_fullbody() -> None:
    source = build_fullbody_spec()
    nominal = source.copy().compile()
    model = scale_model(source, {"femur_r": 1.08})
    assert (model.nq, model.nv, model.nu, model.ntendon) == (
        nominal.nq,
        nominal.nv,
        nominal.nu,
        nominal.ntendon,
    )
    names = [model.joint(i).name for i in range(model.njnt)]
    assert names == [nominal.joint(i).name for i in range(nominal.njnt)]
    # A clip authored against the scaled target, stored in reversed named-joint order.
    qpos = np.repeat(model.qpos0[None], 3, axis=0)
    hinge = next(
        i for i in range(model.njnt) if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
    )
    qpos[:, model.jnt_qposadr[hinge]] += [0, 0.01, 0.02]
    indices: list[int] = []
    for i in reversed(range(model.njnt)):
        start = int(model.jnt_qposadr[i])
        stop = int(model.jnt_qposadr[i + 1]) if i + 1 < model.njnt else model.nq
        indices.extend(range(start, stop))
    clip = MotionClip(
        qpos=qpos[:, indices],
        qvel=None,
        site_xpos=None,
        site_names=None,
        qpos_joint_names=list(reversed(names)),
        frequency_hz=100,
    )
    replay = expand_motion_clip_to_model(clip, model)
    np.testing.assert_allclose(replay.qpos, qpos)
    data = mujoco.MjData(model)
    for frame in replay.qpos:
        data.qpos[:] = frame
        mujoco.mj_forward(model, data)
        assert np.all(np.isfinite(data.site_xpos))
        assert np.all(np.isfinite(data.actuator_length))


# A subject with other proportions, wearing the packaged Rajagopal markers.
MARKER_SET = "opensim_rajagopal2016"
SUBJECT = {
    "pelvis": 1.05,
    "femur_r": 1.08,
    "femur_l": 1.08,
    "tibia_r": 0.95,
    "tibia_l": 0.95,
    "calcn_r": 1.04,
    "calcn_l": 1.04,
}
RATE = 50.0
Y_UP = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])  # OpenSim's lab frame -> z-up


@pytest.fixture(scope="module")
def marked(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """The nominal body with the marker set as sites."""
    marked = spec.copy()
    add_markerset(marked, MARKER_SET, skip_missing=True)
    return marked


@functools.cache
def _labels() -> dict[str, list[str]]:
    """Marker names of each scaled segment."""
    overlay = mujoco.MjSpec.from_file(str(markerset_path(MARKER_SET)))
    return {b: [s.name for s in overlay.sites if s.parent.name == b] for b in SUBJECT}


def _lab_markers(model: mujoco.MjModel, qpos: np.ndarray) -> dict[str, np.ndarray]:
    """Marker tracks ``(T, 3)`` in metres in the y-up lab frame."""
    data = mujoco.MjData(model)
    names = sum(_labels().values(), [])
    tracks = np.zeros((len(qpos), len(names), 3))
    for frame, pose in enumerate(qpos):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        tracks[frame] = [data.site(name).xpos for name in names]
    return {name: tracks[:, i] @ Y_UP for i, name in enumerate(names)}


def _point_pairs(
    model: mujoco.MjModel, static: dict[str, np.ndarray]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """``scales`` of a static frame: marker sites on *model* and their measured positions."""
    return {
        body: (
            np.array([model.site(n).pos for n in names]),
            np.array([static[n][0] for n in names]),
        )
        for body, names in _labels().items()
    }


def _sole_heights(model: mujoco.MjModel, qpos: np.ndarray) -> np.ndarray:
    """Floor clearance per frame; negative inside the floor."""
    return np.array([_floor_clearance(model, pose) for pose in qpos])


def _steps_in_place(model: mujoco.MjModel, frames: int = 25) -> np.ndarray:
    """Alternating leg swings with the lower foot on the floor in every frame."""
    phase = 2 * np.pi * np.arange(frames) / frames
    qpos = np.repeat(model.key_qpos[:1], frames, axis=0)
    for side, shift in (("r", 0.0), ("l", np.pi)):
        for joint, mean, swing in (
            ("hip_flexion", 0.1, 0.35),
            ("knee_angle", 0.5, 0.4),
        ):
            adr = model.joint(f"{joint}_{side}").qposadr[0]
            qpos[:, adr] = mean + swing * np.sin(phase + shift)
    couplings = JointCouplings.from_model(model)
    for pose in qpos:
        project_joint_couplings(couplings, pose)
    qpos[:, 2] -= _sole_heights(model, qpos)
    return qpos


def test_motion_must_be_retargeted_to_the_scaled_body(marked: mujoco.MjSpec) -> None:
    nominal, subject = marked.copy().compile(), scale_model(marked, SUBJECT)
    static = _lab_markers(subject, subject.key_qpos[:1])
    static["R.TH2"] = np.full((1, 3), np.nan)  # one marker is not seen
    scales = _point_pairs(nominal, static)
    factors = scale_report(marked, scales).factors
    for body, factor in SUBJECT.items():
        np.testing.assert_allclose(factors[body], factor, atol=1e-6, err_msg=body)
    scaled = scale_model(marked, scales)
    markers = _lab_markers(subject, _steps_in_place(subject))

    def replay(target: mujoco.MjModel, body: mujoco.MjModel) -> tuple[float, float]:
        """Largest marker error and floor gap (m) on *body* of the clip fitted on *target*."""
        clip = retarget(target, markers, fps=RATE, rotation=Y_UP)
        qpos = expand_motion_clip_to_model(clip, body).qpos
        replayed = _lab_markers(scaled, qpos)
        error = max(
            np.linalg.norm(replayed[n] - markers[n], axis=1).max() for n in markers
        )
        return float(error), float(np.abs(_sole_heights(body, qpos)).max())

    with make_env(ENV_ID, scales=scales) as env:
        assert max(replay(scaled, env.unwrapped.model)) < 1e-3
        # Negative control: the nominal body's joint angles do not fit the subject.
        assert min(replay(nominal, env.unwrapped.model)) > 1e-2
