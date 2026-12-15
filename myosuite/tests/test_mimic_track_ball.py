"""Ball and scalar joints in a MyoMimic clip."""

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from myosuite.envs.myo.tasks.mimic.tracking import motion
from myosuite.envs.myo.tasks.mimic.tracking.metrics import tracking_errors
from myosuite.envs.myo.tasks.mimic.tracking.models import ModelInfo, root_offset
from myosuite.terms import mimic_track as mt

pytestmark = pytest.mark.tier2


@pytest.fixture
def model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string("""
    <mujoco>
      <compiler angle="radian"/>
      <worldbody>
        <body name="pelvis">
          <freejoint name="root"/>
          <geom size=".1"/>
          <body name="arm">
            <joint name="shoulder" type="ball" range="0 1"/>
            <geom size=".1"/>
            <body name="forearm">
              <joint name="elbow" range="-.3 .3"/>
              <geom size=".1"/>
            </body>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """)


def _quat(axis: int, angle: float) -> np.ndarray:
    quat = np.empty(4)
    mujoco.mju_axisAngle2Quat(quat, np.eye(3)[axis], angle)
    return quat


def test_unnamed_free_joint(tmp_path: Path) -> None:
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <body name="pelvis">
        <freejoint/>
        <geom size=".1"/>
        <body name="arm"><joint name="elbow" range="-45 45"/><geom size=".1"/></body>
      </body>
    </worldbody></mujoco>
    """)
    q = np.tile(model.qpos0, (2, 1))
    q[1, [0, 7]] = [0.2, 0.4]
    path = tmp_path / "clip.npz"
    np.savez(
        path, frequency=50.0, joint_names=["", "elbow"], jnt_type=model.jnt_type, qpos=q
    )
    _, pos, quat, joints = motion.load_clip(str(path), ModelInfo(model), np.eye(3))
    np.testing.assert_array_equal(pos, q[:, :3])
    np.testing.assert_array_equal(quat, q[:, 3:7])
    np.testing.assert_array_equal(joints, q[:, 7:])


@pytest.mark.parametrize("canonical", [False, True])
def test_ball_motion(model: mujoco.MjModel, tmp_path: Path, canonical: bool) -> None:
    path = tmp_path / "clip.npz"
    q = np.tile(model.qpos0, (3, 1))
    q[0, 7:11] = _quat(0, 0.6)
    q[1, 7:11] = -_quat(1, 0.6)
    q[2, 7:11] = _quat(1, 1.4)
    q[:, 11] = [0.0, 0.1, 0.5]
    if canonical:
        np.savez(
            path,
            fps=50.0,
            root_pos=q[:, :3],
            root_quat=q[:, 3:7],
            joint_names=["elbow", "shoulder"],
            joint_pos=q[:, [11, 7, 8, 9, 10]],
        )
    else:
        np.savez(
            path,
            frequency=50.0,
            joint_names=["root", "shoulder", "elbow"],
            jnt_type=model.jnt_type,
            qpos=q,
        )
    args = ([str(path)], model, ("pelvis", "arm"), 0.01)
    lib = motion.build_motion_lib(*args, cache_dir=tmp_path / "cache")
    frames = lib.frames
    assert frames["joint_pos"].shape == (5, 5)
    assert frames["joint_vel"].shape == (5, 4)
    np.testing.assert_allclose(
        np.linalg.norm(frames["joint_pos"][:, :4], axis=1), 1.0, atol=1e-7
    )
    np.testing.assert_allclose(
        frames["reset_qpos"][[0, 2, 4], 7:11],
        [_quat(0, 0.6), _quat(1, 0.6), _quat(1, 1.0)],
        atol=1e-7,
    )
    np.testing.assert_allclose(
        frames["reset_qpos"][:, 11], [0.0, 0.05, 0.1, 0.3, 0.3], atol=1e-7
    )
    np.testing.assert_allclose(frames["joint_pos"][4, :4], _quat(1, 1.4), atol=1e-7)
    velocity = np.empty(model.nv)
    mujoco.mj_differentiatePos(model, velocity, 0.02, q[0], q[1])
    np.testing.assert_allclose(frames["reset_qvel"][1], velocity, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        frames["joint_vel"][1], velocity[6:], rtol=1e-6, atol=1e-6
    )
    cached = motion.build_motion_lib(*args, cache_dir=tmp_path / "cache")
    np.testing.assert_array_equal(cached.frames["joint_pos"], frames["joint_pos"])
    assert cached.ref(0).ball_cols == (0,)


def test_ball_score_is_angular_and_sign_invariant(
    model: mujoco.MjModel, tmp_path: Path
) -> None:
    path = tmp_path / "clip.npz"
    q = np.tile(model.qpos0, (2, 1))
    q[:, 7:11] = _quat(0, 0.6)
    np.savez(
        path,
        frequency=50.0,
        joint_names=["root", "shoulder", "elbow"],
        jnt_type=model.jnt_type,
        qpos=q,
    )
    lib = motion.build_motion_lib([str(path)], model, ("pelvis", "arm"), 0.01)
    ref = lib.ref(0)
    empty = np.empty(0)
    state = mt.TrackState(
        root_pos=q[0, :3],
        root_quat=q[0, 3:7],
        root_qvel=np.zeros(6),
        joint_pos=-q[0, 7:],
        joint_vel=np.zeros(4),
        body_pos=lib.frames["body_pos"][0],
        body_rot=np.tile(np.eye(3), (2, 1, 1)),
        body_lin_vel=np.zeros((2, 3)),
        body_ang_vel=np.zeros((2, 3)),
        act=empty,
        excitation=empty,
        touch=empty,
    )
    features = mt.features(np, state)
    assert mt.reward(np, state, features, ref, "qpos", 10.0) == pytest.approx(1.0)
    other = replace(state, joint_pos=np.r_[_quat(0, 0.4), 0.1])
    errors = tracking_errors(
        np, other, features, ref, state.body_pos, state.body_lin_vel, [0, 1]
    )
    assert errors["q_abs"] == pytest.approx(0.15)
    assert errors["q_sq"] == pytest.approx(0.025)
    assert mt.reward(np, other, features, ref, "qpos", 10.0) == pytest.approx(
        np.exp(-0.1)
    )


@pytest.mark.parametrize("corrupt", ["width", "zero", "nan", "overflow"])
def test_reject_malformed_ball(
    model: mujoco.MjModel, tmp_path: Path, corrupt: str
) -> None:
    path = tmp_path / "invalid.npz"
    q = np.tile(model.qpos0, (2, 1))
    types = model.jnt_type.copy()
    if corrupt == "width":
        types[1] = mujoco.mjtJoint.mjJNT_HINGE
        q = q[:, [0, 1, 2, 3, 4, 5, 6, 7, 11]]
    else:
        q[0, 7:11] = {"zero": 0.0, "nan": np.nan, "overflow": 1e200}[corrupt]
    np.savez(
        path,
        frequency=50.0,
        joint_names=["root", "shoulder", "elbow"],
        jnt_type=types,
        qpos=q,
    )
    with np.errstate(over="raise"), pytest.raises(ValueError, match="shoulder"):
        motion.load_clip(str(path), ModelInfo(model), root_offset(model))


@pytest.mark.parametrize("canonical", [False, True])
def test_reject_duplicate_joint(
    model: mujoco.MjModel, tmp_path: Path, canonical: bool
) -> None:
    path = tmp_path / "duplicate.npz"
    q = np.tile(model.qpos0, (2, 1))
    names = ["elbow", "shoulder", "shoulder"]
    joints = np.column_stack((q[:, 11], q[:, 7:11], np.tile(_quat(1, 0.4), (2, 1))))
    if canonical:
        np.savez(
            path,
            fps=50.0,
            root_pos=q[:, :3],
            root_quat=q[:, 3:7],
            joint_names=names,
            joint_pos=joints,
        )
    else:
        np.savez(
            path,
            frequency=50.0,
            joint_names=["root", *names],
            qpos=np.column_stack((q[:, :7], joints)),
        )
    with pytest.raises(ValueError, match="repeat.*shoulder"):
        motion.load_clip(str(path), ModelInfo(model), root_offset(model))


@pytest.mark.parametrize("canonical", [False, True])
def test_half_turn_sign_and_invalid_root(
    model: mujoco.MjModel, tmp_path: Path, canonical: bool
) -> None:
    path = tmp_path / "clip.npz"
    q = np.tile(model.qpos0, (2, 1))

    def frames() -> dict[str, np.ndarray]:
        if canonical:
            np.savez(
                path,
                fps=50.0,
                root_pos=q[:, :3],
                root_quat=q[:, 3:7],
                joint_names=["shoulder", "elbow"],
                joint_pos=q[:, 7:],
            )
        else:
            np.savez(
                path,
                frequency=50.0,
                joint_names=["root", "shoulder", "elbow"],
                qpos=q,
            )
        return motion.build_motion_lib(
            [str(path)], model, ("pelvis", "arm"), 0.01, cache_dir=tmp_path / "cache"
        ).frames

    q[1, 7:11] = [0, 0, 1, 0]
    positive = frames()
    q[1, 7:11] *= -1
    negative = frames()
    for field in ("reset_qpos", "joint_pos", "joint_vel"):
        np.testing.assert_array_equal(positive[field], negative[field])
    np.testing.assert_allclose(
        positive["reset_qpos"][2, 7:11], _quat(1, 1.0), atol=1e-7
    )
    q[0, 3:7] = 0
    with pytest.raises(ValueError, match="root quaternion at frame 0 must have"):
        frames()


def test_fast_rotation_keeps_direction(model: mujoco.MjModel, tmp_path: Path) -> None:
    model.joint("shoulder").range[1] = 2.0
    q = np.tile(model.qpos0, (3, 1))
    for row, angle in zip(q, (-1.6, 0.0, 1.6)):
        mujoco.mju_mulQuat(row[7:11], _quat(2, 0.3), _quat(0, angle))
        mujoco.mju_mulQuat(row[3:7], _quat(1, 0.7), _quat(2, -angle))
    q[:, 0] = [-0.02, 0.0, 0.02]
    path = tmp_path / "fast.npz"
    np.savez(
        path,
        frequency=50.0,
        joint_names=["root", "shoulder", "elbow"],
        jnt_type=model.jnt_type,
        qpos=q,
    )
    frames = motion.build_motion_lib([str(path)], model, ("pelvis", "arm"), 0.02).frames
    # Each interval covers 1.6 rad. The two intervals together exceed pi.
    np.testing.assert_allclose(frames["joint_vel"], [[80, 0, 0, 0]] * 3, atol=1e-7)
    np.testing.assert_allclose(
        frames["root_qvel"], [[1, 0, 0, 0, 0, -80]] * 3, atol=1e-7
    )
    np.testing.assert_array_equal(frames["reset_qvel"][:, 6:], frames["joint_vel"])
    np.testing.assert_array_equal(frames["reset_qvel"][:, :6], frames["root_qvel"])
