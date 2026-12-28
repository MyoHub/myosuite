# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Blender renderer: USD rollout timing, identifiers, policy failures, muscle tubes."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import mujoco
import numpy as np
import pytest

from myosuite.viz import blender_render, muscle_tubes
from myosuite.viz.blender_render import RenderConfig

pytestmark = pytest.mark.tier1


class _Env(gym.Env):
    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_string("""
        <mujoco><option timestep="0.002" gravity="0 0 0"/>
          <asset><mesh name="fixture" vertex="0 0 0 .2 0 0 0 .2 0 0 0 .2"/></asset>
          <worldbody><geom name="goal" type="mesh" mesh="fixture" pos="0 2 0"/>
          <geom name="fence" type="mesh" mesh="fixture" pos="0 -2 0"/>
          <geom name="room" type="mesh" mesh="fixture" pos="0 0 3" contype="0" conaffinity="0"/>
          <body name="carriage"><joint name="slide" type="slide" axis="1 0 0"/>
            <geom name="moving-box" type="box" size=".1 .1 .1"/>
            <geom name="bone" type="mesh" mesh="fixture" contype="0" conaffinity="0"/>
            <site name="anchor" pos="0 0 0"/>
          </body><site name="end" pos="0 1 0"/></worldbody>
          <tendon><spatial name="test-path"><site site="anchor"/><site site="end"/></spatial></tendon>
          <actuator><motor joint="slide"/><muscle name="flexor" tendon="test-path" lengthrange="0.9 1.3" force="10"/></actuator>
        </mujoco>""")
        self.data = mujoco.MjData(self.model)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (1,), dtype=np.float32)
        self.closed = False

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        return self.data.qpos.astype(np.float32), {}

    def step(self, action: np.ndarray) -> tuple:
        self.data.ctrl[:] = action
        mujoco.mj_step(self.model, self.data, nstep=5)
        mujoco.mj_forward(self.model, self.data)
        return self.data.qpos.astype(np.float32), 0.0, False, False, {}

    def close(self) -> None:
        self.closed = True


def _config(output: Path, checkpoint: Path | None = None) -> RenderConfig:
    return RenderConfig(
        env="test",
        output=output,
        checkpoint=checkpoint,
        seconds=0.04,
        fps=50,
        resolution=(128, 128),
        preview=True,
        samples=16,
    )


def test_export_preserves_metres_timing_motion_and_valid_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 100 Hz episode must not inherit USD's centimetres/60 Hz defaults."""
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    import myosuite

    env = _Env()
    monkeypatch.setattr(myosuite, "make_env", lambda _id: env)
    meta = blender_render.export_rollout(_config(tmp_path))
    stage = Usd.Stage.Open(meta["usd"])
    reference = np.load(tmp_path / "reference.npz")
    assert env.closed
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    assert stage.GetTimeCodesPerSecond() == pytest.approx(100)
    assert stage.GetEndTimeCode() == 4
    assert meta["duration"] == pytest.approx(0.04)
    assert not np.allclose(reference["geom_xpos"][0], reference["geom_xpos"][-1])
    box_id = env.model.geom("moving-box").id
    prim = stage.GetPrimAtPath(f"/World/Mesh_Xform_moving_box_id{box_id}_geom")
    assert prim.IsValid()
    for index in [0, 2, 4]:
        transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(index)
        np.testing.assert_allclose(
            transform.ExtractTranslation(),
            reference["geom_xpos"][index, env.model.geom("moving-box").id],
            atol=1e-7,
        )
    for name in ["goal", "fence"]:
        geom_id = env.model.geom(name).id
        prim = stage.GetPrimAtPath(f"/World/Mesh_Xform_{name}_id{geom_id}_geom")
        assert prim.IsValid()
        assert UsdGeom.Imageable(prim).ComputeVisibility(0) == "inherited"
        assert f"{name}_id{geom_id}_geom" not in meta["scenery_objects"]
        assert f"{name}_id{geom_id}_geom" in meta["static_objects"]
    room = f"room_id{env.model.geom('room').id}_geom"
    assert meta["scenery_objects"] == [room]
    assert meta["tendon_objects"]
    assert all("test_path" in name for name in meta["tendon_objects"])
    bone_id = env.model.geom("bone").id
    assert meta["bone_objects"] == [f"bone_id{bone_id}_geom"]
    assert meta["muscle_objects"] == ["Muscle_flexor"]
    tube = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Muscles/Muscle_flexor"))
    assert tube.GetPointsAttr().GetNumTimeSamples() == 5
    assert np.load(tmp_path / "muscles.npz")["activation"].shape == (5, 1)


def test_sport_graphics_export_animation_without_affecting_camera_bounds(
    tmp_path: Path,
) -> None:
    """The same court strokes follow the agents in USD and stay out of framing."""
    pytest.importorskip("pxr")
    from dataclasses import replace
    from pxr import Usd, UsdGeom

    env = _Env()
    env.model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <geom type="plane" size="6 6 .1"/>
      <body name="a0_pelvis" pos="-.6 0 .5"><freejoint/><geom size=".1"/></body>
      <body name="a1_pelvis" pos=".6 0 .5"><freejoint/><geom size=".1"/></body>
    </worldbody></mujoco>""")
    env.data = mujoco.MjData(env.model)
    poses = np.stack([env.model.qpos0.copy()] * 2)
    poses[1, 0] += 0.25
    clip = tmp_path / "motion.npz"
    np.savez(clip, qpos=poses, frequency=25.0)
    meta = blender_render.export_rollout(
        replace(_config(tmp_path / "export"), motion=clip, scene="sport"), env=env
    )
    stage = Usd.Stage.Open(meta["usd"])
    prim = stage.GetPrimAtPath("/World/Mesh_Xform_Sport_0")
    transform = UsdGeom.Xformable(prim)
    first = np.array(transform.ComputeLocalToWorldTransform(0).ExtractTranslation())
    last = np.array(transform.ComputeLocalToWorldTransform(1).ExtractTranslation())
    np.testing.assert_allclose(last - first, [0.25, 0, 0], atol=1e-6)
    assert "Sport_0" in meta["static_objects"]
    court_meshes = [
        UsdGeom.Mesh(prim)
        for prim in stage.Traverse()
        if prim.GetTypeName() == "Mesh" and prim.GetName().startswith("Mesh_Sport_")
    ]
    assert len(court_meshes) == 194
    assert (
        sum(len(mesh.GetFaceVertexIndicesAttr().Get()) // 3 for mesh in court_meshes)
        <= 2_500
    )
    assert all(len(mesh.GetPointsAttr().Get()) <= 8 for mesh in court_meshes)
    assert max(abs(np.array(meta["bounds"])).ravel()) < 2
    np.testing.assert_array_equal(
        np.load(tmp_path / "export/reference.npz")["qpos"], poses
    )


def test_path_mode_colours_mujoco_segments_by_activation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Thin paths keep MuJoCo's segments and still record each muscle's activation."""
    pytest.importorskip("pxr")
    from dataclasses import replace

    from pxr import Usd

    import myosuite

    env = _Env()
    monkeypatch.setattr(myosuite, "make_env", lambda _id: env)
    meta = blender_render.export_rollout(replace(_config(tmp_path), muscles="paths"))
    tendon = env.model.tendon("test-path").id
    assert meta["muscle_objects"] == [f"_id{tendon}_tendon"]
    assert meta["replaced_tendons"] == []
    assert np.load(tmp_path / "muscles.npz")["activation"].shape == (5, 1)
    assert not Usd.Stage.Open(meta["usd"]).GetPrimAtPath("/World/Muscles").IsValid()


def test_skin_is_exported_as_an_animated_mesh_that_follows_its_bone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A .skn bound to the moving body becomes one animated, UV-mapped USD mesh."""
    pytest.importorskip("pxr")
    import struct
    from dataclasses import replace

    from pxr import Usd, UsdGeom

    import myosuite

    vert = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]], np.float32)
    skn = tmp_path / "skin.skn"
    skn.write_bytes(
        struct.pack("4i", 3, 3, 1, 1)
        + vert.tobytes()
        + np.array([[0, 0], [1, 0.25], [0.5, 1]], np.float32).tobytes()
        + np.arange(3, dtype=np.int32).tobytes()
        + b"carriage".ljust(40, b"\0")
        + np.array([0, 0, 0, 1, 0, 0, 0], np.float32).tobytes()
        + struct.pack("i", 3)
        + np.arange(3, dtype=np.int32).tobytes()
        + np.ones(3, np.float32).tobytes()
    )
    texture = tmp_path / "Tone.PNG"
    texture.write_bytes(b"not decoded at export")
    env = _Env()
    monkeypatch.setattr(myosuite, "make_env", lambda _id: env)
    out = tmp_path / "out"
    meta = blender_render.export_rollout(
        replace(_config(out), skin=skn, skin_style="opaque", skin_texture=texture)
    )
    stage = Usd.Stage.Open(meta["usd"])
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Skin/Skin"))
    assert meta["skin_objects"] == ["Skin"] and meta["skin_style"] == "opaque"
    points = mesh.GetPointsAttr()
    assert points.GetNumTimeSamples() == 5
    qpos = np.load(out / "reference.npz")["qpos"][:, 0]
    for frame in (0, 4):
        np.testing.assert_allclose(
            np.array(points.Get(frame)), vert + [qpos[frame], 0, 0], atol=1e-6
        )
    # UVs with V up (the .skn stores it down the image); the texture travels with the scene.
    np.testing.assert_allclose(
        np.array(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").Get()),
        [[0, 1], [1, 0.75], [0.5, 0]],
    )
    assert meta["skin_texture"] == "skin_texture.png"
    assert (out / "skin_texture.png").read_bytes() == texture.read_bytes()
    with pytest.raises(ValueError, match="needs a skin"):
        RenderConfig(env="x", output=Path("o"), skin_texture=texture)
    with pytest.raises(ValueError, match="not found"):
        RenderConfig(
            env="x", output=Path("o"), skin="fullbody", skin_texture=tmp_path / "no.png"
        )
    with pytest.raises(ValueError, match="skin style"):
        RenderConfig(env="x", output=Path("o"), skin_style="glass")
    with pytest.raises(ValueError, match="alpha"):
        RenderConfig(env="x", output=Path("o"), skin_alpha=0)


def test_muscle_colours_follow_the_mujoco_viewer_on_paths() -> None:
    """Paths blend near-black to red with activation ** 0.25; uniform is validated."""
    colour = blender_render._muscle_colour
    np.testing.assert_allclose(colour(0.0, paths=True), blender_render.PATH_RELAXED)
    np.testing.assert_allclose(colour(1.0, paths=True), blender_render.PATH_ACTIVE)
    halfway = (np.add(blender_render.PATH_RELAXED, blender_render.PATH_ACTIVE)) / 2
    np.testing.assert_allclose(colour(0.5**4, paths=True), halfway)
    np.testing.assert_allclose(colour(1.0, paths=False), blender_render.MUSCLE_ACTIVE)
    RenderConfig(env="x", output=Path("o"), muscle_color="uniform")
    with pytest.raises(ValueError, match="colour"):
        RenderConfig(env="x", output=Path("o"), muscle_color="rainbow")


def test_muscle_tube_keeps_its_volume_as_the_path_shortens() -> None:
    """Shortening a path thickens the belly; the enclosed volume is unchanged."""
    profile = muscle_tubes.radius_profile(0.5)
    assert profile.max() == pytest.approx(1.0, abs=1e-2)
    np.testing.assert_allclose(profile[[0, -1]], muscle_tubes.TENDON_RADIUS_RATIO)
    assert np.argmax(profile) < len(profile) // 2  # belly towards the origin
    lengths = np.array([0.3, 0.2])
    radii = muscle_tubes.belly_radius(4e-5, lengths, profile)
    assert radii[1] > radii[0]
    np.testing.assert_allclose(
        muscle_tubes.belly_volume(radii, lengths, profile), 4e-5, rtol=1e-9
    )
    for length, radius in zip(lengths, radii):
        centre = np.zeros((len(profile), 3))
        centre[:, 2] = np.linspace(0, length, len(profile))
        points, counts, indices = muscle_tubes.tube_mesh(centre, radius * profile)
        assert counts.sum() == len(indices)
        assert indices.max() == len(points) - 1
        ring = points[:-2].reshape(len(profile), muscle_tubes.RING_POINTS, 3)
        np.testing.assert_allclose(
            np.linalg.norm(ring[..., :2], axis=-1),
            np.broadcast_to(radius * profile[:, None], ring.shape[:2]),
            rtol=1e-6,
        )


def test_forearm_muscle_volumes_are_anatomical() -> None:
    """Forearm bellies stay near measured volumes and leave long distal tendons.

    References: Holzbaur et al. 2007, J Biomech 40:742 (adult upper-limb muscle
    volumes; FDS split evenly over its four compartments).
    """
    from myosuite import make_env

    env = make_env("myoHandPoseRandom-v0")
    try:
        env.reset(seed=0)
        model, data = env.unwrapped.model, env.unwrapped.data
        muscles = muscle_tubes.muscle_actuators(model)
        path = data.ten_length[model.actuator_trnid[muscles, 0]]
        peak, fraction = muscle_tubes.muscle_shape(model, path)
        volume = muscle_tubes.belly_volume(
            peak, path, muscle_tubes.radius_profile(fraction)
        )
    finally:
        env.close()
    names = [model.actuator(a).name for a in muscles]
    for name, measured in {"FCR_r": 17e-6, "FCU_r": 26e-6, "FDS3_r": 14e-6}.items():
        assert 0.5 < volume[names.index(name)] / measured < 2
    flexor = names.index("FDS3_r")
    belly_end = (1 - fraction[flexor]) / 4 + fraction[flexor]
    assert belly_end < 0.7  # the belly ends in the forearm, a tendon runs to the finger


def test_large_muscles_take_measured_volumes() -> None:
    """Hip, thigh, calf and shoulder muscles approach their reference volumes.

    Broad muscles on short paths (vasti, gluteals, adductor magnus) stay under
    the slenderness cap, so they reach at least 45% of the reference.
    """
    from myosuite import make_env

    env = make_env("myoMimicFullbody-v0")
    try:
        env.reset(seed=0)
        model, data = env.unwrapped.model, env.unwrapped.data
        muscles = muscle_tubes.muscle_actuators(model)
        path = data.ten_length[model.actuator_trnid[muscles, 0]]
        peak, fraction = muscle_tubes.muscle_shape(model, path)
        volume = muscle_tubes.belly_volume(
            peak, path, muscle_tubes.radius_profile(fraction)
        )
    finally:
        env.close()
    groups = [muscle_tubes._reference_group(model.actuator(a).name) for a in muscles]
    for name, reference in muscle_tubes.REFERENCE_VOLUMES.items():
        side = "_r" if name.islower() else ""
        total = volume[[g == (name, side) for g in groups]].sum()
        assert 0.45 < total / reference <= 1.0 + 1e-6, name


def test_resample_path_is_even_in_arc_length() -> None:
    """Wrap points of uneven spacing become evenly spaced centreline samples."""
    path = np.array([[0, 0, 0], [0.1, 0, 0], [0.1, 0.3, 0.0]])
    points, length = muscle_tubes.resample_path(path, 9)
    assert length == pytest.approx(0.4)
    np.testing.assert_allclose(np.linalg.norm(np.diff(points, axis=0), axis=1), 0.05)


# An extensor whose two pulleys (divisor 2) split its path into three branches:
# origin -> knuckle, then knuckle -> middle and knuckle -> tip on the finger.
_PULLEY_XML = """
<mujoco><option timestep="0.002" gravity="0 0 0"/>
  <worldbody><site name="origin" pos="1.2 0 1.25"/>
    <body name="finger" pos="1 0 1.25"><joint name="hinge" axis="0 1 0"/>
      <geom type="capsule" size=".01" fromto="0 0 0 0 0 .3"/>
      <site name="knuckle" pos="0 0 .1"/><site name="middle" pos=".02 0 .2"/>
      <site name="tip" pos=".02 0 .3"/></body></worldbody>
  <tendon><spatial name="split"><site site="origin"/><site site="knuckle"/>
    <pulley divisor="2"/><site site="knuckle"/><site site="middle"/>
    <pulley divisor="2"/><site site="knuckle"/><site site="tip"/></spatial></tendon>
  <actuator><muscle name="extensor" tendon="split" lengthrange=".3 .4"/></actuator>
</mujoco>"""


def test_pulley_branches_drop_markers_and_add_up_to_the_tendon_length() -> None:
    """Branches hold no ``(0, 0, 0)`` pulley marker; L0 + sum(Li) / 2 is ten_length.

    The finger extensor (two pulleys of divisor 2) used to run through the world
    origin, 8.5 times its length. Its wrapped arcs are chords here, hence ``rel``.
    """
    from myosuite.envs.myo.assets._resolve import resolve_finger_xml

    finger = str(resolve_finger_xml("myofinger_v0.xml"))
    for model, tendon, rel in [
        (mujoco.MjModel.from_xml_string(_PULLEY_XML), "split", 1e-12),
        (mujoco.MjModel.from_xml_path(finger), "extn", 1e-3),
    ]:
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        t = model.tendon(tendon).id
        a, n = data.ten_wrapadr[t], data.ten_wrapnum[t]
        branches = muscle_tubes.split_branches(
            data.wrap_xpos.reshape(-1, 3)[a : a + n],
            data.wrap_obj.reshape(-1)[a : a + n],
        )
        assert len(branches) == 3
        # Both paths stay over 0.2 m from the origin, where the markers sit.
        assert np.linalg.norm(np.concatenate(branches), axis=1).min() > 0.2
        lengths = [muscle_tubes.resample_path(b)[1] for b in branches]
        assert lengths[0] + sum(lengths[1:]) / 2 == pytest.approx(
            data.ten_length[t], rel=rel
        )
    path = np.arange(12.0).reshape(4, 3)
    (branch,) = muscle_tubes.split_branches(path, np.full(4, -1))
    np.testing.assert_array_equal(branch, path)


def test_pulley_muscle_exports_one_tube_mesh_along_its_branches(
    tmp_path: Path,
) -> None:
    """The branch tubes form one mesh of fixed topology that never visits the origin.

    The first branch takes the belly, shaped by its own length; the others are
    tendon, as thick as the belly's ends in every frame.
    """
    pytest.importorskip("pxr")
    from dataclasses import replace

    from pxr import Usd, UsdGeom

    env = _Env()
    env.model = mujoco.MjModel.from_xml_string(_PULLEY_XML)
    env.data = mujoco.MjData(env.model)
    clip = tmp_path / "motion.npz"
    np.savez(clip, qpos=[[0.0], [0.6]], frequency=25.0)  # the first branch shortens
    meta = blender_render.export_rollout(
        replace(_config(tmp_path / "out"), motion=clip), env=env
    )
    assert meta["muscle_objects"] == ["Muscle_extensor"]
    stage = Usd.Stage.Open(meta["usd"])
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Muscles/Muscle_extensor"))
    n, k = muscle_tubes.PATH_POINTS, muscle_tubes.RING_POINTS
    indices = np.array(mesh.GetFaceVertexIndicesAttr().Get())
    assert indices.max() == 3 * (n * k + 2) - 1
    assert sum(mesh.GetFaceVertexCountsAttr().Get()) == len(indices)
    peak, fraction = muscle_tubes.muscle_shape(
        env.model, np.array([np.hypot(0.2, 0.1)])
    )
    ends = []
    for frame in range(2):
        tubes = np.array(mesh.GetPointsAttr().Get(frame)).reshape(3, n * k + 2, 3)
        assert np.linalg.norm(tubes, axis=-1).min() > 1
        # Ring radii about each straight branch, from its two end caps.
        start, end = tubes[:, -2:-1], tubes[:, -1:]
        axis = (end - start) / np.linalg.norm(end - start, axis=-1, keepdims=True)
        radius = np.linalg.norm(np.cross(tubes[:, :-2] - start, axis), axis=-1)
        rings = radius.reshape(3, n, k).mean(-1)
        np.testing.assert_allclose(rings[1:], rings[0, 0], atol=1e-6)
        ends.append(rings[0, 0])
        if frame == 0:
            belly = peak * muscle_tubes.radius_profile(fraction)
            np.testing.assert_allclose(rings[0], belly[0], atol=1e-6)
    assert ends[1] > 1.1 * ends[0]  # a shortening belly thickens its tendons too


def test_checkpoint_symlink_keeps_format_and_rejects_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HF-style blob symlinks retain .zip dispatch and never become random rollouts."""
    pytest.importorskip("pxr")
    import myosuite
    from myosuite.utils import checkpoint_utils

    blob = tmp_path / "blob_without_extension"
    blob.write_bytes(b"fixture")
    checkpoint = tmp_path / "policy.zip"
    try:
        checkpoint.symlink_to(blob)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Creating symlinks on Windows requires elevated privileges")
        raise
    env = _Env()
    monkeypatch.setattr(myosuite, "make_env", lambda _id: env)
    model = SimpleNamespace(
        observation_space=SimpleNamespace(shape=(2,)), action_space=env.action_space
    )
    monkeypatch.setattr(checkpoint_utils, "load_sb3_model", lambda path: model)
    with pytest.raises(ValueError, match="observation/action shapes"):
        blender_render.export_rollout(_config(tmp_path / "output", checkpoint))
    assert env.closed
    assert not (tmp_path / "output" / "render.json").exists()


def test_checkpoint_is_loaded_before_the_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reset can change the model that load_policy compares with the recorded one."""
    pytest.importorskip("pxr")
    from myosuite.utils import checkpoint_utils

    env, calls = _Env(), []
    reset = env.reset
    monkeypatch.setattr(
        env, "reset", lambda **kwargs: calls.append("reset") or reset(**kwargs)
    )
    monkeypatch.setattr(
        checkpoint_utils,
        "load_policy",
        lambda *args, **kwargs: calls.append("load") or (lambda obs: np.zeros(1)),
    )
    blender_render.export_rollout(_config(tmp_path, tmp_path / "model_1.pt"), env=env)
    assert calls == ["load", "reset"]


def test_muscle_mesh_option_checks_env_and_downloads_on_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Atlas meshes come from the Hugging Face dataset; any env may ask for them."""
    import huggingface_hub

    from myosuite.core.hf_io import HF_REVISIONS

    RenderConfig(env="myoArmReachRandom-v0", output=tmp_path, muscle_mesh="atlas")
    with pytest.raises(ValueError, match="not found"):
        RenderConfig(env="test", output=tmp_path, muscle_mesh=str(tmp_path / "x.glb"))
    RenderConfig(env="myoMimicFullbody-v0", output=tmp_path, muscle_mesh="atlas-hd")
    calls = []

    def download(**kwargs: str) -> str:
        calls.append(kwargs)
        return str(tmp_path / "cached.glb")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    assert blender_render._resolve_muscle_mesh("atlas-hd") == tmp_path / "cached.glb"
    assert calls == [
        {
            "repo_id": "myohub/myosuite-assets",
            "filename": "muscles/fullbody_atlas.glb",
            "repo_type": "dataset",
            "revision": HF_REVISIONS["myohub/myosuite-assets"],
        }
    ]
    assert blender_render._resolve_muscle_mesh("own.glb") == Path("own.glb")

    def offline(**kwargs: str) -> str:
        raise OSError("offline")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", offline)
    with pytest.raises(RuntimeError, match="myohub/myosuite-assets"):
        blender_render._resolve_muscle_mesh("atlas")


def test_export_records_bone_rest_poses_for_a_muscle_mesh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Muscle meshes bind at qpos0, whatever pose the episode starts in."""
    pytest.importorskip("pxr")
    import myosuite

    env = _Env()
    monkeypatch.setattr(myosuite, "make_env", lambda _id: env)
    glb = tmp_path / "muscles.glb"
    glb.write_bytes(b"glTF")
    config = RenderConfig(
        **{**vars(_config(tmp_path / "out")), "muscle_mesh": str(glb)}
    )
    meta = blender_render.export_rollout(config)
    assert (tmp_path / "out" / meta["muscle_mesh"]).read_bytes() == b"glTF"
    data = mujoco.MjData(env.model)
    mujoco.mj_forward(env.model, data)
    bone = env.model.geom("bone").id
    (rig,) = meta["muscle_rigs"]
    rest = np.asarray(rig[f"bone_id{bone}_geom"]).reshape(4, 4)
    np.testing.assert_allclose(rest[:3, 3], data.geom_xpos[bone])
    np.testing.assert_allclose(rest[:3, :3], data.geom_xmat[bone].reshape(3, 3))


@pytest.mark.parametrize("seconds", ["0", "-1", "nan", "inf"])
def test_invalid_duration_rejected_before_export(seconds: str, tmp_path: Path) -> None:
    """Non-finite durations must not start an unbounded recording."""
    argv = [
        "--env",
        "test",
        "--random",
        "--seconds",
        seconds,
        "--output",
        str(tmp_path),
    ]
    with pytest.raises(SystemExit) as exc:
        blender_render.main(argv)
    assert exc.value.code == 2


def test_skin_bones_bind_under_either_phalanx_naming() -> None:
    """``midph2_r`` (bundled skin) binds to ``2midph_r`` (musclemimic_models) and back; unknown bones raise."""
    from myosuite.viz.skin import Skin, SkinPose

    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody>"
        '<body name="pelvis"><geom size="0.1"/>'
        '<body name="2midph_r"><geom size="0.01"/></body>'
        '<body name="distph3_l"><geom size="0.01"/></body>'
        "</body></worldbody></mujoco>"
    )

    def skin(bones: list[str]) -> Skin:
        n = len(bones)
        return Skin(
            vert=np.zeros((1, 3), np.float32),
            texcoord=np.zeros((0, 2), np.float32),
            face=np.zeros((0, 3), np.int32),
            bone_names=bones,
            bindpos=np.zeros((n, 3), np.float32),
            bindquat=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
            vertid=[np.zeros(1, np.int32)] * n,
            vertweight=[np.ones(1, np.float32)] * n,
        )

    pose = SkinPose.bind(skin(["pelvis", "midph2_r", "3distph_l"]), model)
    body = lambda name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)  # noqa: E731
    assert list(pose.body_ids) == [body("pelvis"), body("2midph_r"), body("distph3_l")]
    with pytest.raises(ValueError, match="midph9_r"):
        SkinPose.bind(skin(["pelvis", "midph9_r"]), model)


def test_cli_defaults_to_the_newest_checkpoint_and_never_to_random(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without --checkpoint the CLI renders find_checkpoint's policy; with none found it stops (no random fallback)."""
    import myosuite.utils.checkpoint_utils as checkpoint_utils

    rendered: list[RenderConfig] = []
    monkeypatch.setattr(
        blender_render, "render_rollout", lambda config, **kw: rendered.append(config)
    )
    found = tmp_path / "logs" / "model_3000.pt"
    monkeypatch.setattr(checkpoint_utils, "find_checkpoint", lambda env_id: found)
    blender_render.main(
        ["--env", "myoLegWalk-v0", "--output", str(tmp_path / "a"), "--export-only"]
    )
    assert rendered[-1].checkpoint == found

    blender_render.main(
        ["--env", "myoLegWalk-v0", "--output", str(tmp_path / "b"), "--random"]
    )
    assert rendered[-1].checkpoint is None

    monkeypatch.setattr(checkpoint_utils, "find_checkpoint", lambda env_id: None)
    with pytest.raises(SystemExit):
        blender_render.main(["--env", "myoLegWalk-v0", "--output", str(tmp_path / "c")])
    assert len(rendered) == 2


@pytest.mark.parametrize("preview", [False, True])
def test_render_rollout_ends_with_the_result_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    preview: bool,
) -> None:
    """The last line printed is the absolute path of the video (or of the preview image)."""
    import myosuite.utils.video_io as video_io

    meta = {"samples": 3, "duration": 0.1, "usd": "x.usdc"}
    monkeypatch.setattr(blender_render, "export_rollout", lambda config, **kwargs: meta)
    monkeypatch.setattr(blender_render.subprocess, "run", lambda *a, **kw: None)
    monkeypatch.setattr(video_io, "write_video", lambda *a, **kw: None)
    out = tmp_path / "render"
    blender_render.render_rollout(
        RenderConfig(env="myoLegWalk-v0", output=out, preview=preview)
    )
    last = capsys.readouterr().out.strip().splitlines()[-1]
    expected = out.resolve() / ("preview.png" if preview else "video.mp4")
    assert last == f"{'Preview' if preview else 'Video'}: {expected}"


def test_authored_binding_matches_bones_by_rest_position() -> None:
    # Another model build: other side naming and swapped phalanx IDs.
    joints = {
        "l_femur_id5_geom": [0.1, 0.0, 0.8],
        "_distph_r_id9_geom": [0.3, 0.0, 0.9],
        "_distph_r_id8_geom": [0.3, 0.02, 0.9],
    }
    bones = {
        "femur_l_id7_geom": [0.1, 0.001, 0.8],
        "_distph_r_id8_geom": [0.3, 0.0, 0.9],
        "_distph_r_id9_geom": [0.3, 0.02, 0.9],
    }
    assert blender_render._binding_targets(joints, bones) == {
        "l_femur_id5_geom": "femur_l_id7_geom",
        "_distph_r_id9_geom": "_distph_r_id8_geom",
        "_distph_r_id8_geom": "_distph_r_id9_geom",
    }


@pytest.mark.parametrize(
    "joints",
    [{"a": [0.0, 0.0, 0.1]}, {"a": [0.0, 0.0, 0.0], "b": [0.001, 0.0, 0.0]}],
)
def test_authored_binding_rejects_no_match_or_shared_bones(
    joints: dict[str, list[float]],
) -> None:
    with pytest.raises(ValueError, match="scene bone"):
        blender_render._binding_targets(joints, {"femur_r_id1_geom": [0.0, 0.0, 0.0]})


def test_authored_binding_leaves_out_joints_of_missing_bones() -> None:
    """An arm has no femur: its joint is left out, the others bind."""
    joints = {"humerus": [0.0, 0.0, 1.4], "femur": [0.0, 0.0, 0.8]}
    bones = {"humerus_id3_geom": [0.0, 0.0, 1.4]}
    assert blender_render._binding_targets(joints, bones) == {
        "humerus": "humerus_id3_geom"
    }


_BODY = """
<mujoco><asset><mesh name="{p}femur" vertex="0 0 0 .1 0 0 0 .1 0 0 0 .1"/>
  <mesh name="{p}tibia" vertex="0 0 0 .2 0 0 0 .1 0 0 0 .1"/></asset>
  <worldbody><body name="{p}thigh" pos="{x} 0 1">
    <joint name="{p}hip" type="hinge" axis="0 1 0" ref="{ref}"/>
    <geom name="{p}femur" type="mesh" mesh="{p}femur"/>{shank}
  </body></worldbody></mujoco>"""
_SHANK = """<body name="{p}shank" pos="0 0 -.4">
      <geom name="{p}tibia" type="mesh" mesh="{p}tibia"/></body>"""


def _bones(model: mujoco.MjModel) -> dict[str, int]:
    return {
        model.geom(g).name: g for g in range(model.ngeom) if model.geom_dataid[g] >= 0
    }


def test_muscle_rigs_follow_the_reference_body_by_bone_mesh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Copies and partial bodies bind in the reference's rest pose, not their own."""
    body = lambda p, x, ref, shank=True: mujoco.MjModel.from_xml_string(  # noqa: E731
        _BODY.format(p=p, x=x, ref=ref, shank=_SHANK.format(p=p) if shank else "")
    )
    reference = body("", 0, 0)
    monkeypatch.setattr(blender_render, "_muscle_mesh_reference", lambda _: reference)
    expected = blender_render._rest_poses(reference, _bones(reference))
    config = RenderConfig(env="other", output=tmp_path, muscle_mesh="atlas")

    partial = body("", 3, 0.5, shank=False)  # elsewhere, another rest angle, no shank
    assert blender_render._muscle_rigs(config, partial, _bones(partial)) == [
        {"femur": expected["femur"]}
    ]

    spec = mujoco.MjSpec()
    for i in range(2):
        copy = mujoco.MjSpec.from_string(
            _BODY.format(p="", x=i, ref=0, shank=_SHANK.format(p=""))
        )
        spec.attach(copy, frame=spec.worldbody.add_frame(), prefix=f"w{i}_")
    two = spec.compile()
    assert blender_render._muscle_rigs(config, two, _bones(two)) == [
        {f"w{i}_femur": expected["femur"], f"w{i}_tibia": expected["tibia"]}
        for i in range(2)
    ]

    with pytest.raises(ValueError, match="No bone"):
        blender_render._muscle_rigs(config, _Env().model, {"bone": 4})


def test_muscle_rigs_of_a_file_are_the_rendered_models_own_rest_pose(
    tmp_path: Path,
) -> None:
    glb = tmp_path / "own.glb"
    glb.write_bytes(b"glTF")
    model = _Env().model
    bones = {"bone": model.geom("bone").id}
    config = RenderConfig(env="test", output=tmp_path, muscle_mesh=str(glb))
    assert blender_render._muscle_rigs(config, model, bones) == [
        blender_render._rest_poses(model, bones)
    ]
    assert blender_render._muscle_rigs(_config(tmp_path), model, bones) == []


def test_motion_clip_is_replayed_frame_by_frame_at_its_own_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A named qpos clip drives the export instead of a policy, at the clip's rate."""
    pytest.importorskip("pxr")
    import myosuite

    clip = tmp_path / "clip.npz"
    np.savez(
        clip,
        qpos=np.linspace(0, 0.3, 6)[:, None],
        joint_names=np.array(["slide"]),
        frequency=50.0,
    )
    monkeypatch.setattr(myosuite, "make_env", lambda _id: _Env())
    config = RenderConfig(
        env="test",
        output=tmp_path / "out",
        motion=clip,
        seconds=1,
        fps=50,
        preview=True,
    )
    meta = blender_render.export_rollout(config)
    reference = np.load(tmp_path / "out" / "reference.npz")
    assert meta["motion_source"] == "motion"
    assert not np.load(tmp_path / "out" / "muscles.npz")["activation"].any()
    assert meta["dt"] == pytest.approx(0.02)
    np.testing.assert_allclose(reference["qpos"][:, 0], np.linspace(0, 0.3, 6))
    back = tmp_path / "back.npz"  # sliding back to 0 shortens the muscle path
    np.savez(
        back,
        qpos=np.linspace(0.3, 0, 6)[:, None],
        joint_names=np.array(["slide"]),
        frequency=50.0,
    )
    blender_render.export_rollout(
        RenderConfig(
            env="test",
            output=tmp_path / "proxy",
            motion=back,
            motion_activation=True,
            seconds=1,
            fps=50,
            preview=True,
        )
    )
    proxy = np.load(tmp_path / "proxy" / "muscles.npz")["activation"][:, 0]
    assert proxy[0] == 0 and proxy[1:].min() > 0
    with pytest.raises(ValueError, match="not both"):
        RenderConfig(env="test", output=tmp_path, motion=clip, checkpoint=clip)


def test_reference_overlay_exports_separately_without_changing_physics(
    tmp_path: Path,
) -> None:
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    from myosuite.core.trajectory_io import MotionClip
    from myosuite.viz.ghost_body_viz import CombinedViz, GhostBodyViz

    env = _Env()
    poses = np.arange(5, dtype=float).reshape(-1, 1) * 0.1 + 1
    ghost = GhostBodyViz.from_motion_clip(
        MotionClip(qvel=None, site_xpos=None, site_names=None, qpos=poses),
        env.model,
        joint_rgba=(0.1, 0.5, 1, 0.8),
    )

    shifted = GhostBodyViz.from_motion_clip(
        MotionClip(qpos=poses, qvel=None, site_xpos=None, site_names=None),
        env.model,
        position_offset=np.array([0, 1, 0]),
    )

    def action(observation: np.ndarray) -> np.ndarray:
        return np.zeros(2)

    meta = blender_render.export_rollout(
        _config(tmp_path / "ghost"),
        env=env,
        policy=action,
        viz_fn=CombinedViz([ghost.as_viz_fn(), shifted.as_viz_fn()]),
    )
    assert not env.closed
    assert meta["motion_source"] == "callable"
    stage = Usd.Stage.Open(meta["usd"])
    prim = stage.GetPrimAtPath("/World/Mesh_Xform_Overlay_0")
    assert prim.IsValid()
    for index in [0, 2, 4]:
        transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(index)
        np.testing.assert_allclose(transform.ExtractTranslation(), ghost.xpos[index, 1])
    second = stage.GetPrimAtPath("/World/Mesh_Xform_Overlay_1")
    assert second.IsValid()
    np.testing.assert_allclose(
        UsdGeom.Xformable(second).ComputeLocalToWorldTransform(4).ExtractTranslation(),
        ghost.xpos[4, 1] + [0, 1, 0],
    )
    shader = stage.GetPrimAtPath("/World/_materials/Material_Overlay_0/Principled_BSDF")
    np.testing.assert_allclose(
        shader.GetAttribute("inputs:diffuseColor").Get(), [0.1, 0.5, 1], atol=5e-4
    )
    assert shader.GetAttribute("inputs:opacity").Get() == pytest.approx(0.8, abs=5e-4)
    blender_render.export_rollout(_config(tmp_path / "plain"), env=env, policy=action)
    with (
        np.load(tmp_path / "ghost/reference.npz") as overlay,
        np.load(tmp_path / "plain/reference.npz") as plain,
    ):
        np.testing.assert_array_equal(overlay["qpos"], plain["qpos"])


def test_bone_overlay_exports_original_mesh_not_another_geometry(
    tmp_path: Path,
) -> None:
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom
    from myosuite.core.trajectory_io import MotionClip
    from myosuite.viz.ghost_body_viz import GhostBodyViz

    env = _Env()
    env.model = mujoco.MjModel.from_xml_string("""
        <mujoco><option timestep=".002" gravity="0 0 0"/>
          <asset>
            <mesh name="decoy" vertex="0 0 0 .1 0 0 0 .1 0 0 0 .1"/>
            <mesh name="anatomy" vertex="0 0 0 .2 0 0 0 .3 0 0 0 .4"/>
          </asset>
          <worldbody><geom type="mesh" mesh="decoy" pos="0 2 0"/>
            <body><joint name="slide" type="slide" axis="1 0 0"/>
              <geom name="bone" type="mesh" mesh="anatomy"/>
            </body>
          </worldbody>
          <actuator><motor joint="slide"/><motor joint="slide"/></actuator>
        </mujoco>
    """)
    env.data = mujoco.MjData(env.model)
    ghost = GhostBodyViz.from_motion_clip(
        MotionClip(qpos=np.ones((5, 1)), qvel=None, site_xpos=None, site_names=None),
        env.model,
        bone_meshes=True,
    )
    meta = blender_render.export_rollout(
        _config(tmp_path),
        env=env,
        policy=lambda obs: np.zeros(2),
        viz_fn=ghost.as_viz_fn(),
    )
    stage = Usd.Stage.Open(meta["usd"])
    original = next(
        p
        for p in stage.Traverse()
        if p.GetTypeName() == "Mesh" and p.GetName().startswith("Mesh_bone_id")
    )
    overlay = stage.GetPrimAtPath("/World/Mesh_Xform_Overlay_0/Mesh_Overlay_0")
    assert overlay.IsValid()
    np.testing.assert_array_equal(
        UsdGeom.Mesh(original).GetPointsAttr().Get(),
        UsdGeom.Mesh(overlay).GetPointsAttr().Get(),
    )
    pose = UsdGeom.Xformable(overlay).ComputeLocalToWorldTransform(0)
    expected = mujoco.MjData(env.model)
    expected.qpos[:] = 1
    mujoco.mj_forward(env.model, expected)
    np.testing.assert_allclose(
        pose.ExtractTranslation(), expected.geom_xpos[env.model.geom("bone").id]
    )


def test_circle_centre_finds_an_arcs_agent_position() -> None:
    """The team glow is centred on the identity arc, which spans under a full turn."""
    angles = np.linspace(0.08, 0.85, 20) * 2 * np.pi
    points = np.column_stack(
        (1.2 + 0.46 * np.cos(angles), -0.3 + 0.46 * np.sin(angles), np.zeros(20))
    )
    np.testing.assert_allclose(blender_render._circle_centre(points), (1.2, -0.3))
