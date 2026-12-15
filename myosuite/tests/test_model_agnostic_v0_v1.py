# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Verify model-agnostic task envs across myo_sim v0 (0.2.5) and v1 (>=0.3.0)."""

from __future__ import annotations

import copy
from pathlib import Path
import sys
import tempfile

import gymnasium as gym
import mujoco
import numpy as np
import pytest

from myosuite import make_env
from myosuite.biomechanics.static_optimization import StaticOptimizer
from myosuite.core import registry
from myosuite.core.body_scaling import _model_digest, apply_subject_profile_to_spec
from myosuite.core.model_builder import ModelBuilder, build_from_recipe
from myosuite.core.muscle_groups import build_anatomical_synergy_map
from myosuite.envs.tasks.fullbody.waypoint.env import WaypointEnv, WaypointTaskCfg
from myosuite.envs.tasks.games.chasetag.chase_tag_vs.chase_tag_vs_task_config import (
    ChaseTagVsFullbodySteeredTaskConfig,
)
from myosuite.envs.tasks.leg.walk.env import LegWalkEnvV0
from myosuite.envs.tasks.mimic.tracking.env import MimicEnv
from myosuite.envs.tasks.mimic.tracking.models import (
    MODELS,
    ModelInfo,
    compiled_scene,
)
from myosuite.envs.tasks.mimic.tracking.motion import write_synthetic_clip
from myosuite.envs.wrappers import (
    SarcopeniaWrapper,
    SynergyResidualActionWrapper,
    TaskOnlyRewardWrapper,
)
from myosuite.physics.compliant_plant import (
    CpuPhysics,
    detect_model_generation,
    has_compliant_tendons,
    has_dgf_actuators,
)
from myosuite.policies.action_map import (
    ActionMap,
    SynergyResidual,
    action_map_from_manifest,
)

pytestmark = pytest.mark.tier2


def _has_v1_myo_sim() -> bool:
    try:
        from myo_sim import compliant as _compliant  # noqa: F401
    except ImportError:
        return False
    return True


def _has_mjlab() -> bool:
    try:
        import mjlab  # noqa: F401
    except ImportError:
        return False
    return True


def build_native_muscles(model: mujoco.MjModel) -> mujoco.MjModel:
    """A copy of *model* whose muscles MuJoCo computes itself."""
    native = copy.copy(model)
    muscles = model.actuator_dyntype == mujoco.mjtDyn.mjDYN_MUSCLE
    native.actuator_gaintype[muscles] = mujoco.mjtGain.mjGAIN_MUSCLE
    native.actuator_biastype[muscles] = mujoco.mjtBias.mjBIAS_MUSCLE
    return native


def _subject_mass(model: mujoco.MjModel) -> float:
    scenery = {"terrain", "ground", "floor"}
    ids = [b for b in range(1, model.nbody) if model.body(b).name not in scenery]
    return float(model.body_mass[ids].sum())


@pytest.mark.skipif(not _has_v1_myo_sim(), reason="Requires myo_sim >= 0.3.0")
@pytest.mark.parametrize(
    "env_id",
    [
        "myoChallengeBaodingP1-v1",
        "myoChallengeBimanual-v0",
        "myoChallengeDieReorientP1-v0",
        "myoHandKeyTurnFixed-v0",
        "myoHandObjHoldFixed-v0",
        "myoHandPenTwirlFixed-v0",
    ],
)
def test_tasks_on_the_old_hand_raise(env_id: str) -> None:
    """They would run, and old policies would load, on a hand without its muscles."""
    with pytest.raises(ValueError, match="hand of myo_sim 0.2"):
        make_env(env_id)


@pytest.mark.skipif(not _has_v1_myo_sim(), reason="Requires myo_sim >= 0.3.0")
@pytest.mark.parametrize(
    "env_id",
    [
        "myoArmReachFixed-v0",
        "myoChallengeChaseTagFBP2-v0",
        "myoChallengeChaseTagFBVs-v0",
        "myoChallengeTableTennisP0-v0",
        "myoMimicBimanual-v0",
    ],
)
def test_envs_step_the_muscles_of_their_body(
    env_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Plain ``mj_step`` would run the new bodies on MuJoCo's muscles."""
    # Without its package, the MuscleMimic task takes a body of myo_sim.
    monkeypatch.setitem(sys.modules, "musclemimic_models", None)
    kwargs = {}
    if env_id == "myoChallengeChaseTagFBVs-v0":  # without the gated gait clip
        kwargs["task_config"] = ChaseTagVsFullbodySteeredTaskConfig(
            w_gait_jpos=0.0, w_gait_jvel=0.0, w_steering=0.0
        )
    env = make_env(env_id, **kwargs)
    try:
        model, data = env.unwrapped.model, env.unwrapped.data
        assert has_compliant_tendons(model)
        env.reset(seed=0)
        n_elastic = int((model.actuator_user[:, 0] == 1.0).sum())
        assert (data.userdata[:n_elastic] > 0.0).all()
        fibres = data.userdata[:n_elastic].copy()
        # A relaxed muscle pulls with more than its maximum only in an impossible pose.
        own = model.actuator_user[:, 0] > 0.0
        assert (np.abs(data.actuator_force) < model.actuator_user[:, 1])[own].all()
        env.step(env.action_space.sample())
        assert np.isfinite(data.qpos).all()
        assert (data.userdata[:n_elastic] != fibres).any()
        # MuJoCo's own forces, which an env without the plant would apply
        forces = data.actuator_force.copy()
        native = build_native_muscles(model)
        other = mujoco.MjData(native)
        other.qpos[:], other.qvel[:], other.act[:] = data.qpos, data.qvel, data.act
        mujoco.mj_forward(native, other)
        assert np.abs(forces - other.actuator_force).max() > 1.0
    finally:
        env.close()


def test_gait_clip_is_matched_by_joint_name() -> None:
    """The gait reward compares the joints that the clip and the body share."""
    cfg = ChaseTagVsFullbodySteeredTaskConfig()
    env = make_env("myoChallengeChaseTagFBVs-v0", task_config=cfg).unwrapped
    joints = env._meta.jnt_ids["agent_0"][1:]
    names = [env.model.joint(j).name.removeprefix("a0_") for j in joints]
    knee, hip = names.index("knee_angle_r"), names.index("hip_flexion_r")
    cfg._model_cache = env.model
    cfg._gait_joint_names = ["hip_flexion_r", "no_such_joint", "knee_angle_r"]
    cfg._gait_qpos_local = cfg._gait_qvel_local = np.arange(6.0).reshape(2, 3)
    cfg._match_gait_joints(env._meta)
    assert cfg._gait_joints == [hip, knee]
    np.testing.assert_array_equal(cfg._gait_qpos_local, [[0.0, 2.0], [3.0, 5.0]])


@pytest.mark.skipif(not _has_v1_myo_sim(), reason="Requires myo_sim >= 0.3.0")
def test_static_optimization_refuses_the_new_muscles() -> None:
    with pytest.raises(NotImplementedError, match="muscle model of myo_sim 0.3"):
        StaticOptimizer(build_from_recipe("myolegs_v1")[0])


def test_leg_walk_default_and_task_only_modes() -> None:
    """LegWalkEnvV0 runs cleanly in default/task_only modes and preserves u0 tonus under SynergyResidual."""
    arm_env = make_env("myoArmReachRandom-v0")
    arm_env.close()

    env = LegWalkEnvV0(reward_mode="default", seed=0)
    try:
        obs, _ = env.reset(seed=7)
        assert obs.dtype == np.float32
        assert np.isfinite(obs).all()
        assert env.rwd_keys_wt == LegWalkEnvV0.DEFAULT_RWD_KEYS_AND_WEIGHTS

        syn_env = SynergyResidualActionWrapper(env)
        wrapped = TaskOnlyRewardWrapper(syn_env)
        act = np.zeros(wrapped.action_space.shape, dtype=np.float32)
        obs2, rwd, term, trunc, info = wrapped.step(act)
        np.testing.assert_allclose(
            env.data.ctrl, syn_env.action_map.tonic_excitation, atol=1e-5
        )
        assert obs2.dtype == np.float32
        assert np.isfinite(obs2).all()
        assert "shaped_reward" in info
        assert rwd in (-1.0, 0.0, 1.0)
        assert isinstance(term, bool) and isinstance(trunc, bool)
    finally:
        env.close()


@pytest.mark.skipif(not _has_v1_myo_sim(), reason="Requires myo_sim >= 0.3.0")
def test_v1_recipe_parity_with_myo_sim_compositions() -> None:
    """Recipe-built v1 models preserve myo_sim actuator counts, joint ranges, springs, and equalities."""
    import myo_sim

    for recipe_name, sim_name in (
        ("myolegs_v1", "myolegs"),
        ("myofullbody_simple", "myofullbody_simple"),
        ("myofullbody_v1", "myofullbody"),
    ):
        raw = myo_sim.load_spec(sim_name).compile()
        built, _ = build_from_recipe(recipe_name)
        assert built.nu == raw.nu
        assert built.njnt == raw.njnt
        assert built.nuser_actuator == raw.nuser_actuator
        np.testing.assert_allclose(built.jnt_range, raw.jnt_range, atol=1e-6)
        np.testing.assert_allclose(
            built.qpos_spring[7:], raw.qpos_spring[7:], atol=1e-6
        )
        np.testing.assert_allclose(built.eq_solref, raw.eq_solref, atol=1e-6)


def test_synergy_map_and_action_map_roundtrip_all_models() -> None:
    """Synergy map and SynergyResidual ActionMap cover all actuators and preserve wrist muscles."""
    m_mimic = compiled_scene("myofullbody", self_collisions=False)
    act_names = {m_mimic.actuator(i).name for i in range(m_mimic.nu)}
    for wrist_act in ("ECRB_r", "ECRL_r", "ECU_r", "FCR_r", "FCU_r", "PL_r"):
        assert wrist_act in act_names or wrist_act[:-2] in act_names

    info_mimic = ModelInfo(m_mimic)
    scalar_indep_qadr = [
        int(m_mimic.jnt_qposadr[j])
        for j in info_mimic.indep_ids
        if m_mimic.jnt_type[j] != mujoco.mjtJoint.mjJNT_BALL
    ]
    np.testing.assert_array_equal(
        info_mimic.joint_qadr[info_mimic.indep_cols], scalar_indep_qadr
    )

    smap_mimic = build_anatomical_synergy_map(m_mimic)
    assert smap_mimic.expand_matrix.shape == (len(smap_mimic.group_names), m_mimic.nu)
    assert len(smap_mimic.group_names) < m_mimic.nu
    np.testing.assert_allclose(
        smap_mimic.expand_matrix.sum(axis=0), np.ones(m_mimic.nu)
    )

    if not _has_v1_myo_sim():
        return

    import myo_sim

    for sim_name in myo_sim._COMPOSED_MODELS:
        model = myo_sim.load_spec(sim_name).compile()
        if model.nu == 0:
            continue
        smap = build_anatomical_synergy_map(model)
        assert not [g for g in smap.group_names if g.startswith("act_")], sim_name
        np.testing.assert_allclose(smap.expand_matrix.sum(axis=0), np.ones(model.nu))
        if sim_name in ("myofullbody_simple", "myofullbody"):
            assert "Trunk-Extensor_r" in smap.group_names
            assert "Trunk-Flexor_r" in smap.group_names

    for bimanual_recipe in ("musclemimic_bimanual", "musclemimic_myotorso_bimanual"):
        m_bi, _ = build_from_recipe(bimanual_recipe)
        assert m_bi.nu > 0
        bi_acts = {m_bi.actuator(i).name for i in range(m_bi.nu)}
        for wrist_act in ("ECRB_r", "ECRL_r", "ECU_r", "FCR_r", "FCU_r", "PL_r"):
            assert wrist_act in bi_acts or wrist_act[:-2] in bi_acts

    for recipe_name in ("myofullbody_simple", "myofullbody_v1"):
        base_env = WaypointEnv(
            model_recipe=recipe_name,
            task=WaypointTaskCfg(waypoints=((0.0, -1.5),)),
            seed=42,
        )
        env = SynergyResidualActionWrapper(base_env)
        try:
            assert isinstance(env.action_map, ActionMap)
            assert env.action_map.n_muscles == base_env.model.nu
            manifest = env.action_map.to_manifest()
            rebuilt = action_map_from_manifest(manifest)
            assert isinstance(rebuilt, SynergyResidual)
            assert isinstance(rebuilt, ActionMap)
            assert rebuilt.n_muscles == base_env.model.nu
            obs0, _ = env.reset(seed=42)
            assert obs0.dtype == np.float32
            rng = np.random.default_rng(42)
            act = rng.uniform(-1.0, 1.0, size=env.action_space.shape).astype(np.float32)
            np.testing.assert_allclose(
                env.action_map.forward(act, {}),
                rebuilt.forward(act, {}),
                atol=1e-6,
            )
            obs1, rwd, term, trunc, _ = env.step(act)
            assert obs1.dtype == np.float32
            assert np.isfinite(obs1).all()
            assert np.isfinite(rwd)
            assert not term and not trunc
            assert np.all(base_env.data.ctrl >= base_env.action_space.low - 1e-6)
            assert np.all(base_env.data.ctrl <= base_env.action_space.high + 1e-6)
        finally:
            env.close()


@pytest.mark.skipif(not _has_v1_myo_sim(), reason="Requires myo_sim >= 0.3.0")
def test_reset_reproducibility_10step_rollout_and_tendon_nodes() -> None:
    """Verify seed=42 reset determinism, 10-step rollout, userdata evolution, and place_tendon_nodes."""
    from myo_sim import compliant

    for recipe_name in ("myofullbody_simple", "myofullbody_v1"):
        walk_env = LegWalkEnvV0(model_recipe=recipe_name, seed=42)
        try:
            assert np.all(np.isneginf(walk_env.observation_space.low))
            assert np.all(np.isposinf(walk_env.observation_space.high))

            obs_a, _ = walk_env.reset(seed=42)
            qpos_a = walk_env.data.qpos.copy()
            udata_a = walk_env.data.userdata.copy()

            m_ref, _ = build_from_recipe(recipe_name)
            d_ref = mujoco.MjData(m_ref)
            d_ref.qpos[:] = walk_env.data.qpos
            d_ref.qvel[:] = walk_env.data.qvel
            d_ref.act[:] = walk_env.data.act
            p_ref = compliant.CompliantTendons(m_ref, install=True)
            compliant.forward(m_ref, d_ref, p_ref)
            np.testing.assert_allclose(
                walk_env.data.actuator_force, d_ref.actuator_force, atol=1e-4
            )
            node_bodies = [
                b
                for b in range(walk_env.model.nbody)
                if walk_env.model.body(b).name.startswith("node_")
            ]
            if recipe_name == "myofullbody_v1":
                assert len(node_bodies) > 0
            if node_bodies:
                np.testing.assert_allclose(
                    walk_env.data.xpos[node_bodies],
                    d_ref.xpos[node_bodies],
                    atol=1e-6,
                )

            rng = np.random.default_rng(123)
            actions = [
                rng.uniform(-0.3, 0.3, size=walk_env.action_space.shape).astype(
                    np.float32
                )
                for _ in range(10)
            ]
            traj_a = []
            for act in actions:
                obs, rwd, term, trunc, _ = walk_env.step(act)
                assert obs.dtype == np.float32
                assert np.isfinite(obs).all()
                assert np.isfinite(rwd)
                assert not term and not trunc
                traj_a.append((obs.copy(), float(rwd)))

            n_comp = int((walk_env.model.actuator_user[:, 0] == 1.0).sum())
            assert n_comp > 0
            assert not np.allclose(walk_env.data.userdata[:n_comp], udata_a[:n_comp])

            obs_b, _ = walk_env.reset(seed=42)
            np.testing.assert_array_equal(obs_a, obs_b)
            np.testing.assert_array_equal(qpos_a, walk_env.data.qpos)
            np.testing.assert_array_equal(udata_a, walk_env.data.userdata)
            for idx, act in enumerate(actions):
                obs, rwd, _, _, _ = walk_env.step(act)
                np.testing.assert_array_equal(obs, traj_a[idx][0])
                assert float(rwd) == traj_a[idx][1]
        finally:
            walk_env.close()

        wp_env = WaypointEnv(
            model_recipe=recipe_name,
            task=WaypointTaskCfg(waypoints=((0.0, -1.5), (-1.0, -3.0))),
            seed=42,
        )
        try:
            obs_wp_a, _ = wp_env.reset(seed=42)
            rng_wp = np.random.default_rng(77)
            for _ in range(10):
                obs_wp, rwd_wp, term_wp, trunc_wp, info_wp = wp_env.step(
                    rng_wp.uniform(0.0, 0.2, size=wp_env.action_space.shape).astype(
                        np.float32
                    )
                )
                assert obs_wp.dtype == np.float32 and np.isfinite(obs_wp).all()
                assert np.isfinite(rwd_wp)
                assert not term_wp and not trunc_wp
                assert "distance" in info_wp
            obs_wp_b, _ = wp_env.reset(seed=42)
            np.testing.assert_array_equal(obs_wp_a, obs_wp_b)
        finally:
            wp_env.close()


@pytest.mark.skipif(not _has_v1_myo_sim(), reason="Requires myo_sim >= 0.3.0")
def test_subject_profiles_and_sarcopenia_end_to_end() -> None:
    """Verify subject_profile scales actor mass/vmax/strain without scaling props, plus DGF sarcopenia."""
    import myo_sim
    from myo_sim.physics.body_profiles import SUBJECT_PROFILES, build_subject_model

    assert "default" in SUBJECT_PROFILES
    for profile_name in SUBJECT_PROFILES:
        raw_spec = myo_sim.load_spec(
            "myofullbody_simple", build_kwargs={"postures": True}
        )
        via_spec = apply_subject_profile_to_spec(raw_spec, profile_name).compile()
        via_ref = build_subject_model("myofullbody_simple", profile_name)
        assert _model_digest(via_spec) == _model_digest(via_ref)

    default_prof = SUBJECT_PROFILES["default"]
    peak_prof = max(SUBJECT_PROFILES.values(), key=lambda p: (p.vmax_scale, p.mass_kg))
    assert peak_prof.name != "default"

    prop_spec = (
        ModelBuilder()
        .attach_spec(myo_sim.load_spec("myofullbody_simple"), name="actor")
        .add_free_body("test_prop", pos=[1.0, 0.0, 0.5], mass=2.5)
        .apply_subject_profile(peak_prof.name)
        .build_spec()
    )
    prop_model = prop_spec.compile()
    assert np.isclose(prop_model.body("test_prop").mass[0], 2.5, atol=1e-6)

    m_fb_def, _ = build_from_recipe("myofullbody_v1", subject_profile="default")
    m_fb_peak, _ = build_from_recipe("myofullbody_v1", subject_profile=peak_prof.name)
    m_fb_ref = build_subject_model("myofullbody", peak_prof.name)
    assert np.isclose(_subject_mass(m_fb_def), default_prof.mass_kg, rtol=2e-3)
    assert np.isclose(_subject_mass(m_fb_peak), peak_prof.mass_kg, rtol=2e-3)
    np.testing.assert_allclose(
        m_fb_peak.actuator_user, m_fb_ref.actuator_user, atol=1e-6
    )
    dgf_mask = np.isin(m_fb_def.actuator_user[:, 0], (1.0, 2.0))
    np.testing.assert_allclose(
        m_fb_peak.actuator_user[dgf_mask, 5],
        m_fb_def.actuator_user[dgf_mask, 5] * peak_prof.vmax_scale,
        rtol=1e-6,
    )

    walk_p = LegWalkEnvV0(
        model_recipe="myofullbody_simple",
        subject_profile=peak_prof.name,
        seed=42,
    )
    wp_p = WaypointEnv(
        model_recipe="myofullbody_simple",
        subject_profile=peak_prof.name,
        task=WaypointTaskCfg(waypoints=((0.0, -1.5),)),
        seed=42,
    )
    try:
        m_simple_ref = build_subject_model("myofullbody_simple", peak_prof.name)
        assert np.isclose(
            _subject_mass(walk_p.model), _subject_mass(m_simple_ref), atol=1e-4
        )
        np.testing.assert_allclose(
            walk_p.model.actuator_user[:, 5],
            m_simple_ref.actuator_user[:, 5],
            atol=1e-6,
        )
        orig_f0 = walk_p.model.actuator_user[:, 1].copy()
        sarc_env = SarcopeniaWrapper(walk_p, force_scale=0.5)
        np.testing.assert_allclose(
            sarc_env.unwrapped.model.actuator_user[:, 1], 0.5 * orig_f0, atol=1e-6
        )
        obs_w, _ = sarc_env.reset(seed=42)
        obs_p, _ = wp_p.reset(seed=42)
        assert np.isfinite(obs_w).all() and np.isfinite(obs_p).all()
        obs_w2, rwd_w, term_w, _, _ = sarc_env.step(
            np.zeros(sarc_env.action_space.shape, dtype=np.float32)
        )
        obs_p2, rwd_p, term_p, _, _ = wp_p.step(
            np.zeros(wp_p.action_space.shape, dtype=np.float32)
        )
        assert np.isfinite(obs_w2).all() and np.isfinite(rwd_w) and not term_w
        assert np.isfinite(obs_p2).all() and np.isfinite(rwd_p) and not term_p
    finally:
        walk_p.close()
        wp_p.close()

    with tempfile.TemporaryDirectory() as tmp:
        prof_clip = Path(tmp) / "profile_walk.npz"
        m_mimic_p = compiled_scene("myofullbody", False, subject_profile=peak_prof.name)
        assert np.isclose(_subject_mass(m_mimic_p), peak_prof.mass_kg, rtol=2e-3)
        write_synthetic_clip(
            prof_clip,
            m_mimic_p,
            seconds=0.5,
            speed=1.0,
            amp=0.05,
            seed=0,
            model_name="myofullbody",
            subject_profile=peak_prof.name,
        )
        mimic_p = MimicEnv(
            model="myofullbody",
            subject_profile=peak_prof.name,
            overrides={"motion.clips": str(prof_clip), "reset.mode": "start"},
            seed=42,
        )
        try:
            obs_m, _ = mimic_p.reset(seed=42)
            assert obs_m.dtype == np.float32 and np.isfinite(obs_m).all()
            obs_m2, rwd_m, _, _, _ = mimic_p.step(
                np.full(mimic_p.action_space.shape, 0.1, dtype=np.float32)
            )
            assert np.isfinite(obs_m2).all() and np.isfinite(rwd_m)
        finally:
            mimic_p.close()


@pytest.mark.skipif(not _has_v1_myo_sim(), reason="Requires the composed plant")
@pytest.mark.parametrize("alias", ["myofullbody_simple", "myofullbody_simple_rigid"])
def test_fullbody_canonical_name(alias: str, tmp_path: Path) -> None:
    """The model provider's canonical name must work wherever its alias works."""
    from myo_sim.build.compose import ALIASES

    from myosuite.biomechanics.retarget import check_refit_meta
    from myosuite.envs.tasks.mimic.tracking.models import (
        kinematic_fingerprint,
        model_version,
    )

    name = ALIASES.get(alias, alias)
    assert name in MODELS
    assert kinematic_fingerprint(name) == kinematic_fingerprint(alias)
    scene = compiled_scene(name)
    clip = tmp_path / "motion.npz"
    write_synthetic_clip(clip, scene, 0.5, 1.0, 0.1, 0, model_name=alias)
    check_refit_meta(clip, name, model_version(name), kinematic_fingerprint(name))
    if name != alias:
        with pytest.raises(ValueError, match="refitted on"):
            check_refit_meta(clip, name, model_version(name))
    with pytest.raises(ValueError, match="fingerprint"):
        check_refit_meta(clip, name, model_version(name), "different")
    with pytest.raises(ValueError, match="refitted on"):
        check_refit_meta(
            clip, "other", model_version(name), kinematic_fingerprint(name)
        )
    for recipe in (name, alias):
        model, _ = build_from_recipe(recipe)
        assert (model.nq, model.nv, model.nu) == (scene.nq, scene.nv, scene.nu)
        assert [model.actuator(i).name for i in range(model.nu)] == [
            scene.actuator(i).name for i in range(scene.nu)
        ]


def test_mimic_env_runs_with_synthetic_and_cross_model_clips() -> None:
    """MimicEnv compiles, resets, equilibrates plant, and steps on native and cross-model clips."""
    candidates = ["myofullbody"]
    if _has_v1_myo_sim():
        candidates.append("myofullbody_simple")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        subset_source = "myofullbody_simple" if _has_v1_myo_sim() else "myofullbody"
        m_subset = compiled_scene(subset_source, False)
        shared_clip = tmp_path / "shared_walk.npz"
        write_synthetic_clip(
            shared_clip,
            m_subset,
            seconds=0.5,
            speed=1.0,
            amp=0.1,
            seed=0,
            model_name=subset_source,
        )

        for model_name in candidates:
            assert model_name in MODELS
            native_clip = tmp_path / f"native_{model_name}.npz"
            write_synthetic_clip(
                native_clip,
                compiled_scene(model_name, False),
                seconds=0.5,
                speed=1.0,
                amp=0.1,
                seed=1,
                model_name=model_name,
            )

            for clip_path, strict_meta in (
                (native_clip, True),
                (shared_clip, False),
            ):
                env = MimicEnv(
                    model=model_name,
                    overrides={
                        "motion.clips": str(clip_path),
                        "motion.strict_refit_meta": strict_meta,
                        "reset.mode": "start",
                    },
                    seed=42,
                )
                try:
                    obs, _ = env.reset(seed=42)
                    assert obs.shape == env.observation_space.shape
                    assert obs.dtype == np.float32
                    assert np.isfinite(obs).all()
                    if _has_v1_myo_sim() and not model_name.endswith("_rigid"):
                        assert has_dgf_actuators(env.model)
                        assert has_compliant_tendons(env.model)
                        assert detect_model_generation(env.model) == "v1_compliant"
                        n_comp = int((env.model.actuator_user[:, 0] == 1.0).sum())
                        assert n_comp > 0
                        assert env.data.userdata.size >= 3 * n_comp
                        assert np.any(env.data.userdata[:n_comp] > 0.0)
                    act = np.full(env.action_space.shape, 0.15, dtype=np.float32)
                    for _ in range(10):
                        obs, rwd, term, trunc, _ = env.step(act)
                        assert obs.dtype == np.float32
                        assert np.isfinite(obs).all()
                        assert np.isfinite(rwd)
                        if term or trunc:
                            break
                finally:
                    env.close()


def test_ppo_smoke_walk_and_mimic_with_synergy_wrapper() -> None:
    """Short SB3 PPO smoke run executes cleanly on Walk and Mimic with SynergyResidualActionWrapper."""
    sb3 = pytest.importorskip("stable_baselines3")

    walk_recipe = "myolegs_v1" if _has_v1_myo_sim() else None
    walk_env = SynergyResidualActionWrapper(
        LegWalkEnvV0(model_recipe=walk_recipe, seed=0)
    )
    try:
        ppo = sb3.PPO(
            "MlpPolicy",
            walk_env,
            n_steps=32,
            batch_size=16,
            n_epochs=2,
            seed=0,
            device="cpu",
            verbose=0,
        )
        ppo.learn(total_timesteps=64)
        obs, _ = walk_env.reset(seed=0)
        action, _ = ppo.predict(obs, deterministic=True)
        assert action.shape == walk_env.action_space.shape
        assert np.isfinite(action).all()
    finally:
        walk_env.close()

    mimic_model = "myofullbody_simple" if _has_v1_myo_sim() else "myofullbody"
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "smoke.npz"
        write_synthetic_clip(
            clip,
            compiled_scene(mimic_model, False),
            seconds=1.0,
            speed=1.0,
            amp=0.05,
            seed=0,
            model_name=mimic_model,
        )
        mimic_env = SynergyResidualActionWrapper(
            MimicEnv(
                model=mimic_model,
                overrides={
                    "motion.clips": str(clip),
                    "reset.mode": "start",
                },
                seed=0,
            )
        )
        try:
            ppo_m = sb3.PPO(
                "MlpPolicy",
                mimic_env,
                n_steps=32,
                batch_size=16,
                n_epochs=2,
                seed=0,
                device="cpu",
                verbose=0,
            )
            ppo_m.learn(total_timesteps=64)
            obs, _ = mimic_env.reset(seed=0)
            action, _ = ppo_m.predict(obs, deterministic=True)
            assert action.shape == mimic_env.action_space.shape
            assert np.isfinite(action).all()
        finally:
            mimic_env.close()


@pytest.mark.skipif(
    not (_has_v1_myo_sim() and _has_mjlab()),
    reason="Requires myo_sim >= 0.3.0 and mjlab",
)
def test_mjlab_v1_config_construction_and_cpu_warp_execution() -> None:
    """Verify mjlab config assembly, regex anchoring, subject_profile propagation, and CPU-Warp stepping."""
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from myo_sim.physics.body_profiles import SUBJECT_PROFILES, build_subject_model

    from myosuite.envs.backends.mjlab.tasks import cpu_reference as ref
    from myosuite.envs.backends.mjlab.tasks.mdp.action_map import apply_action_map
    from myosuite.envs.tasks.fullbody.waypoint.mjlab_cfg import make_waypoint_env_cfg
    from myosuite.envs.tasks.leg.walk.mjlab_cfg import make_leg_walk_env_cfg
    from myosuite.envs.tasks.mimic.mjlab_cfg import make_mimic_env_cfg
    from myosuite.tests.support.host_sync import HostSyncCounter

    for backend in ("cpu", "mjlab"):
        with pytest.raises(ValueError, match="MuJoCo's muscles instead of its own"):
            make_env("myoLegWalk-v0", backend=backend)

    peak_prof = max(SUBJECT_PROFILES.values(), key=lambda p: (p.vmax_scale, p.mass_kg))
    m_simple_ref = build_subject_model("myofullbody_simple", peak_prof.name)

    legs_task = ref.CpuTaskSpec(
        "test-legs-v1", {"model_recipe": "myolegs_v1"}, max_episode_steps=100
    )
    legs_info = ref.compiled_info(legs_task)
    assert legs_info.mujoco_cfg.integrator == "euler"
    legs_init = ref.init_state_from_model(legs_info)
    assert legs_init.joint_pos is not None
    assert all(k.startswith("^") and k.endswith("$") for k in legs_init.joint_pos)

    simple_task = ref.CpuTaskSpec(
        "test-simple-profile",
        {"model_recipe": "myofullbody_simple", "subject_profile": peak_prof.name},
        max_episode_steps=100,
    )
    simple_info = ref.compiled_info(simple_task)
    assert simple_info.mujoco_cfg.integrator == "euler"
    simple_ent = ref.robot_entity_cfg(simple_task)
    assert simple_ent.init_state.joint_pos is None
    ent_model = simple_ent.spec_fn().compile()
    assert ent_model.nkey == 1 and ent_model.key(0).name == "init_state"
    assert np.isclose(_subject_mass(ent_model), _subject_mass(m_simple_ref), atol=1e-4)
    np.testing.assert_allclose(
        ent_model.actuator_user[:, 5], m_simple_ref.actuator_user[:, 5], atol=1e-6
    )

    test_ids = (
        "_testMyoWalkSimpleProfile-v0",
        "_testMyoWaypointSimpleProfile-v0",
        "_testMyoMimicSimpleProfile-v0",
        "_testMyoWalkTaskOnly-v0",
    )
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "mjlab_profile.npz"
        write_synthetic_clip(
            clip,
            compiled_scene("myofullbody_simple", False, subject_profile=peak_prof.name),
            seconds=0.5,
            speed=1.0,
            amp=0.05,
            seed=0,
            model_name="myofullbody_simple",
            subject_profile=peak_prof.name,
        )
        registry.register_env(
            env_id=test_ids[0],
            entry_point="myosuite.envs.tasks.leg.walk.env:LegWalkEnvV0",
            max_episode_steps=50,
            kwargs={
                "model_recipe": "myofullbody_simple",
                "subject_profile": peak_prof.name,
            },
        )
        registry.register_env(
            env_id=test_ids[1],
            entry_point="myosuite.envs.tasks.fullbody.waypoint.env:WaypointEnv",
            max_episode_steps=50,
            kwargs={
                "model_recipe": "myofullbody_simple",
                "subject_profile": peak_prof.name,
                "task": WaypointTaskCfg(waypoints=((0.0, -1.5),)),
            },
        )
        registry.register_env(
            env_id=test_ids[2],
            entry_point="myosuite.envs.tasks.mimic.tracking.env:MimicEnv",
            max_episode_steps=50,
            kwargs={
                "model": "myofullbody_simple",
                "subject_profile": peak_prof.name,
                "overrides": {
                    "motion.clips": str(clip),
                    "reset.mode": "start",
                },
            },
        )
        registry.register_env(
            env_id=test_ids[3],
            entry_point="myosuite.envs.tasks.leg.walk.env:LegWalkEnvV0",
            max_episode_steps=50,
            kwargs={
                "model_recipe": "myolegs_v1",
                "reward_mode": "task_only",
            },
        )
        try:
            for eid, builder in (
                (test_ids[0], make_leg_walk_env_cfg),
                (test_ids[1], make_waypoint_env_cfg),
                (test_ids[2], make_mimic_env_cfg),
                (test_ids[3], make_leg_walk_env_cfg),
            ):
                cfg = builder(eid, play=True)
                cfg.scene.num_envs = 2
                mj_env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
                try:
                    assert mj_env.sim.myo_plant.size == mj_env.sim.mj_model.nu
                    assert mj_env.sim.myo_plant.tendons is not None
                    obs_dict, _ = mj_env.reset()
                    for val in obs_dict.values():
                        assert torch.isfinite(val).all()
                    act = torch.zeros(
                        (2, mj_env.action_manager.total_action_dim),
                        dtype=torch.float32,
                        device="cpu",
                    )
                    obs_dict2, rwd, term, trunc, _ = mj_env.step(act)
                    for val in obs_dict2.values():
                        assert torch.isfinite(val).all()
                    assert torch.isfinite(rwd).all()
                    assert not term.any() and not trunc.any()
                    if eid == test_ids[3]:
                        assert set(rwd.tolist()).issubset({-1.0, 0.0, 1.0})
                finally:
                    mj_env.close()

            cpu_walk = make_env(test_ids[0])
            try:
                syn_map = SynergyResidual.from_env(cpu_walk)
            finally:
                cpu_walk.close()
            syn_cfg = make_leg_walk_env_cfg(test_ids[0], play=True)
            syn_cfg.scene.num_envs = 2
            apply_action_map(syn_cfg, syn_map)
            syn_mj = ManagerBasedRlEnv(cfg=syn_cfg, device="cpu")
            try:
                syn_mj.reset()
                z_act = torch.zeros(
                    (2, syn_mj.action_manager.total_action_dim),
                    dtype=torch.float32,
                    device="cpu",
                )
                assert syn_mj.action_manager.total_action_dim == syn_map.action_dim
                syn_mj.step(z_act)
                with HostSyncCounter(package_only=True) as syncs:
                    syn_mj.step(z_act)
                assert syncs.total == 0, syncs.counts
            finally:
                syn_mj.close()
        finally:
            for eid in test_ids:
                gym.registry.pop(eid, None)
                registry._ENV_REGISTRY.pop(eid, None)


# Files that call ``mj_step`` themselves, and why that is right. Others use ``env.step`` or
# ``CpuPhysics``, because ``mj_step`` runs the new bodies on MuJoCo's muscles.
DIRECT_STEPS = {
    "myosuite/physics/compliant_plant.py": "CpuPhysics",
    "myosuite/envs/gymnasium_env.py": "MyoGymnasiumEnv, for bodies without the new muscles",
    "myosuite/biomechanics/computed_muscle_control.py": "raises for the new muscles",
    "myosuite/biomechanics/hoi_retarget.py": "a hand with servos, no muscles",
    "myosuite/envs/tasks/suites/edits.py": "reads moment arms only",
    "myosuite/integrations/musclemimic/terrain_policy.py": "body of musclemimic_models",
    "training/dynsyn/myosuite_dynsyn/groups.py": "reads muscle lengths only",
    "training/chasetag_teacher/chasetag_teacher/directional.py": "body of myo_sim 0.2 only",
}


def test_only_known_code_steps_the_physics_itself() -> None:
    root = Path(__file__).parents[2]
    if not (root / "training").is_dir():
        pytest.skip("needs the repository")
    found = {
        path.relative_to(root).as_posix()
        for folder in ("myosuite", "scripts", "tools", "training")
        for path in (root / folder).rglob("*.py")
        if "tests" not in path.parts and "mj_step(" in path.read_text(encoding="utf-8")
    }
    assert found == set(DIRECT_STEPS)


def test_cpu_physics_steps_the_muscles_of_the_body() -> None:
    """MuJoCo's own step for a body of 0.2, the muscles of myo_sim for a body of 0.3."""
    model = build_from_recipe("full_arm")[0]
    reference = copy.copy(model)
    physics, data, plain = (
        CpuPhysics(model),
        mujoco.MjData(model),
        mujoco.MjData(reference),
    )
    physics.reset(data)
    mujoco.mj_forward(reference, plain)
    data.ctrl[:] = plain.ctrl[:] = 0.3
    physics.step(data, 20)
    mujoco.mj_step(reference, plain, 20)
    if has_dgf_actuators(model):
        assert np.abs(data.qpos - plain.qpos).max() > 1e-4
        n_elastic = int((model.actuator_user[:, 0] == 1.0).sum())
        assert (data.userdata[:n_elastic] > 0.0).all()
    else:
        np.testing.assert_array_equal(data.qpos, plain.qpos)
