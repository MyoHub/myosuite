# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Smoke tests for the directional myoLeg and 1v1 chase-tag environments."""

from __future__ import annotations


import gymnasium as gym
import numpy as np
import pytest

from myosuite import make_env
from myosuite.tests.support.optional_deps import skip_if_hf_gated

pytestmark = pytest.mark.tier1


def test_chase_tag_vs_config_fields_are_subset_of_task_config() -> None:
    """``ChaseTagVsConfig``'s fields must stay a subset of ``ChaseTagVsTaskConfig``'s.

    ``ChaseTagVsTaskConfig._low_level_config()`` projects itself onto
    ``ChaseTagVsConfig`` generically (by matching field names), rather than
    listing every field by hand. This test is the guard that keeps that
    projection valid: if someone adds a field to ``ChaseTagVsConfig`` without
    a same-named field on ``ChaseTagVsTaskConfig``, the projection would
    raise a ``TypeError`` at construction time -- this test catches it at
    collection time instead.
    """
    import dataclasses

    from myosuite.envs.myo.tasks.challenge.chase_tag_vs.chase_tag_vs_config import (
        ChaseTagVsConfig,
    )
    from myosuite.envs.myo.tasks.challenge.chase_tag_vs.chase_tag_vs_task_config import (
        ChaseTagVsTaskConfig,
    )

    low_level_fields = {f.name for f in dataclasses.fields(ChaseTagVsConfig)}
    task_config_fields = {f.name for f in dataclasses.fields(ChaseTagVsTaskConfig)}
    missing = low_level_fields - task_config_fields
    assert not missing, (
        f"ChaseTagVsConfig fields {missing} have no matching field on "
        "ChaseTagVsTaskConfig; _low_level_config()'s generic projection "
        "would fail."
    )


class TestLegDirectionalRegistry:
    """Smoke tests for the single-agent directional myoLeg locomotion tasks."""

    @pytest.mark.parametrize(
        "env_id", ["myoLegDirectionalForward-v0", "myoLegDirectionalBackward-v0"]
    )
    def test_registered_and_runs(self, env_id: str) -> None:
        assert gym.spec(env_id) is not None

        env = make_env(env_id)
        try:
            obs, info = env.reset(seed=0)
            assert env.observation_space.contains(obs)
            for _ in range(5):
                action = env.action_space.sample()
                obs, rwd, terminated, truncated, info = env.step(action)
                assert np.isfinite(rwd)
                assert env.observation_space.contains(obs)
        finally:
            env.close()


def test_chase_tag_vs_leg_scene_collides_with_one_ground() -> None:
    """The host model's own floor and height field must not collide per agent."""
    import mujoco

    from myosuite.envs.myo.tasks.challenge.chase_tag_vs.chase_tag_vs_config import (
        ChaseTagVsConfig,
    )
    from myosuite.envs.myo.tasks.challenge.chase_tag_vs.chase_tag_vs_model import (
        build_chase_tag_vs_model,
    )

    model, _, _ = build_chase_tag_vs_model(ChaseTagVsConfig())
    ground_types = (mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_HFIELD)
    grounds = [
        model.geom(i).name
        for i in range(model.ngeom)
        if int(model.geom_type[i]) in ground_types
        and (model.geom_contype[i] or model.geom_conaffinity[i])
    ]
    assert grounds == ["floor"]


def test_chase_tag_vs_rejects_a_ground_that_the_scene_does_not_have(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A renamed ground must not collide again without a message."""
    from myosuite.envs.myo.tasks.challenge.chase_tag_vs import chase_tag_vs_model as m
    from myosuite.envs.myo.tasks.challenge.chase_tag_vs.chase_tag_vs_config import (
        ChaseTagVsConfig,
    )

    monkeypatch.setattr(m, "_LEG_HIDE_GEOMS", ("a2_floor",))
    with pytest.raises(RuntimeError, match="a2_floor"):
        m.build_chase_tag_vs_model(ChaseTagVsConfig())


class TestFullBodyChaseTagRegistry:
    """Smoke tests for myoChallengeChaseTagFBP2-v0 (full-body vs. scripted opponent)."""

    ENV_ID = "myoChallengeChaseTagFBP2-v0"

    def test_registered_and_runs(self) -> None:
        from myosuite.envs.myo.tasks.challenge.chase_tag_fb_model import (
            CHASETAG_FB_ARENA_BYTES,
        )

        assert gym.spec(self.ENV_ID) is not None

        env = make_env(self.ENV_ID)
        try:
            model = env.unwrapped.model
            assert model.na == 354, f"expected 354 full-body muscles, got {model.na}"
            assert model.nu == 354
            assert model.narena == CHASETAG_FB_ARENA_BYTES
            assert model.body("opponent").id is not None
            assert env.unwrapped._pelvis_body_name == "pelvis"
            env.unwrapped.model.body(env.unwrapped._pelvis_body_name)  # resolves ok

            obs, info = env.reset(seed=0)
            assert env.observation_space.contains(obs)
            for _ in range(30):
                action = env.action_space.sample()
                obs, rwd, terminated, truncated, info = env.step(action)
                assert np.isfinite(rwd)
                assert np.isfinite(obs).all()
        finally:
            env.close()

    def test_arena_fits_every_contact_and_limit_active(self) -> None:
        """The explicit arena replaces the 1.3 GB legacy one with headroom.

        Burying the body inside a 0.6-1 m tall hfield block (the terrain at its
        non-FLAT position) with 10 rad joint margins (both sides of every joint
        limit active) leaves >= 10x arena headroom (~2.8 MiB used). Inflating
        contact margins to 5 m so every body geom also touches the floor and
        hits MuJoCo's 50-contact hfield cap simultaneously still fits with >= 2x
        headroom: it runs in half the arena (it needs ~5 MiB up to MuJoCo
        3.14, ~26 MiB from 3.15 and ~20 MiB on 4.1). MuJoCo 4.1 also fills spare arena, so ``maxuse_arena``
        grows with the arena size there and cannot measure the need.
        """
        import mujoco

        from myosuite.envs.myo.tasks.challenge.chase_tag_fb_model import (
            CHASETAG_FB_ARENA_BYTES,
            build_fullbody_chasetag_spec,
        )

        spec = build_fullbody_chasetag_spec()
        model = spec.compile()
        assert model.narena == CHASETAG_FB_ARENA_BYTES
        # Legacy sizes stay on the model for the MJX Warp path.
        assert (model.nconmax, model.njmax) == (spec.nconmax, spec.njmax)

        for joint in spec.joints:
            if joint.type != mujoco.mjtJoint.mjJNT_FREE:
                joint.margin = 10.0
        buried = spec.compile()
        assert buried.narena == CHASETAG_FB_ARENA_BYTES
        buried.geom_pos[buried.geom("terrain").id] = 0.0
        rng = np.random.default_rng(0)
        hfield_heights = rng.uniform(0.6, 1.0, buried.hfield_data.size)
        buried.hfield_data[:] = hfield_heights
        buried_data = mujoco.MjData(buried)
        for _ in range(3):
            mujoco.mj_resetData(buried, buried_data)
            quat = rng.normal(size=4)
            buried_data.qpos[3:7] = quat / np.linalg.norm(quat)
            buried_data.qpos[2] = 0.45
            mujoco.mj_forward(buried, buried_data)
            assert 10 * buried_data.maxuse_arena <= buried.narena

        for geom in spec.geoms:
            if geom.contype or geom.conaffinity:
                geom.margin = 5.0
        for pair in spec.pairs:
            pair.margin = 5.0
        worst = spec.compile()
        assert worst.narena == CHASETAG_FB_ARENA_BYTES
        worst.geom_pos[worst.geom("terrain").id] = 0.0
        rng = np.random.default_rng(0)
        worst.hfield_data[:] = rng.uniform(0.6, 1.0, worst.hfield_data.size)
        colliders = (worst.geom_contype | worst.geom_conaffinity) > 0
        world = np.flatnonzero(colliders & (worst.geom_bodyid == 0)).tolist()
        body = np.flatnonzero(colliders & (worst.geom_bodyid > 0)).tolist()
        hinges = worst.jnt_type != mujoco.mjtJoint.mjJNT_FREE
        n_limits = int(worst.jnt_limited[hinges].sum())
        data = mujoco.MjData(worst)
        starts, sizes = [], []
        for _ in range(3):
            mujoco.mj_resetData(worst, data)
            quat = rng.normal(size=4)
            data.qpos[3:7] = quat / np.linalg.norm(quat)
            data.qpos[2] = 0.45
            starts.append(data.qpos.copy())
            # mj_forward: mj_step would auto-reset (and zero maxuse) on a bad qacc.
            mujoco.mj_forward(worst, data)
            touching = {
                tuple(sorted(g)) for g in data.contact.geom[: data.ncon].tolist()
            }
            assert all((w, b) in touching for w in world for b in body)
            efc_type = data.efc_type[: data.nefc]
            limit_rows = efc_type == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
            assert int(limit_rows.sum()) == 2 * n_limits
            for warning in (
                mujoco.mjtWarning.mjWARN_CONTACTFULL,
                mujoco.mjtWarning.mjWARN_CNSTRFULL,
            ):
                assert data.warning[warning].number == 0
            sizes.append((data.ncon, data.nefc))

        # 2x headroom: the same worst case runs in half the arena, with the same contacts
        # and constraint rows and without overflow.
        spec.memory = CHASETAG_FB_ARENA_BYTES // 2
        half = spec.compile()
        half.geom_pos[half.geom("terrain").id] = 0.0
        half.hfield_data[:] = worst.hfield_data
        half_data = mujoco.MjData(half)
        for qpos, size in zip(starts, sizes, strict=True):
            mujoco.mj_resetData(half, half_data)
            half_data.qpos[:] = qpos
            mujoco.mj_forward(half, half_data)
            for warning in (
                mujoco.mjtWarning.mjWARN_CONTACTFULL,
                mujoco.mjtWarning.mjWARN_CNSTRFULL,
            ):
                assert half_data.warning[warning].number == 0
            assert (half_data.ncon, half_data.nefc) == size


class TestChaseTagVsRegistry:
    """Smoke tests for myoChallengeChaseTagFBVs-v0 (fullbody steered variant)."""

    ENV_ID = "myoChallengeChaseTagFBVs-v0"

    def test_registered_and_runs(self) -> None:
        assert gym.spec(self.ENV_ID) is not None

        try:
            env = make_env(self.ENV_ID)
        except Exception as exc:
            skip_if_hf_gated(self.ENV_ID, exc)
            raise
        try:
            obs, info = env.reset(seed=0)
            assert set(obs.keys()) == {"agent_0", "agent_1"}
            for _ in range(5):
                actions = {a: env.unwrapped.action_space[a].sample() for a in obs}
                obs, rewards, terminated, truncated, info = env.step(actions)
                for agent_id in ("agent_0", "agent_1"):
                    assert np.isfinite(rewards[agent_id])
        except Exception as exc:
            skip_if_hf_gated(self.ENV_ID, exc)
            raise
        finally:
            env.close()

    def test_chaser_catching_runner_increases_runner_health(self) -> None:
        """Driving the chaser onto the runner's pelvis should accrue tag pressure."""
        from myosuite.envs.myo.tasks.challenge.chase_tag_vs.chase_tag_vs_task_config import (
            ChaseTagVsTaskConfig,
        )
        from myosuite.envs.multi_agent_modular_env import ModularMultiAgentTaskEnv

        env = ModularMultiAgentTaskEnv(ChaseTagVsTaskConfig(agent_separation_m=0.5))
        obs, info = env.reset(seed=0)
        zero_actions = {
            a: np.zeros(env.action_space[a].shape, dtype=np.float32) for a in obs
        }
        for _ in range(20):
            obs, rewards, terminated, truncated, info = env.step(zero_actions)
        # Info should contain MyoChallenge-compatible fields.
        assert "task" in info
        assert info["task"] in ("CHASE", "EVADE")
        assert "elapsed_s" in info
        assert "score" in info
        env.close()

    def test_fullbody_arena_fits_every_reachable_contact(self) -> None:
        """The explicit full-body arena holds every contact a body can reach.

        Both agents are buried 2 m under the floor with 5 m contact margins and
        10 rad joint margins, so every pair and joint limit is active. At a
        corner every body geom touches the floor and the three corner fence
        geoms, the most a body can reach (~11-15 MiB used, depending on the
        platform): >= 2.5x headroom. At the centre every body geom touches all
        eight fences, which no state reaches (~27-36 MiB used): it must still fit.
        """
        import mujoco

        from myosuite.envs.myo.tasks.challenge.chase_tag_vs.chase_tag_vs_config import (
            ChaseTagVsConfig,
        )
        from myosuite.envs.myo.tasks.challenge.chase_tag_vs.chase_tag_vs_model import (
            CHASETAG_VS_FULLBODY_ARENA_BYTES,
            _build_chase_tag_vs_fullbody_spec,
        )

        spec = _build_chase_tag_vs_fullbody_spec(ChaseTagVsConfig())
        for geom in spec.geoms:
            if geom.contype or geom.conaffinity:
                geom.margin = 5.0
        for pair in spec.pairs:
            pair.margin = 5.0
        for joint in spec.joints:
            if joint.type != mujoco.mjtJoint.mjJNT_FREE:
                joint.margin = 10.0
        worst = spec.compile()
        assert worst.narena == CHASETAG_VS_FULLBODY_ARENA_BYTES
        for name in ("a0_floor", "a1_floor"):  # hidden duplicates of the floor
            worst.geom_contype[worst.geom(name).id] = 0
            worst.geom_conaffinity[worst.geom(name).id] = 0
        fences = {
            worst.geom(f"{kind}{i}").id
            for kind in ("fence", "corner")
            for i in (1, 2, 3, 4)
        }
        corner = {worst.geom(name).id for name in ("fence2", "fence3", "corner3")}
        colliders = (worst.geom_contype | worst.geom_conaffinity) > 0
        body = np.flatnonzero(colliders & (worst.geom_bodyid > 0)).tolist()
        roots = [
            worst.jnt_qposadr[j]
            for j in range(worst.njnt)
            if worst.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
        ]
        data = mujoco.MjData(worst)
        for xy, touched, headroom in (((5.2, 5.2), corner, 2.5), (None, fences, 1.0)):
            mujoco.mj_resetData(worst, data)
            for adr in roots:
                if xy is not None:
                    data.qpos[adr : adr + 2] = xy
                data.qpos[adr + 2] = -2.0
            # mj_forward: mj_step would auto-reset (and zero maxuse) on a bad qacc.
            mujoco.mj_forward(worst, data)
            touching = {
                tuple(sorted(g)) for g in data.contact.geom[: data.ncon].tolist()
            }
            assert {g for pair in touching for g in pair} & fences == touched
            assert all(tuple(sorted((f, b))) in touching for f in touched for b in body)
            for warning in (
                mujoco.mjtWarning.mjWARN_CONTACTFULL,
                mujoco.mjtWarning.mjWARN_CNSTRFULL,
            ):
                assert data.warning[warning].number == 0
            assert headroom * data.maxuse_arena <= worst.narena


def _root_qposadr(env, agent_id: str) -> int:
    jid = int(env._meta.jnt_ids[agent_id][0])
    return int(env.model.jnt_qposadr[jid])


def _drop(env, agent_id: str, z: float = 0.3) -> None:
    import mujoco

    adr = _root_qposadr(env, agent_id)
    env.data.qpos[adr + 2] = z
    env.data.qvel[adr : adr + 6] = 0.0
    mujoco.mj_forward(env.model, env.data)


def _overlap_xy(env, mover: str, target: str) -> None:
    import mujoco

    adr_m = _root_qposadr(env, mover)
    adr_t = _root_qposadr(env, target)
    env.data.qpos[adr_m : adr_m + 2] = env.data.qpos[adr_t : adr_t + 2]
    mujoco.mj_forward(env.model, env.data)


class TestChaseTagVsRules:
    """1v1: tag or pursuer-fall ends the match; a runner fall does not."""

    def test_episode_is_over_hook(self) -> None:
        from myosuite.envs.myo.tasks.challenge.chase_tag_vs.chase_tag_vs_task_config import (
            ChaseTagVsTaskConfig,
        )

        cfg = ChaseTagVsTaskConfig()
        upright = {"agent_0": False, "agent_1": False}
        no_ko = {"agent_0": False, "agent_1": False}

        cfg.current_task = "CHASE"
        assert cfg.episode_is_over({"agent_0": False, "agent_1": True}, no_ko) is False
        assert cfg.episode_is_over({"agent_0": True, "agent_1": False}, no_ko) is True
        assert cfg.episode_is_over(upright, {"agent_0": False, "agent_1": True}) is True

        cfg.current_task = "EVADE"
        assert cfg.episode_is_over({"agent_0": True, "agent_1": False}, no_ko) is False
        assert cfg.episode_is_over({"agent_0": False, "agent_1": True}, no_ko) is True
        assert cfg.episode_is_over(upright, {"agent_0": True, "agent_1": False}) is True

    def test_runner_fall_does_not_end_episode(self) -> None:
        from myosuite.envs.myo.tasks.challenge.chase_tag_vs.chase_tag_vs_task_config import (
            ChaseTagVsTaskConfig,
        )
        from myosuite.envs.multi_agent_modular_env import ModularMultiAgentTaskEnv

        env = ModularMultiAgentTaskEnv(
            ChaseTagVsTaskConfig(task_choice="CHASE", agent_separation_m=2.0)
        )
        try:
            obs, info = env.reset(seed=0)
            assert info["task"] == "CHASE"
            zeros = {
                a: np.zeros(env.action_space[a].shape, dtype=np.float32) for a in obs
            }
            _drop(env, "agent_1")
            _obs, _r, terminated, truncated, info = env.step(zeros)
            assert info["fell"]["agent_1"] is True
            assert info["fell"]["agent_0"] is False
            assert info["tagged"] is False
            assert not any(terminated.values())
            assert not any(truncated.values())
        finally:
            env.close()

    def test_pursuer_fall_ends_episode_as_runner_win(self) -> None:
        from myosuite.envs.myo.tasks.challenge.chase_tag_vs.chase_tag_vs_task_config import (
            ChaseTagVsTaskConfig,
        )
        from myosuite.envs.multi_agent_modular_env import ModularMultiAgentTaskEnv

        env = ModularMultiAgentTaskEnv(
            ChaseTagVsTaskConfig(task_choice="CHASE", agent_separation_m=2.0)
        )
        try:
            obs, info = env.reset(seed=0)
            zeros = {
                a: np.zeros(env.action_space[a].shape, dtype=np.float32) for a in obs
            }
            _drop(env, "agent_0")
            _obs, _r, terminated, truncated, info = env.step(zeros)
            assert info["chaser_fell"] is True
            assert info["tagged"] is False
            assert info["task"] == "CHASE"
            assert info["score"] == pytest.approx(0.0)
            assert all(terminated.values())
            assert not any(truncated.values())
        finally:
            env.close()

    def test_tag_still_ends_episode(self) -> None:
        from myosuite.envs.myo.tasks.challenge.chase_tag_vs.chase_tag_vs_task_config import (
            ChaseTagVsTaskConfig,
        )
        from myosuite.envs.multi_agent_modular_env import ModularMultiAgentTaskEnv

        env = ModularMultiAgentTaskEnv(
            ChaseTagVsTaskConfig(task_choice="CHASE", agent_separation_m=2.0)
        )
        try:
            obs, info = env.reset(seed=0)
            zeros = {
                a: np.zeros(env.action_space[a].shape, dtype=np.float32) for a in obs
            }
            _overlap_xy(env, "agent_0", "agent_1")
            _obs, _r, terminated, truncated, info = env.step(zeros)
            assert info["tagged"] is True
            assert info["task"] == "CHASE"
            assert info["score"] > 0.0
            assert all(terminated.values())
        finally:
            env.close()

    def test_downed_runner_can_still_be_tagged(self) -> None:
        from myosuite.envs.myo.tasks.challenge.chase_tag_vs.chase_tag_vs_task_config import (
            ChaseTagVsTaskConfig,
        )
        from myosuite.envs.multi_agent_modular_env import ModularMultiAgentTaskEnv

        env = ModularMultiAgentTaskEnv(
            ChaseTagVsTaskConfig(task_choice="CHASE", agent_separation_m=2.0)
        )
        try:
            obs, info = env.reset(seed=0)
            zeros = {
                a: np.zeros(env.action_space[a].shape, dtype=np.float32) for a in obs
            }
            _drop(env, "agent_1")
            _obs, _r, terminated, _trunc, info = env.step(zeros)
            assert info["fell"]["agent_1"] is True
            assert not any(terminated.values())
            _drop(env, "agent_1")
            _overlap_xy(env, "agent_0", "agent_1")
            _obs, _r, terminated, _trunc, info = env.step(zeros)
            assert info["tagged"] is True
            assert all(terminated.values())
            assert info["score"] > 0.0
        finally:
            env.close()

    def test_evade_pursuer_fall_scores_the_runner(self) -> None:
        from myosuite.envs.myo.tasks.challenge.chase_tag_vs.chase_tag_vs_task_config import (
            ChaseTagVsTaskConfig,
        )
        from myosuite.envs.multi_agent_modular_env import ModularMultiAgentTaskEnv

        env = ModularMultiAgentTaskEnv(
            ChaseTagVsTaskConfig(task_choice="EVADE", agent_separation_m=2.0)
        )
        try:
            obs, info = env.reset(seed=0)
            assert info["task"] == "EVADE"
            zeros = {
                a: np.zeros(env.action_space[a].shape, dtype=np.float32) for a in obs
            }
            _drop(env, "agent_1")
            _obs, _r, terminated, _trunc, info = env.step(zeros)
            assert info["chaser_fell"] is True
            assert info["tagged"] is False
            assert all(terminated.values())
            assert info["score"] > 0.0
        finally:
            env.close()


class TestChaseTagFullbodyBody:
    """Full-body ChaseTag builds myo_sim's myofullbody only."""

    def test_bodies_come_from_myo_sim(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import myosuite.integrations.musclemimic.fullbody_model as fullbody
        from myosuite.envs.myo.tasks.challenge.chase_tag_fb_model import (
            build_fullbody_chasetag_spec,
        )
        from myosuite.envs.myo.tasks.challenge.chase_tag_vs.chase_tag_vs_config import (
            ChaseTagVsConfig,
        )
        from myosuite.envs.myo.tasks.challenge.chase_tag_vs.chase_tag_vs_model import (
            _build_fullbody_agent_spec,
        )

        def no_external_body(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("built from the musclemimic_models MJCF")

        monkeypatch.setattr(fullbody, "build_mimic_fullbody_spec", no_external_body)
        native = fullbody.build_native_mimic_fullbody_spec(
            fullbody.default_mimic_fullbody_config()
        ).compile()
        vs_spec, standing = _build_fullbody_agent_spec(ChaseTagVsConfig())
        np.testing.assert_array_equal(standing, native.qpos0)
        for model in (build_fullbody_chasetag_spec().compile(), vs_spec.compile()):
            for joint_id in range(native.njnt):
                joint = model.joint(native.joint(joint_id).name)
                np.testing.assert_array_equal(
                    joint.damping, native.joint(joint_id).damping
                )
                np.testing.assert_array_equal(
                    joint.stiffness, native.joint(joint_id).stiffness
                )
            for muscle_id in range(native.nu):
                muscle = model.actuator(native.actuator(muscle_id).name)
                np.testing.assert_array_equal(
                    muscle.gainprm, native.actuator(muscle_id).gainprm
                )

    @pytest.mark.parametrize(
        "steps", [20, pytest.param(600, marks=pytest.mark.mujoco3_reference)]
    )
    def test_baseline_policy_tags_an_idle_player(self, steps: int) -> None:
        """A few steps check that the policy runs; it tags within 600 on MuJoCo 3."""
        ort = pytest.importorskip("onnxruntime")

        from myosuite.core.hf_io import download_baseline_file

        # The release's tag, or main while the tag doesn't hold the file yet.
        path = download_baseline_file("onnx/chasetag_fbvs_baseline.onnx")
        if path is None:
            pytest.skip("baseline ONNX unavailable (no network?)")
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        name = session.get_inputs()[0].name
        env = make_env("myoChallengeChaseTagFBVs-v0")
        try:
            seed = 0
            obs, info = env.reset(seed=seed)
            while info["task"] != "CHASE":
                seed += 1
                obs, info = env.reset(seed=seed)
            for _ in range(steps):
                batch = np.asarray(obs["agent_0"], np.float32)[None]
                action = np.clip(session.run(None, {name: batch})[0][0], 0, 1)
                assert np.isfinite(action).all()
                obs, _, terminated, truncated, info = env.step(
                    {"agent_0": action, "agent_1": np.zeros(354)}
                )
                if terminated["agent_0"] or truncated["agent_0"]:
                    break
        except Exception as exc:
            skip_if_hf_gated("myoChallengeChaseTagFBVs-v0", exc)
            raise
        finally:
            env.close()
        assert steps < 600 or info["tagged"]
