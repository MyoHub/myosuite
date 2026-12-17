# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The scored 1v1 game loads its gait clip only for a nonzero gait/steering shaping weight."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

from myosuite import make_env
from myosuite.tests.support.hf_clip import resolve_walk_clip

pytestmark = pytest.mark.tier1

ENV_ID = "myoChallengeChaseTagFBVs-v0"


def _no_shaping_env():
    from myosuite.envs.myo.tasks.challenge.chase_tag_vs.chase_tag_vs_task_config import (
        ChaseTagVsFullbodySteeredTaskConfig,
    )

    cfg = ChaseTagVsFullbodySteeredTaskConfig(
        w_gait_jpos=0.0, w_gait_jvel=0.0, w_steering=0.0
    )
    return make_env(ENV_ID, task_config=cfg)


def _play(env, steps: int = 5) -> list[tuple]:
    rng = np.random.default_rng(0)
    obs, _ = env.reset(seed=3)
    out = [(obs["agent_0"].copy(), obs["agent_1"].copy(), None, None)]
    for _ in range(steps):
        acts = {
            a: rng.uniform(0.0, 1.0, env.action_space[a].shape).astype(np.float32)
            for a in ("agent_0", "agent_1")
        }
        obs, rwd, _, _, info = env.step(acts)
        out.append((obs["agent_0"].copy(), obs["agent_1"].copy(), info["score"], rwd))
    return out


def test_zero_shaping_weights_never_download(monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub

    def refuse(*args, **kwargs):
        raise AssertionError("gait clip download attempted")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", refuse)
    env = _no_shaping_env()
    try:
        _play(env)
    finally:
        env.close()


def test_fullbody_reset_and_gait_topology(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub

    clip = tmp_path / "gait.npz"
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **_: str(clip))
    game = make_env(ENV_ID)
    try:
        env = game.unwrapped
        game.reset(seed=3)
        model = env.model
        ids = env._meta.jnt_ids["agent_0"]
        names = [model.joint(j).name.removeprefix("a0_") for j in ids]
        qpos = env.data.qpos[None, : model.nq // 2].copy()
        qvel = env.data.qvel[None, : model.nv // 2].copy()
        if mujoco.mjtJoint.mjJNT_BALL in model.jnt_type:
            assert qpos[0, 2] < model.qpos0[2]
            np.testing.assert_array_equal(
                qpos[0, 7:], env.data.qpos[model.nq // 2 + 7 :]
            )
        action = {
            a: np.zeros(game.action_space[a].shape, np.float32) for a in env._agents
        }
        np.savez(
            clip,
            qpos=qpos,
            qvel=qvel,
            joint_names=names[::-1],
            jnt_type=model.jnt_type[ids],
        )
        with pytest.raises(ValueError, match="gait clip"):
            game.step(action)
        for field, value in (("qpos", np.nan), ("qvel", np.inf)):
            bad = {"qpos": qpos.copy(), "qvel": qvel.copy()}
            bad[field][0, -1] = value
            np.savez(clip, joint_names=names, jnt_type=model.jnt_type[ids], **bad)
            with pytest.raises(ValueError, match="finite"):
                env._config._ensure_gait_clip()
        np.savez(
            clip, qpos=qpos, qvel=qvel, joint_names=names, jnt_type=model.jnt_type[ids]
        )
        game.reset(seed=3)
        _, reward, _, _, _ = game.step(action)
        assert all(np.isfinite(list(reward.values())))
        assert env.data.time == pytest.approx(0.01)
        np.testing.assert_array_equal(env._config._gait_qpos_local, qpos[:, 7:])
        np.testing.assert_array_equal(env._config._gait_qvel_local, qvel[:, 6:])
    finally:
        game.close()


def test_gait_reward_is_invariant_to_ball_quaternion_sign() -> None:
    from myosuite.envs.myo.tasks.challenge.chase_tag_vs.chase_tag_vs_model import (
        ChaseTagVsModelMeta,
    )
    from myosuite.terms.multiplayer.chase_tag_vs_reward import (
        compute_gait_steering_reward,
    )

    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <site/><site pos="1 0 0"/>
          <body><freejoint/><geom size=".1"/>
            <body><joint type="ball"/><geom size=".1"/>
              <body><joint/><geom size=".1"/>
                <body><joint type="ball"/><geom size=".1"/></body>
              </body>
            </body>
          </body>
        </worldbody></mujoco>
    """)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    meta = ChaseTagVsModelMeta(
        n_act=0,
        jnt_ids={"agent_0": list(range(model.njnt))},
        site_ids={"agent_0": {"pelvis_site": 0}, "agent_1": {"pelvis_site": 1}},
    )
    ref = data.qpos[None, 7:].copy()

    def score() -> float:
        return compute_gait_steering_reward(
            model,
            data,
            meta,
            "agent_0",
            "agent_1",
            ref,
            data.qvel[None, 6:],
            frame=0,
            target_speed=0,
            pursue=True,
            w_jpos=1,
            w_jvel=0,
            w_heading=0,
        )[0]

    ref[0, -4:] *= -1
    assert score() == pytest.approx(1.0)
    ref[0, -4:] = [0, 1, 0, 0]
    assert score() < 1.0


def test_legacy_gait_metadata_survives_unrelated_target_joints() -> None:
    from dataclasses import replace

    from myosuite.core.trajectory_io import MotionClip
    from myosuite.envs.myo.tasks.challenge.chase_tag_vs.chase_tag_vs_task_config import (
        _SHARED_GAIT_HINGES,
        _gait_mapping,
    )

    # The added hinge changes the addresses of every scored joint.
    body_xml = []
    for prefix in ("a0_", "a1_"):
        joints = (
            ("added_hinge", "hinge"),
            ("gh_joint_r", "ball"),
            ("gh_joint_l", "ball"),
            *((name, "hinge") for name in _SHARED_GAIT_HINGES),
        )
        children = "".join(
            f'<body><joint name="{prefix}{name}" type="{kind}"/>'
            '<geom size=".1"/></body>'
            for name, kind in joints
        )
        body_xml.append(
            f'<body><freejoint name="{prefix}root"/><geom size=".1"/>{children}</body>'
        )
    model = mujoco.MjModel.from_xml_string(
        f"<mujoco><worldbody>{''.join(body_xml)}</worldbody></mujoco>"
    )
    ids = [
        joint
        for joint in range(model.njnt)
        if model.joint(joint).name.startswith("a0_")
    ]
    names = ["root", "elv_angle_r", "elv_angle_l", *reversed(_SHARED_GAIT_HINGES)]
    rates = ["root", *_SHARED_GAIT_HINGES, "elv_angle_l", "elv_angle_r"]
    clip = MotionClip(
        qpos=np.arange(7 + len(names) - 1, dtype=float)[None, :],
        qvel=np.arange(6 + len(rates) - 1, dtype=float)[None, :],
        site_xpos=None,
        site_names=None,
        qpos_joint_names=names,
        qvel_joint_names=rates,
    )
    types = np.full(len(names), mujoco.mjtJoint.mjJNT_HINGE)
    types[0] = mujoco.mjtJoint.mjJNT_FREE
    selected, qpos, qvel = _gait_mapping(model, ids, clip, types)
    for agent, prefix in (("agent_0", "a0_"), ("agent_1", "a1_")):
        assert selected[agent] == [
            model.joint(prefix + joint).id for joint in _SHARED_GAIT_HINGES
        ]
    np.testing.assert_array_equal(
        qpos, clip.qpos[:, [6 + names.index(joint) for joint in _SHARED_GAIT_HINGES]]
    )
    np.testing.assert_array_equal(
        qvel, clip.qvel[:, [5 + rates.index(joint) for joint in _SHARED_GAIT_HINGES]]
    )
    with pytest.raises(ValueError, match="gait clip"):
        _gait_mapping(
            model, ids, replace(clip, qpos_joint_names=["unknown", *names[1:]]), types
        )


@pytest.mark.skipif(
    resolve_walk_clip() is None,
    reason="gait clip (gated Hugging Face dataset) unavailable",
)
def test_default_weights_keep_obs_and_score() -> None:
    from myosuite.envs.myo.tasks.challenge.chase_tag_vs.chase_tag_vs_task_config import (
        ChaseTagVsFullbodySteeredTaskConfig,
    )

    default = ChaseTagVsFullbodySteeredTaskConfig()
    assert (default.w_gait_jpos, default.w_gait_jvel, default.w_steering) == (
        0.15,
        0.05,
        0.6,
    )
    a, b = make_env(ENV_ID), _no_shaping_env()
    try:
        ra, rb = _play(a), _play(b)
        model, cfg = a.unwrapped.model, a.unwrapped._config
        path = resolve_walk_clip()
        assert path is not None
        with np.load(path) as clip:
            positions, rates = clip["qpos"][:, 7:], clip["qvel"][:, 6:]
            if mujoco.mjtJoint.mjJNT_BALL in model.jnt_type:
                source = list(clip["joint_names"][1:])
                for index in (0, 1):
                    ids = cfg._gait_joint_ids[f"agent_{index}"]
                    assert len(set(ids)) == len(ids) == 25
                    names = [
                        model.joint(j).name.removeprefix(f"a{index}_") for j in ids
                    ]
                    assert "knee_angle_r" in names and "elbow_flexion_l" in names
                    assert not any(n.startswith("sternoclavicular") for n in names)
                    columns = [
                        source.index(name.replace("elbow_flexion_", "elbow_flex_"))
                        for name in names
                    ]
                    np.testing.assert_array_equal(
                        cfg._gait_qpos_local, positions[:, columns]
                    )
                    np.testing.assert_array_equal(
                        cfg._gait_qvel_local, rates[:, columns]
                    )
            else:
                np.testing.assert_array_equal(cfg._gait_qpos_local, positions)
                np.testing.assert_array_equal(cfg._gait_qvel_local, rates)
    finally:
        a.close()
        b.close()
    shaped = False
    for (oa0, oa1, sa, wa), (ob0, ob1, sb, wb) in zip(ra, rb):
        np.testing.assert_array_equal(oa0, ob0)
        np.testing.assert_array_equal(oa1, ob1)
        assert sa == sb
        if wa is not None:
            shaped |= any(wa[k] != wb[k] for k in wa)
    assert shaped, "the default weights should still add the shaping reward"


@pytest.mark.parametrize(
    "layout",
    ["swapped", "named", "positional", "qpos_names", "qvel_names", "coordinates"],
)
def test_gait_velocity_column_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    import huggingface_hub

    clip = tmp_path / "gait.npz"
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **_: str(clip))
    game = make_env(ENV_ID)
    try:
        game.reset(seed=3)
        env = game.unwrapped
        model = env.model
        ids = env._meta.jnt_ids["agent_0"]
        qpos = env.data.qpos[None, : model.nq // 2].copy()
        qvel = np.arange(model.nv // 2, dtype=float)[None, :]
        names = [model.joint(j).name.removeprefix("a0_") for j in ids]
        if layout == "swapped":
            rates = qvel.copy()
            velocity_names = names.copy()
            right, left = names.index("knee_angle_r"), names.index("knee_angle_l")
            velocity_names[right], velocity_names[left] = names[left], names[right]
            a, b = model.jnt_dofadr[[ids[right], ids[left]]]
            rates[:, [a, b]] = rates[:, [b, a]]
            np.savez(
                clip,
                qpos=qpos,
                qvel=rates,
                joint_names=names,
                qvel_names=velocity_names,
                jnt_type=model.jnt_type[ids],
            )
        elif layout in ("qpos_names", "qvel_names"):
            np.savez(clip, qpos=qpos, qvel=qvel, **{layout: names})
        elif layout == "coordinates":
            np.savez(
                clip,
                qpos=qpos,
                qvel=qvel,
                qpos_names=np.repeat(
                    names, np.diff(model.jnt_qposadr[ids], append=qpos.shape[1])
                ),
                qvel_names=np.repeat(
                    names, np.diff(model.jnt_dofadr[ids], append=qvel.shape[1])
                ),
            )
        elif layout == "named":
            np.savez(clip, qpos=qpos, qvel=qvel, joint_names=names)
        else:
            np.savez(clip, qpos=qpos, qvel=qvel)
        env._config._ensure_gait_clip()
        np.testing.assert_array_equal(env._config._gait_qpos_local, qpos[:, 7:])
        np.testing.assert_array_equal(env._config._gait_qvel_local, qvel[:, 6:])
    finally:
        game.close()
