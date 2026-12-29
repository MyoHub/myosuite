# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Smoke tests for ModularMultiAgentTaskEnv and related infrastructure.

These tests use a minimal two-body MuJoCo model with one actuator per agent
so they run in < 1 s without any MuscleMimic dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
import pytest

from myosuite.core.multi_agent_config import MultiAgentTaskConfig
from myosuite.core.registry import _ENV_REGISTRY, register_task
from myosuite.envs.multi_agent_modular_env import (
    ModularMultiAgentSingleAgentWrapper,
    ModularMultiAgentTaskEnv,
)
from myosuite import make_env
from myosuite.utils.checkpoint_manifest import contract_from_env
from myosuite.utils.deployment_manifest import env_deployment_manifest

pytestmark = pytest.mark.tier1

# ---------------------------------------------------------------------------
# Minimal two-agent MJCF
# ---------------------------------------------------------------------------

_MJCF = """
<mujoco model="dummy_two_agent">
  <worldbody>
    <body name="a0_body" pos="0 0.5 0">
      <joint name="a0_j0" type="slide" axis="1 0 0" range="-1 1"/>
      <geom type="sphere" size="0.1" mass="1"/>
    </body>
    <body name="a1_body" pos="0 -0.5 0">
      <joint name="a1_j0" type="slide" axis="1 0 0" range="-1 1"/>
      <geom type="sphere" size="0.1" mass="1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="a0_act0" joint="a0_j0" gear="10"/>
    <motor name="a1_act0" joint="a1_j0" gear="10"/>
  </actuator>
</mujoco>
"""


# ---------------------------------------------------------------------------
# Dummy task config
# ---------------------------------------------------------------------------


@dataclass
class DummyMultiAgentConfig(MultiAgentTaskConfig):
    """Minimal two-agent task: two sliding masses, zero-damage, trivial obs."""

    agents: tuple[str, ...] = ("agent_0", "agent_1")
    max_episode_steps: int = 10

    def build_model(self) -> tuple[mujoco.MjModel, mujoco.MjData, dict]:
        model = mujoco.MjModel.from_xml_string(_MJCF)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        # meta: maps each agent to its actuator index
        meta = {
            "act_indices": {
                "agent_0": [0],
                "agent_1": [1],
            },
            "jnt_ids": {
                "agent_0": [0],
                "agent_1": [1],
            },
        }
        return model, data, meta

    @property
    def n_substeps(self) -> int:
        return 5

    def obs_dim(self, model, data, meta, agent_id: str) -> int:
        return 2  # [qpos, qvel] for this agent's joint

    def act_indices(self, meta: dict, agent_id: str) -> list[int]:
        return meta["act_indices"][agent_id]

    def get_obs(self, model, data, meta, agent_id: str, health: dict) -> np.ndarray:
        jid = meta["jnt_ids"][agent_id][0]
        qpos_adr = model.jnt_qposadr[jid]
        qvel_adr = model.jnt_dofadr[jid]
        return np.array([data.qpos[qpos_adr], data.qvel[qvel_adr]], dtype=np.float32)

    def compute_damage(self, model, data, meta) -> dict[str, float]:
        return {"agent_0": 0.0, "agent_1": 0.0}

    def compute_reward(
        self, data, meta, agent_id, damage_delivered, health, actions, fell, ko
    ) -> float:
        return 0.0

    def get_info(
        self, data, meta, health, damage_delivered, fell, ko, step_count
    ) -> dict:
        return {"step": step_count}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_env_spaces():
    """Observation and action spaces have correct dtypes and shapes."""
    env = ModularMultiAgentTaskEnv(DummyMultiAgentConfig())
    assert set(env.observation_space.spaces) == {"agent_0", "agent_1"}
    assert set(env.action_space.spaces) == {"agent_0", "agent_1"}
    assert env.observation_space["agent_0"].shape == (2,)
    assert env.observation_space["agent_1"].shape == (2,)
    assert env.action_space["agent_0"].shape == (1,)
    assert env.action_space["agent_1"].shape == (1,)
    env.close()


def test_reset_returns_correct_shapes():
    """reset() returns obs dict with correct shapes."""
    env = ModularMultiAgentTaskEnv(DummyMultiAgentConfig())
    obs, info = env.reset(seed=0)
    assert set(obs) == {"agent_0", "agent_1"}
    assert obs["agent_0"].shape == (2,)
    assert obs["agent_1"].shape == (2,)
    assert isinstance(info, dict)
    env.close()


def test_step_returns_correct_shapes():
    """step() returns dicts with correct keys and value shapes."""
    env = ModularMultiAgentTaskEnv(DummyMultiAgentConfig())
    env.reset(seed=0)
    actions = {a: env.action_space[a].sample() for a in ("agent_0", "agent_1")}
    obs, rewards, terminated, truncated, info = env.step(actions)
    assert set(obs) == {"agent_0", "agent_1"}
    assert set(rewards) == {"agent_0", "agent_1"}
    assert set(terminated) == {"agent_0", "agent_1"}
    assert set(truncated) == {"agent_0", "agent_1"}
    assert isinstance(info, dict)
    env.close()


def test_scoring_hooks_read_post_integration_state() -> None:
    """Damage, falls, rewards and observations see the final integrated pose."""

    class DerivedStateConfig(DummyMultiAgentConfig):
        def compute_damage(self, model, data, meta) -> dict[str, float]:
            ref = mujoco.MjData(model)
            mujoco.mj_copyData(ref, model, data)
            mujoco.mj_forward(model, ref)
            for field in ("xpos", "geom_xpos", "cvel", "actuator_velocity"):
                np.testing.assert_allclose(
                    getattr(data, field), getattr(ref, field), atol=1e-12
                )
            return super().compute_damage(model, data, meta)

        def check_fell(self, data, meta, agent_id: str) -> bool:
            return bool(data.xpos[1, 0] > 0)

        def compute_reward(self, data, meta, agent_id, *args) -> float:
            return float(data.xpos[1, 0])

        def get_obs(self, model, data, meta, agent_id, health) -> np.ndarray:
            return data.xpos[1, :2].astype(np.float32)

    env = ModularMultiAgentTaskEnv(DerivedStateConfig())
    try:
        env.reset(seed=0)
        obs, rewards, terminated, _, _ = env.step({a: np.ones(1) for a in env._agents})
        assert all(terminated.values())
        for agent in env._agents:
            assert rewards[agent] == pytest.approx(env.data.qpos[0], abs=1e-12)
            assert obs[agent][0] == pytest.approx(env.data.qpos[0], abs=1e-10)
    finally:
        env.close()


@pytest.mark.parametrize("fullbody", [False, True])
def test_chase_tag_roles_follow_reset_seed(fullbody: bool) -> None:
    """Both chase-tag reset hooks consume the Gymnasium-seeded generator."""
    from myosuite.envs.myo.tasks.challenge.chase_tag_vs.chase_tag_vs_task_config import (
        ChaseTagVsFullbodySteeredTaskConfig,
        ChaseTagVsTaskConfig,
    )

    cfg_type = ChaseTagVsFullbodySteeredTaskConfig if fullbody else ChaseTagVsTaskConfig
    env = ModularMultiAgentTaskEnv(cfg_type())
    try:
        for seed in range(8):
            first, first_info = env.reset(seed=seed)
            expected_role = str(np.random.default_rng(seed).choice(["CHASE", "EVADE"]))
            assert first_info["task"] == expected_role
            env.reset()
            second, second_info = env.reset(seed=seed)
            assert first_info == second_info
            for agent in first:
                np.testing.assert_array_equal(first[agent], second[agent])
        roles = [env.reset()[1]["task"] for _ in range(16)]
        assert set(roles) == {"CHASE", "EVADE"}
    finally:
        env.close()


def test_truncation_at_max_steps():
    """Episode truncates after max_episode_steps."""
    cfg = DummyMultiAgentConfig(max_episode_steps=3)
    env = ModularMultiAgentTaskEnv(cfg)
    env.reset(seed=0)
    for i in range(3):
        actions = {a: env.action_space[a].sample() for a in env._agents}
        obs, rewards, terminated, truncated, info = env.step(actions)
    assert any(truncated.values()), "Should truncate at step 3"
    env.close()


def test_default_episode_is_over_any_fall_or_ko():
    """Boxing/fencing keep the default: any fall or KO ends the match."""
    cfg = DummyMultiAgentConfig()
    fell_one = {"agent_0": True, "agent_1": False}
    ko_none = {"agent_0": False, "agent_1": False}
    assert cfg.episode_is_over(fell_one, ko_none) is True
    assert cfg.episode_is_over({"agent_0": False, "agent_1": False}, ko_none) is False
    assert (
        cfg.episode_is_over(
            {"agent_0": False, "agent_1": False},
            {"agent_0": False, "agent_1": True},
        )
        is True
    )


def test_ko_terminates_episode():
    """Episode terminates when any agent's health reaches ko_threshold."""

    @dataclass
    class HighDamageConfig(DummyMultiAgentConfig):
        @property
        def ko_threshold(self) -> float:
            return 1.0  # very low KO threshold

        def compute_damage(self, model, data, meta) -> dict[str, float]:
            return {"agent_0": 100.0, "agent_1": 100.0}  # massive damage

        @property
        def health_update_scale(self) -> float:
            return 1.0

    env = ModularMultiAgentTaskEnv(HighDamageConfig())
    env.reset(seed=0)
    actions = {a: env.action_space[a].sample() for a in env._agents}
    _, _, terminated, _, _ = env.step(actions)
    assert all(terminated.values()), "Both agents should be terminated by KO"
    env.close()


def test_single_agent_wrapper_reset_and_step():
    """SingleAgentWrapper exposes the correct obs/action space."""
    base = ModularMultiAgentTaskEnv(DummyMultiAgentConfig())
    env = ModularMultiAgentSingleAgentWrapper(base, agent_id="agent_0")

    obs, info = env.reset(seed=0)
    assert obs.shape == (2,), f"Expected (2,), got {obs.shape}"

    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    assert obs.shape == (2,)
    assert isinstance(reward, float)
    env.close()


def test_manifests_record_the_control_step() -> None:
    env = ModularMultiAgentSingleAgentWrapper(
        ModularMultiAgentTaskEnv(DummyMultiAgentConfig())
    )
    timing = env_deployment_manifest(env)["timing"]
    assert timing["control_dt"] == pytest.approx(0.01)
    assert timing["decimation"] == 5
    assert contract_from_env(env)["ctrl_dt"] == pytest.approx(0.01)


def test_register_task_routes_multi_agent():
    """register_task detects MultiAgentTaskConfig and registers correctly."""
    cfg = DummyMultiAgentConfig()
    env_id = register_task(cfg, env_id="DummyMultiAgent-test-v0")
    assert env_id == "DummyMultiAgent-test-v0"

    env = make_env("DummyMultiAgent-test-v0")
    obs, info = env.reset(seed=0)
    assert set(obs) == {"agent_0", "agent_1"}
    env.close()


_TIME_LIMIT_ENV_ID = "DummyMultiAgentTimeLimit-test-v0"


def _make_time_limited_env() -> gym.Env:
    """``gym.make`` of the dummy task registered with a 3-step limit."""
    register_task(DummyMultiAgentConfig(max_episode_steps=3), env_id=_TIME_LIMIT_ENV_ID)
    return make_env(_TIME_LIMIT_ENV_ID)


def test_gym_make_keeps_per_agent_dicts_at_the_step_limit():
    """No gymnasium TimeLimit replaces the env's per-agent ``truncated`` dict."""
    env = _make_time_limited_env()
    env.reset(seed=0)
    for _ in range(3):
        _, rewards, terminated, truncated, _ = env.step(env.action_space.sample())
        assert (
            set(rewards) == set(terminated) == set(truncated) == {"agent_0", "agent_1"}
        )
    assert truncated == {"agent_0": True, "agent_1": True}
    assert terminated == {"agent_0": False, "agent_1": False}
    # The limit is still reported, by the env and by the registry.
    assert env.get_wrapper_attr("max_episode_steps") == 3
    assert _ENV_REGISTRY[_TIME_LIMIT_ENV_ID]["max_episode_steps"] == 3
    env.close()


def test_single_agent_wrapper_reaches_the_step_limit():
    """The single-agent view of a ``gym.make`` env truncates instead of crashing."""
    env = ModularMultiAgentSingleAgentWrapper(_make_time_limited_env(), "agent_0")
    for seed in (0, 1):  # a second episode starts cleanly after the truncation
        env.reset(seed=seed)
        for _ in range(3):
            _, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        assert (terminated, truncated) == (False, True)
        assert isinstance(reward, float)
    env.close()


@dataclass
class _TagAtOriginConfig(DummyMultiAgentConfig):
    """Agents start 1 m apart; both at ``qpos0`` (MuJoCo's auto-reset) reads as a tag."""

    max_episode_steps: int = 50

    def on_reset(self, model, data, meta, np_random) -> None:
        data.qpos[:] = [0.5, -0.5]
        mujoco.mj_forward(model, data)

    def compute_damage(self, model, data, meta) -> dict[str, float]:
        tagged = abs(data.qpos[0] - data.qpos[1]) < 0.1
        return {"agent_0": self.ko_threshold if tagged else 0.0, "agent_1": 0.0}

    def compute_reward(
        self, data, meta, agent_id, damage_delivered, health, actions, fell, ko
    ) -> float:
        return 100.0 if ko["agent_1"] else 0.5

    def get_info(self, data, meta, health, damage_delivered, fell, ko, step_count):
        return {"tagged": bool(ko["agent_1"])}


def _diverge(env: ModularMultiAgentTaskEnv) -> tuple[tuple[Any, ...], list[dict]]:
    """Two normal steps, then a step from a NaN velocity (MuJoCo resets to qpos0)."""
    env.reset(seed=0)
    hold = {a: np.zeros(1, np.float32) for a in env._agents}
    infos = []
    for _ in range(2):
        _, _, terminated, _, info = env.step(hold)
        assert not any(terminated.values())
        infos.append(info)
    env.data.qvel[0] = np.nan
    return env.step(hold), infos


def test_a_diverged_step_terminates_both_agents() -> None:
    env = ModularMultiAgentTaskEnv(DummyMultiAgentConfig(max_episode_steps=50))
    (_, _, terminated, truncated, info), _ = _diverge(env)
    assert terminated == {"agent_0": True, "agent_1": True}
    assert truncated == {"agent_0": False, "agent_1": False}
    assert info["mj_unstable"] is True
    env.close()


def test_a_diverged_step_ends_the_episode_for_both_agents_without_a_win() -> None:
    env = ModularMultiAgentTaskEnv(_TagAtOriginConfig())
    (_, rewards, terminated, truncated, info), before = _diverge(env)
    assert np.allclose(env.data.qpos, 0.0)  # the auto-reset state, agents together
    assert terminated == {"agent_0": True, "agent_1": True}
    assert truncated == {"agent_0": False, "agent_1": False}
    assert max(rewards.values()) <= 0.0
    assert info["tagged"] is False
    assert info["mj_unstable"] is True
    assert [i["mj_unstable"] for i in before] == [False, False]
    env.close()


def test_the_divergence_check_can_be_switched_off() -> None:
    env = ModularMultiAgentTaskEnv(_TagAtOriginConfig())
    env.mj_instability_termination = False
    (_, rewards, terminated, _, info), _ = _diverge(env)
    assert info["tagged"] is True and info.get("mj_unstable") is False
    assert rewards["agent_0"] == 100.0 and all(terminated.values())
    env.close()


def test_divergence_on_final_step_voids_evade_timeout_score() -> None:
    from myosuite.envs.myo.tasks.challenge.chase_tag_vs.chase_tag_vs_task_config import (  # noqa: PLC0415
        ChaseTagVsTaskConfig,
    )

    cfg = ChaseTagVsTaskConfig(
        task_choice="EVADE", maxTime=0.03, ctrl_dt=0.01, agent_separation_m=2.0
    )
    env = ModularMultiAgentTaskEnv(cfg)
    try:
        hold = {a: np.zeros(env.action_space[a].shape, np.float32) for a in env._agents}

        env.reset(seed=0)
        for _ in range(3):
            _, _, terminated, truncated, clean_info = env.step(hold)
        assert clean_info["mj_unstable"] is False
        assert clean_info["score"] == pytest.approx(1.0)
        assert truncated == {"agent_0": True, "agent_1": True}

        env.reset(seed=0)
        for _ in range(2):
            _, _, terminated, _, _ = env.step(hold)
            assert not any(terminated.values())
        env.data.qvel[0] = np.nan
        _, rewards, terminated, truncated, info = env.step(hold)
        assert env._step_count == env.max_episode_steps == 3
        assert info["mj_unstable"] is True
        assert info["tagged"] is False
        assert info["chaser_fell"] is False
        assert info["score"] == 0.0
        assert max(rewards.values()) <= 0.0
        assert terminated == {"agent_0": True, "agent_1": True}
        assert truncated == {"agent_0": False, "agent_1": False}
    finally:
        env.close()
