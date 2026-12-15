# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Parametrised smoke suite for leg and full-body envs on ``myo_sim`` 0.3."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest

from myosuite import make_env
from myosuite.envs.tasks.fullbody.waypoint.env import DEFAULT_MODEL_RECIPE
from myosuite.envs.tasks.games.chasetag.chase_tag_vs.chase_tag_vs_task_config import (
    ChaseTagVsFullbodySteeredTaskConfig,
)
from myosuite.envs.tasks.mimic.tracking.models import DEFAULT_MODEL, compiled_scene
from myosuite.envs.tasks.mimic.tracking.motion import write_synthetic_clip
from myosuite.physics.compliant_plant import has_compliant_tendons

pytestmark = pytest.mark.tier2

_SMOKE_STEPS = int(os.environ.get("MYOSUITE_SMOKE_STEPS", "1000"))
_MAX_PENETRATION_M = 0.05


def _has_myo_sim_03() -> bool:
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


def _sample_action(env: Any, rng: np.random.Generator) -> Any:
    space = env.action_space
    if hasattr(space, "spaces"):
        return {
            k: rng.uniform(sp.low, sp.high).astype(sp.dtype)
            for k, sp in space.spaces.items()
        }
    low = np.where(np.isfinite(space.low), space.low, -1.0)
    high = np.where(np.isfinite(space.high), space.high, 1.0)
    return rng.uniform(low, high).astype(space.dtype)


def _is_finite(val: Any) -> bool:
    if isinstance(val, dict):
        return all(bool(np.all(np.isfinite(np.asarray(v)))) for v in val.values())
    return bool(np.all(np.isfinite(np.asarray(val))))


def _is_done(term: Any, trunc: Any) -> bool:
    if isinstance(term, dict):
        return any(bool(v) for v in term.values()) or any(
            bool(v) for v in trunc.values()
        )
    return bool(term) or bool(trunc)


# Leg and full-body envs covered on myo_sim 0.3 (hand, arm, torso, reduced
# elbow/finger, and v0-pinned challenge envs are tracked separately).
_SMOKE_CASES = [
    pytest.param("myoLegWalk-v0", True, {}, id="myoLegWalk-v0"),
    pytest.param("myoSarcLegWalk-v0", True, {}, id="myoSarcLegWalk-v0"),
    pytest.param("myoFatiLegWalk-v0", True, {}, id="myoFatiLegWalk-v0"),
    pytest.param("myoLegStandRandom-v0", True, {}, id="myoLegStandRandom-v0"),
    pytest.param("myoSarcLegStandRandom-v0", True, {}, id="myoSarcLegStandRandom-v0"),
    pytest.param("myoFatiLegStandRandom-v0", True, {}, id="myoFatiLegStandRandom-v0"),
    pytest.param("myoLegHillyTerrainWalk-v0", True, {}, id="myoLegHillyTerrainWalk-v0"),
    pytest.param("myoLegRoughTerrainWalk-v0", True, {}, id="myoLegRoughTerrainWalk-v0"),
    pytest.param("myoLegStairTerrainWalk-v0", True, {}, id="myoLegStairTerrainWalk-v0"),
    pytest.param(
        "myoLegDirectionalForward-v0", True, {}, id="myoLegDirectionalForward-v0"
    ),
    pytest.param(
        "myoLegDirectionalBackward-v0", True, {}, id="myoLegDirectionalBackward-v0"
    ),
    pytest.param(
        "myoLegDirectionalRandom-v0", True, {}, id="myoLegDirectionalRandom-v0"
    ),
    pytest.param(
        "myoFullBodyDirectional-v0", False, {}, id="myoFullBodyDirectional-v0"
    ),
    pytest.param(
        "myoFullBodyWaypoint-v0",
        DEFAULT_MODEL_RECIPE == "myofullbody_locomotion",
        {},
        id="myoFullBodyWaypoint-v0",
    ),
    pytest.param(
        "myoChallengeChaseTagFBP2-v0", True, {}, id="myoChallengeChaseTagFBP2-v0"
    ),
    pytest.param(
        "myoSarcChallengeChaseTagFBP2-v0",
        True,
        {},
        id="myoSarcChallengeChaseTagFBP2-v0",
    ),
    pytest.param(
        "myoFatiChallengeChaseTagFBP2-v0",
        True,
        {},
        id="myoFatiChallengeChaseTagFBP2-v0",
    ),
    pytest.param(
        "myoChallengeChaseTagFBVs-v0",
        True,
        {
            "task_config": ChaseTagVsFullbodySteeredTaskConfig(
                w_gait_jpos=0.0, w_gait_jvel=0.0, w_steering=0.0
            )
        },
        id="myoChallengeChaseTagFBVs-v0",
    ),
]


@pytest.mark.skipif(not _has_myo_sim_03(), reason="Requires myo_sim >= 0.3.0")
@pytest.mark.parametrize("env_id,expect_compliant,kwargs", _SMOKE_CASES)
def test_leg_and_fullbody_env_smoke_03(
    env_id: str, expect_compliant: bool, kwargs: dict[str, Any]
) -> None:
    """Build, reset, and run random steps on ``myo_sim`` 0.3 without NaN or warnings."""
    env = make_env(env_id, **kwargs)
    try:
        u = env.unwrapped
        model, data = u.model, u.data
        assert has_compliant_tendons(model) is expect_compliant

        obs, _ = env.reset(seed=0)
        assert _is_finite(obs)

        rng = np.random.default_rng(0)
        min_dist = 0.0
        t0 = time.perf_counter()
        for step_i in range(_SMOKE_STEPS):
            obs, rwd, term, trunc, _ = env.step(_sample_action(env, rng))
            assert _is_finite(obs), f"{env_id}: non-finite obs at step {step_i}"
            assert _is_finite(rwd), f"{env_id}: non-finite reward at step {step_i}"
            assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
            if data.ncon > 0:
                min_dist = min(min_dist, float(np.min(data.contact.dist[: data.ncon])))
            for wi in range(mujoco.mjtWarning.mjNWARNING):
                assert (
                    data.warning[wi].number == 0
                ), f"{env_id}: MuJoCo warning {mujoco.mjtWarning(wi).name} at step {step_i}"
            if _is_done(term, trunc):
                obs, _ = env.reset(seed=step_i + 1)
                assert _is_finite(obs)
        ms_per_step = 1e3 * (time.perf_counter() - t0) / max(_SMOKE_STEPS, 1)
        # myoLegStandRandom-v0 randomizes root qpos by +-0.2 m on reset (up to ~75 mm initial floor contact).
        max_pen = 0.08 if "StandRandom" in env_id else _MAX_PENETRATION_M
        assert (
            min_dist > -max_pen
        ), f"{env_id}: deep penetration {min_dist * 1e3:.1f} mm"
        assert ms_per_step > 0.0
    finally:
        env.close()


def test_fullbody_defaults_follow_available_models() -> None:
    """Prefer the standard body when the provider ships both models."""
    from importlib.util import find_spec

    from myosuite.core.model_builder import list_recipes

    recipes = list_recipes()
    use_locomotion = (
        "myofullbody_v1" not in recipes and "myofullbody_locomotion" in recipes
    )
    assert DEFAULT_MODEL == (
        "myofullbody_locomotion" if use_locomotion else "myofullbody"
    )
    if use_locomotion and find_spec("musclemimic_models") is None:
        assert DEFAULT_MODEL_RECIPE == "myofullbody_locomotion"
    else:
        assert DEFAULT_MODEL_RECIPE == "musclemimic_fullbody"


@pytest.mark.skipif(
    not (_has_myo_sim_03() and _has_mjlab()),
    reason="Requires composed models and mjlab",
)
def test_fullbody_defaults_register_both_twins() -> None:
    """A missing standard model must not discard either supported twin."""
    from mjlab.tasks.registry import list_tasks

    assert {"myoFullBodyWaypoint-v0", "myoMimic-v0"} <= set(list_tasks())


@pytest.mark.skipif(not _has_myo_sim_03(), reason="Requires myo_sim >= 0.3.0")
def test_mimic_env_smoke_03(tmp_path: Path) -> None:
    """Track a synthetic clip on the registered default body."""
    clip_path = tmp_path / "synthetic_clip.npz"
    write_synthetic_clip(
        clip_path,
        compiled_scene(DEFAULT_MODEL),
        seconds=1.0,
        speed=0.5,
        amp=0.1,
        seed=0,
    )
    env = make_env(
        "myoMimic-v0",
        overrides={"motion.clips": str(clip_path), "reset.mode": "start"},
        seed=0,
    )
    try:
        assert env.unwrapped.model_name == DEFAULT_MODEL
        assert has_compliant_tendons(env.unwrapped.model)
        obs, _ = env.reset(seed=0)
        assert _is_finite(obs)
        rng = np.random.default_rng(0)
        for step_i in range(min(_SMOKE_STEPS, 200)):
            obs, rwd, term, trunc, _ = env.step(_sample_action(env, rng))
            assert _is_finite(obs) and _is_finite(rwd)
            data = env.unwrapped.data
            assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
            if _is_done(term, trunc):
                env.reset(seed=step_i + 1)
    finally:
        env.close()


@pytest.mark.skipif(not _has_myo_sim_03(), reason="Requires myo_sim >= 0.3.0")
@pytest.mark.parametrize(
    "base_id,sarc_id",
    [
        ("myoLegWalk-v0", "myoSarcLegWalk-v0"),
        ("myoLegStandRandom-v0", "myoSarcLegStandRandom-v0"),
        ("myoChallengeChaseTagFBP2-v0", "myoSarcChallengeChaseTagFBP2-v0"),
    ],
)
def test_sarcopenia_scales_compliant_plant_f0(base_id: str, sarc_id: str) -> None:
    """``myoSarc*`` scales compliant ``actuator_user[:, 1]`` (``f0``) and stepped forces by 0.5x."""
    base = make_env(base_id)
    sarc = make_env(sarc_id)
    try:
        base.reset(seed=0)
        sarc.reset(seed=0)
        u_base, u_sarc = base.unwrapped, sarc.unwrapped
        assert has_compliant_tendons(u_base.model) and has_compliant_tendons(
            u_sarc.model
        )
        dgf = np.isin(u_base.model.actuator_user[:, 0], (1.0, 2.0))
        ratios = u_sarc.model.actuator_user[dgf, 1] / u_base.model.actuator_user[dgf, 1]
        assert float(ratios.min()) >= 0.45 and float(ratios.max()) <= 0.65
        assert float(np.median(ratios)) == pytest.approx(0.51, abs=0.05)
        full_act = np.ones(base.action_space.shape, dtype=np.float32)
        base.step(full_act)
        sarc.step(full_act)
        f_base = float(np.mean(np.abs(u_base.data.actuator_force[dgf])))
        f_sarc = float(np.mean(np.abs(u_sarc.data.actuator_force[dgf])))
        assert f_base > 0.0
        assert 0.45 <= f_sarc / f_base <= 0.65
    finally:
        base.close()
        sarc.close()


@pytest.mark.skipif(not _has_myo_sim_03(), reason="Requires myo_sim >= 0.3.0")
@pytest.mark.parametrize(
    "fati_id",
    [
        "myoFatiLegWalk-v0",
        "myoFatiLegStandRandom-v0",
        "myoFatiChallengeChaseTagFBP2-v0",
    ],
)
def test_fatigue_acts_on_compliant_plant(fati_id: str) -> None:
    """``myoFati*`` accumulates muscle fatigue on ``myo_sim`` 0.3 compliant plants."""
    env = make_env(fati_id)
    try:
        env.reset(seed=0)
        assert has_compliant_tendons(env.unwrapped.model)
        full_act = np.ones(env.action_space.shape, dtype=np.float32)
        for _ in range(25):
            _, _, term, trunc, _ = env.step(full_act)
            if term or trunc:
                break
        mf = getattr(env, "muscle_fatigue", None) or getattr(
            env.unwrapped, "muscle_fatigue", None
        )
        assert mf is not None and float(np.max(mf.MF)) > 0.0
    finally:
        env.close()


@pytest.mark.skipif(not _has_myo_sim_03(), reason="Requires myo_sim >= 0.3.0")
def test_reafferentation_muscle_names_present_on_03_bodies() -> None:
    """``EIP_r`` and ``EPL_r`` exist on ``myo_sim`` 0.3 hand/arm/fullbody models."""
    import myo_sim  # type: ignore[import-untyped]

    for body in ("myohand_r", "myoarm_r", "myofullbody"):
        model = myo_sim.load_spec(body).compile()
        names = {
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            for i in range(model.nu)
        }
        assert {"EIP_r", "EPL_r"} <= names, body


@pytest.mark.skipif(
    not (_has_myo_sim_03() and _has_mjlab()),
    reason="Requires myo_sim >= 0.3.0 and mjlab",
)
@pytest.mark.parametrize(
    "env_id",
    [
        "myoLegWalk-v0",
        "myoLegStandRandom-v0",
        "myoLegHillyTerrainWalk-v0",
        "myoLegDirectionalForward-v0",
    ],
)
def test_leg_mjlab_twin_parity_03(env_id: str) -> None:
    """CPU and ``mjlab`` twins agree on obs/action shapes and step cleanly on ``myo_sim`` 0.3."""
    import torch

    cpu = make_env(env_id)
    try:
        mj = make_env(env_id, backend="mjlab", num_envs=1, device="cpu")
    except AttributeError as exc:
        cpu.close()
        if "site_xmat" in str(exc):
            pytest.xfail(
                "upstream mjlab site_pos_w accesses removed mujoco_warp 4.1 Data.site_xmat"
            )
        raise
    try:
        c_obs, _ = cpu.reset(seed=0)
        m_obs, _ = mj.reset(seed=0)
        m_actor = m_obs["actor"] if isinstance(m_obs, dict) else m_obs
        assert m_actor.shape == (1, c_obs.shape[0])
        act = torch.zeros((1, cpu.action_space.shape[0]), dtype=torch.float32)
        m_obs2, m_rew, _, _, _ = mj.step(act)
        m_actor2 = m_obs2["actor"] if isinstance(m_obs2, dict) else m_obs2
        assert bool(torch.isfinite(m_actor2).all())
        assert bool(torch.isfinite(m_rew).all())
    finally:
        cpu.close()
        mj.close()
