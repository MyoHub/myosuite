# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""Forward shooting against independent simulations with compliant tendons."""

from __future__ import annotations

import copy
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from myosuite import make_env
from myosuite.biomechanics.computed_muscle_control import (
    ComputedMuscleControl,
    ComputedMuscleControlConfig,
    computed_muscle_control,
)
from myosuite.biomechanics.inverse_dynamics import required_qfrc
from myosuite.biomechanics.static_optimization import (
    StaticOptimizationConfig,
    StaticOptimizationError,
)
from myosuite.physics.joint_coupling import JointCouplings, project_joint_couplings
from myosuite.tests.support.elbow import elbow_model

pytestmark = pytest.mark.tier1
compliant = pytest.importorskip("myo_sim.compliant")


@pytest.fixture(scope="module")
def elbow() -> mujoco.MjModel:
    return elbow_model()


def test_tracks_simulated_reach_without_reserves(elbow: mujoco.MjModel) -> None:
    m = copy.deepcopy(elbow)
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    plant = compliant.CompliantTendons(m, install=True)
    data = mujoco.MjData(m)
    data.qpos[:] = 1.1
    data.act[:] = data.ctrl[:] = 0.16
    reference = []
    for _ in range(51):
        compliant.forward(m, data, plant)
        reference.append((data.qpos.copy(), data.qvel.copy(), data.qacc.copy()))
        delta = 0.11 * np.sin(5 * data.time)
        data.ctrl[:] = [0.16 - delta] * 3 + [0.16 + delta] * 3
        compliant.step(m, data, plant, 5)
    qpos, qvel, qacc = np.array(reference).transpose(1, 0, 2)
    assert np.ptp(qpos) > np.deg2rad(50)
    result = computed_muscle_control(
        elbow,
        qpos,
        qvel,
        qacc,
        5 * m.opt.timestep,
        config=ComputedMuscleControlConfig(apply_reserves=False),
    )
    assert np.all(result.optimization.status == "solved")
    assert np.abs(result.tracking_error).max() < np.deg2rad(0.4)
    assert np.ptp(result.activation, axis=0).max() > 0.1
    np.testing.assert_array_equal(result.optimization.reserve, 0)
    assert result.unmet_root_load is None


@pytest.mark.parametrize("pending", [False, True])
def test_replay_preserves_fibers_and_force_balance(
    elbow: mujoco.MjModel, pending: bool
) -> None:
    gains = elbow.actuator_gainprm.copy()
    bias = elbow.actuator_biasprm.copy()
    flags = elbow.opt.disableflags
    control = ComputedMuscleControl(elbow)
    data = mujoco.MjData(elbow)
    data.time = 0.35
    data.qfrc_applied[:] = 0.2
    initial = control.reset(data, np.ones(1), np.zeros(1), np.zeros(1))
    np.testing.assert_allclose(data.actuator_force, initial.actuator_force, atol=1e-9)
    assert np.any((data.act == 0) & (data.actuator_force < -0.1))

    m = copy.deepcopy(elbow)
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    plant = compliant.CompliantTendons(m, install=True)
    replay = mujoco.MjData(m)
    mujoco.mj_copyData(replay, m, data)
    replay.ctrl[:] = 0.4
    compliant.step(m, replay, plant, 3)
    if not pending:
        compliant.forward(m, replay, plant)
    mujoco.mj_copyData(data, elbow, replay)
    start = data.act.copy()
    result = control.step(
        data, data.qpos.copy(), data.qvel.copy(), np.array([25.0]), n_substeps=5
    )
    fit = result.optimization
    assert str(fit.status) == "solved"
    assert np.max(np.abs(data.act - start)) > 0.01
    replay.ctrl[:] = result.excitation
    replay.qfrc_applied += fit.reserve
    activations, forces, torques = [], [], []
    for _ in range(5):
        compliant.forward(m, replay, plant)
        activations.append(replay.act.copy())
        forces.append(replay.actuator_force.copy())
        torques.append(required_qfrc(m, replay, replay.qacc) - 0.2)
        compliant.step(m, replay, plant)
    replay.qfrc_applied[:] = 0.2
    compliant.forward(m, replay, plant)
    np.testing.assert_allclose(fit.activation, np.mean(activations, axis=0), atol=1e-10)
    np.testing.assert_allclose(fit.actuator_force, np.mean(forces, axis=0), atol=1e-9)
    np.testing.assert_allclose(fit.joint_torque, np.mean(torques, axis=0), atol=1e-9)
    assert data.time == replay.time
    for field in ("qpos", "qvel", "act", "userdata", "actuator_force", "qfrc_applied"):
        np.testing.assert_allclose(
            getattr(data, field), getattr(replay, field), atol=1e-10
        )
    np.testing.assert_array_equal(elbow.actuator_gainprm, gains)
    np.testing.assert_array_equal(elbow.actuator_biasprm, bias)
    assert elbow.opt.disableflags == flags


def test_single_step_anticipates_tendon_delay(elbow: mujoco.MjModel) -> None:
    m = copy.deepcopy(elbow)
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    plant = compliant.CompliantTendons(m, install=True)
    flexor = plant.rec.actuator[-1]
    rest = mujoco.MjData(m)
    rest.qpos[:] = 1.1
    compliant.forward(m, rest, plant)
    excited = copy.deepcopy(rest)
    excited.ctrl[flexor] = 0.9
    for data in (rest, excited):
        compliant.step(m, data, plant)
    np.testing.assert_allclose(excited.qvel, rest.qvel, atol=1e-12)
    for data in (rest, excited):
        compliant.step(m, data, plant)
    assert excited.qvel[0] > rest.qvel[0]

    control = ComputedMuscleControl(
        elbow, ComputedMuscleControlConfig(apply_reserves=False)
    )
    data = mujoco.MjData(elbow)
    data.qpos[:] = 1.1
    cap = np.zeros(m.nu)
    cap[flexor] = 1.0
    result = control.step(
        data, data.qpos.copy(), data.qvel.copy(), np.array([50.0]), max_activation=cap
    )
    assert result.excitation[flexor] > 0
    np.testing.assert_array_equal(result.excitation[cap == 0], 0)
    assert data.time == m.opt.timestep


@pytest.mark.parametrize("policy", ["raise", "nan"])
def test_unconverged_shot_leaves_state_unchanged(
    elbow: mujoco.MjModel, policy: str
) -> None:
    config = ComputedMuscleControlConfig(
        optimization=StaticOptimizationConfig(max_iter=1, on_failure=policy)
    )
    control = ComputedMuscleControl(elbow, config)
    data = mujoco.MjData(elbow)
    data.qpos[:] = 1.1
    data.act[:] = data.ctrl[:] = 0.2
    state = copy.deepcopy(data)
    args = (data, data.qpos.copy(), data.qvel.copy(), np.array([30.0]))
    if policy == "raise":
        with pytest.raises(StaticOptimizationError, match="DGF shooting"):
            control.step(*args, n_substeps=5)
    else:
        result = control.step(*args, n_substeps=5)
        assert str(result.optimization.status) != "solved"
        assert np.isnan(result.excitation).all()
        assert np.isnan(result.activation).all()
        assert np.isnan(result.optimization.actuator_force).all()
    assert data.time == state.time
    for field in ("qpos", "qvel", "act", "userdata", "ctrl"):
        np.testing.assert_array_equal(getattr(data, field), getattr(state, field))


def test_failed_equilibrium_prevents_simulation(elbow: mujoco.MjModel) -> None:
    qpos = np.ones((3, 1))
    zeros = np.zeros_like(qpos)
    config = ComputedMuscleControlConfig(
        optimization=StaticOptimizationConfig(max_iter=1, on_failure="nan")
    )
    result = computed_muscle_control(
        elbow, qpos, zeros, zeros, 5 * elbow.opt.timestep, config=config
    )
    assert np.all(result.optimization.status != "solved")
    assert np.isnan(result.qpos).all()
    assert np.isnan(result.excitation).all()
    assert result.optimization.iterations[-1] == 0


def test_standing_and_unsupported_root() -> None:
    with make_env("myoLegWalk-v0") as env:
        m = env.unwrapped.model
    q = m.key("standing").qpos.copy()
    project_joint_couplings(JointCouplings.from_model(m), q)
    q[2] -= 0.005
    v = np.zeros(m.nv)
    config = ComputedMuscleControlConfig(
        optimization=StaticOptimizationConfig(contact_forces=True, on_failure="raise")
    )
    control = ComputedMuscleControl(m, config)
    data = mujoco.MjData(control.sim_model)
    weight = -m.body_mass.sum() * m.opt.gravity
    data.qfrc_applied[:3] = 0.2 * weight
    supported = control.reset(data, q, v, v)
    np.testing.assert_allclose(supported.reserve[:6], 0, atol=1e-6)
    np.testing.assert_allclose(supported.contact_qfrc[:3], 0.8 * weight, atol=1e-6)
    replay = copy.deepcopy(data)
    step = control.step(data, q, v, v, n_substeps=5)
    model = copy.deepcopy(m)
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    plant = compliant.CompliantTendons(model, install=True)
    replay.ctrl[:] = step.excitation
    replay.qfrc_applied += step.optimization.reserve + step.optimization.contact_qfrc
    compliant.step(model, replay, plant, 5)
    replay.qfrc_applied[:] = data.qfrc_applied
    compliant.forward(model, replay, plant)
    for field in ("qpos", "qvel", "act", "userdata", "actuator_force"):
        np.testing.assert_allclose(
            getattr(data, field), getattr(replay, field), rtol=0, atol=1e-9
        )
    np.testing.assert_allclose(
        step.optimization.contact_qfrc[:3], 0.8 * weight, atol=1e-6
    )
    np.testing.assert_allclose(step.unmet_root_load, 0, atol=1e-6)
    np.testing.assert_allclose(data.qfrc_applied[:3], 0.2 * weight, atol=1e-6)
    q[2] += 0.15
    suspended = control.reset(data, q, v, v)
    np.testing.assert_array_equal(suspended.contact_qfrc, 0)
    np.testing.assert_allclose(suspended.reserve[:3], 0.8 * weight, atol=1e-6)
    airborne = computed_muscle_control(
        m,
        np.tile(q, (2, 1)),
        np.tile(v, (2, 1)),
        np.tile(v, (2, 1)),
        m.opt.timestep,
        external_qfrc=np.tile(data.qfrc_applied, (2, 1)),
        config=replace(config, apply_reserves=False),
    )
    np.testing.assert_array_equal(airborne.optimization.reserve, 0)
    assert airborne.unmet_root_load.shape == (1, 1, 6)
    np.testing.assert_allclose(
        airborne.unmet_root_load[0, 0], suspended.reserve[:6], atol=1e-6
    )


def test_fixed_base_with_contact_estimation(elbow: mujoco.MjModel) -> None:
    config = ComputedMuscleControlConfig(
        optimization=StaticOptimizationConfig(contact_forces=True, on_failure="nan")
    )
    control = ComputedMuscleControl(elbow, config)
    data = mujoco.MjData(control.sim_model)
    data.act[:] = data.ctrl[:] = 0.2
    data.qpos[:] = 1e-5
    mujoco.mj_forward(control.sim_model, data)
    step = control.step(
        data, data.qpos.copy(), data.qvel.copy(), np.zeros(elbow.nv), n_substeps=5
    )
    assert step.optimization.status == "solved"
    assert step.unmet_root_load is None
    np.testing.assert_allclose(data.time, 5 * elbow.opt.timestep)
    np.testing.assert_allclose(step.qvel, 0, atol=1e-9)
