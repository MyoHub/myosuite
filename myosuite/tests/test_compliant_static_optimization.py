# Copyright (c) MyoSuite Authors. All rights reserved.
"""Independent equilibrium and inverse dynamics checks."""

import copy

import mujoco
import numpy as np
import pytest

from myosuite import make_env
from myosuite.biomechanics.static_optimization import (
    StaticOptimizationConfig,
    StaticOptimizationWarning,
    StaticOptimizer,
)
from myosuite.physics.joint_coupling import JointCouplings, project_joint_couplings

pytestmark = pytest.mark.tier2
pytest.importorskip("osqp")
compliant = pytest.importorskip("myo_sim.compliant")
elbow = pytest.importorskip("myo_sim.build.elbow")


@pytest.mark.parametrize("exo", [False, True])
def test_elbow_equilibrium_balance(exo: bool) -> None:
    """Replay the estimated activations with the provider's installed plant."""
    model = elbow.build_elbow_spec(exo=exo).compile()
    original = copy.deepcopy(model)
    so = StaticOptimizer(model, StaticOptimizationConfig(on_failure="raise"))
    data = mujoco.MjData(original)
    plant = compliant.CompliantTendons(original, backend="numpy", use_cstep=False)
    stateful = original.actuator_actadr >= 0
    for angle, velocity, load in [(1.2, 0.0, 9.0), (0.7, -0.2, -10.0), (1.2, 0.0, 9.0)]:
        data.qpos[:] = angle
        data.qvel[:] = velocity
        result = so.solve(
            data.qpos, data.qvel, np.zeros(1), external_qfrc=np.array([load])
        )
        data.act[original.actuator_actadr[stateful]] = result.activation[stateful]
        data.ctrl[~stateful] = result.activation[~stateful]
        mujoco.mj_fwdPosition(original, data)
        plant.equilibrate(original, data)
        compliant.forward(original, data, plant)
        assert result.status == "solved"
        np.testing.assert_allclose(
            result.actuator_force, data.actuator_force, atol=1e-7
        )
        np.testing.assert_allclose(
            data.qfrc_bias - data.qfrc_passive - load,
            data.qfrc_actuator + result.reserve + result.constraint_force,
            rtol=0,
            atol=1e-6,
        )
        assert np.max(np.abs(result.reserve)) < 0.05
    np.testing.assert_array_equal(model.actuator_gainprm, so.model.actuator_gainprm)
    np.testing.assert_array_equal(model.actuator_biasprm, so.model.actuator_biasprm)


def test_fixed_activations_use_nonlinear_equilibrium() -> None:
    """All six actuators are fixed at intermediate levels."""
    m = elbow.build_elbow_spec().compile()
    so = StaticOptimizer(m, StaticOptimizationConfig(on_failure="raise"))
    data = mujoco.MjData(m)
    plant = compliant.CompliantTendons(m, backend="numpy", use_cstep=False)
    data.qpos[:] = 1.0
    forces = []
    for activation in (0.0, 1.0, 0.4):
        data.act[:] = activation
        mujoco.mj_fwdPosition(m, data)
        plant.equilibrate(m, data)
        compliant.forward(m, data, plant)
        forces.append(data.actuator_force.copy())
    assert np.max(np.abs(forces[2] - 0.6 * forces[0] - 0.4 * forces[1])) > 1.0
    fixed = np.full(m.nu, 0.4)
    result = so.solve(
        data.qpos, data.qvel, np.zeros(m.nv), min_activation=fixed, max_activation=fixed
    )
    np.testing.assert_allclose(result.activation, fixed, atol=1e-8)
    np.testing.assert_allclose(result.actuator_force, forces[2], atol=1e-7)
    np.testing.assert_allclose(
        result.reserve + data.qfrc_actuator, result.joint_torque, atol=1e-6
    )


def test_equilibrium_failure_preserves_diagnostics() -> None:
    """An exhausted budget cannot publish an optimal activation."""
    m = elbow.build_elbow_spec().compile()
    solver = StaticOptimizer(m, StaticOptimizationConfig(max_iter=1, on_failure="nan"))
    result = solver.solve(m.qpos0, np.zeros(m.nv), np.ones(m.nv))
    assert result.status != "solved"
    assert result.iterations == 1
    assert np.isnan(result.activation).all()
    assert np.isnan(result.actuator_force).all()
    assert np.isfinite(result.joint_torque).all()
    assert np.isfinite(result.primal_residual)


def test_unfinished_linearization_reports_the_physical_residual() -> None:
    """The first QP can be nearly feasible while the nonlinear torque is wrong."""
    m = elbow.build_elbow_spec().compile()
    solver = StaticOptimizer(m, StaticOptimizationConfig(max_iter=40, tolerance=1e-6))
    qpos = np.array([1.2])
    with pytest.warns(StaticOptimizationWarning):
        result = solver.solve(
            qpos, np.zeros(1), np.zeros(1), external_qfrc=np.array([9.0])
        )

    plant = compliant.CompliantTendons(m, backend="numpy", use_cstep=False)
    data = mujoco.MjData(m)
    data.qpos[:] = qpos
    data.act[:] = result.activation
    mujoco.mj_fwdPosition(m, data)
    plant.equilibrate(m, data)
    compliant.forward(m, data, plant)
    error = (
        result.joint_torque
        - data.qfrc_actuator
        - result.reserve
        - result.constraint_force
    )
    assert result.status not in ("solved", "solved inaccurate")
    assert result.primal_residual >= np.max(np.abs(error)) - 1e-8


def test_equilibrium_iterations_share_one_frame_budget() -> None:
    m = elbow.build_elbow_spec().compile()
    config = StaticOptimizationConfig(max_iter=180, tolerance=1e-6, on_failure="nan")
    solver = StaticOptimizer(m, config)
    for load in (9.0, -9.0, 9.0):
        result = solver.solve(
            np.array([1.2]), np.zeros(1), np.zeros(1), external_qfrc=np.array([load])
        )
        assert 0 < result.iterations <= config.max_iter


@pytest.mark.parametrize("seed, contacts", [(25, False), (29, True)])
def test_floating_root_preserves_full_force_balance(seed: int, contacts: bool) -> None:
    """The first frame of each clip exhausted the equilibrium iteration budget."""
    with make_env("myoLegWalk-v0") as env:
        model = env.unwrapped.model
        solver = StaticOptimizer(
            model, StaticOptimizationConfig(contact_forces=contacts, on_failure="raise")
        )
        rng = np.random.default_rng(seed)
        hinges = model.jnt_qposadr[model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE]
        qpos = np.tile(model.key_qpos[0], (5, 1))
        qpos[:, hinges] += rng.normal(0, 0.05, (5, len(hinges)))
        project_joint_couplings(JointCouplings.from_model(model), qpos)
        qvel = rng.normal(0, 0.3, (5, model.nv))
        qacc = rng.normal(0, 1.0, (5, model.nv))
        for q, v, a in zip(qpos, qvel, qacc, strict=True):
            result = solver.solve(q, v, a, balance_root=contacts)
            assert result.iterations <= solver.config.max_iter
            np.testing.assert_allclose(
                result.reserve[:6] + result.contact_qfrc[:6],
                result.joint_torque[:6],
                rtol=0,
                atol=1e-6,
            )
            np.testing.assert_allclose(
                solver.data.qfrc_actuator + result.reserve + result.constraint_force,
                result.joint_torque,
                rtol=0,
                atol=1e-6,
            )


def test_standing_contact_wrench_with_external_loads() -> None:
    """Reconstruct the root wrench independently from gravity and foot contacts."""
    with make_env("myoLegWalk-v0") as env:
        model = env.unwrapped.model
        solver = StaticOptimizer(
            model, StaticOptimizationConfig(contact_forces=True, on_failure="raise")
        )
        qpos = model.key("standing").qpos.copy()
        project_joint_couplings(JointCouplings.from_model(model), qpos)
        zero = np.zeros(model.nv)
        gap = solver.solve(qpos, zero, zero, balance_root=True)
        assert 0 < solver.data.contact.dist.min() < solver.config.contact_distance
        np.testing.assert_allclose(gap.contact_qfrc, 0, atol=1e-8)
        np.testing.assert_allclose(gap.reserve[:6], gap.joint_torque[:6], atol=1e-8)
        assert np.linalg.norm(solver.solve(qpos, zero, zero).contact_qfrc) > 0

        qpos[2] -= 0.005
        data = solver.data
        data.qpos[:] = qpos
        mujoco.mj_fwdPosition(solver.model, data)
        root = model.jnt_bodyid[0]
        origin = data.xpos[root]
        rotation = data.xmat[root].reshape(3, 3)
        mass = np.where(model.body_weldid == 0, 0.0, model.body_mass)
        gravity = -np.outer(mass, model.opt.gravity)
        weight = np.r_[
            gravity.sum(axis=0),
            rotation.T @ np.cross(data.xipos - origin, gravity).sum(axis=0),
        ]
        external = zero.copy()
        external[:6] = [2.0, -1.0, 20.0, 2.0, 0.1, -0.5]
        result = solver.solve(qpos, zero, zero, external, balance_root=True)
        actual = zero.copy()
        for i, contact in enumerate(data.contact):
            body1, body2 = model.geom_bodyid[contact.geom]
            if model.body_weldid[body1] != 0 and model.body_weldid[body2] != 0:
                continue
            wrench = np.zeros(6)
            mujoco.mj_contactForce(solver.model, data, i, wrench)
            if contact.dist > 0:
                np.testing.assert_array_equal(wrench, 0.0)
            frame = contact.frame.reshape(3, 3).T
            body, sign = (body2, 1) if model.body_weldid[body1] == 0 else (body1, -1)
            mujoco.mj_applyFT(
                solver.model,
                data,
                sign * frame @ wrench[:3],
                sign * frame @ wrench[3:],
                contact.pos,
                body,
                actual,
            )
        np.testing.assert_allclose(actual, result.contact_qfrc, rtol=0, atol=1e-6)
        np.testing.assert_allclose(actual[:6] + external[:6], weight, rtol=0, atol=1e-6)
        np.testing.assert_allclose(result.reserve[:6], 0.0, atol=1e-6)

        # The floor cannot pull down when an external lift exceeds gravity.
        external[:6] = weight
        external[2] += 100.0
        lifted = solver.solve(qpos, zero, zero, external, balance_root=True)
        np.testing.assert_allclose(lifted.contact_qfrc, 0.0, atol=1e-6)
        np.testing.assert_allclose(lifted.reserve[:6], [0, 0, -100, 0, 0, 0], atol=1e-6)


def _sphere(extra: str = "", distance: float = 0.01, dim: int = 1) -> StaticOptimizer:
    model = mujoco.MjModel.from_xml_string(f"""
        <mujoco>
          <worldbody>
            <geom type="plane" size="1 1 0.1" condim="{dim}"/>
            <body name="ball" pos="0 0 0.1">
              <freejoint name="root"/>
              <geom type="sphere" size="0.1" mass="1" condim="{dim}"/>
            </body>
          </worldbody>
          {extra}
        </mujoco>""")
    return StaticOptimizer(
        model,
        StaticOptimizationConfig(
            contact_forces=True, contact_distance=distance, on_failure="raise"
        ),
    )


@pytest.mark.parametrize("dim", [1, 3])
def test_departing_surface_carries_no_load(dim: int) -> None:
    solver = _sphere(dim=dim)
    q = solver.model.qpos0.copy()
    v = np.array([1.0, 0.0, 0.1, 0.0, 0.0, 0.0])
    a = np.zeros(6)
    leaving = solver.solve(q, v, a, balance_root=True)
    np.testing.assert_array_equal(leaving.contact_qfrc, 0)
    np.testing.assert_allclose(leaving.reserve[2], 9.81)
    v[2] = -0.1
    approaching = solver.solve(q, v, a, balance_root=True)
    np.testing.assert_allclose(approaching.contact_qfrc[2], 9.81, atol=1e-7)


@pytest.mark.parametrize("distance", [-0.01, np.nan, np.inf])
def test_invalid_contact_distance(distance: float) -> None:
    with pytest.raises(ValueError, match="contact_distance"):
        _sphere(distance=distance)


@pytest.mark.parametrize("balance", [False, True])
def test_zero_contact_distance(balance: bool) -> None:
    solver = _sphere(distance=0.0)
    q, zero = solver.model.qpos0.copy(), np.zeros(6)
    touching = solver.solve(q, zero, zero, balance_root=balance)
    assert touching.contact_qfrc[2] > 0
    q[2] -= 0.001
    result = solver.solve(q, zero, zero, balance_root=balance)
    assert result.contact_qfrc[2] > 0
    np.testing.assert_allclose(
        result.reserve + result.contact_qfrc, result.joint_torque, atol=1e-7
    )
    q[2] += 0.002
    separated = solver.solve(q, zero, zero, balance_root=balance)
    np.testing.assert_array_equal(separated.contact_qfrc, 0)


def test_single_normal_supports_only_vertical_load() -> None:
    solver = _sphere()
    qpos, zero = solver.model.qpos0.copy(), np.zeros(6)
    load = np.array([2.0, 3.0, 4.0, 0.1, 0.2, 0.3])
    result = solver.solve(qpos, zero, zero, load, balance_root=True)
    np.testing.assert_allclose(result.contact_qfrc, [0, 0, 5.81, 0, 0, 0], atol=1e-8)
    np.testing.assert_allclose(result.reserve, [-2, -3, 0, -0.1, -0.2, -0.3], atol=1e-8)
    qpos[2] += 1.0
    airborne = solver.solve(qpos, zero, zero, load, balance_root=True)
    np.testing.assert_allclose(airborne.contact_qfrc, 0, atol=1e-8)
    np.testing.assert_allclose(airborne.reserve, airborne.joint_torque, atol=1e-8)


@pytest.mark.parametrize(
    "extra",
    [
        '<actuator><motor joint="root"/></actuator>',
        '<equality><weld body1="ball"/></equality>',
    ],
)
def test_root_projection_rejects_other_root_forces(extra: str) -> None:
    solver = _sphere(extra)
    zero = np.zeros(6)
    with pytest.raises(ValueError, match="zero actuator and equality forces"):
        solver.solve(solver.model.qpos0, zero, zero, balance_root=True)
