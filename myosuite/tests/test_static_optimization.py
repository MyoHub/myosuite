# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""Static optimization against MuJoCo's own actuator forces and closed-form optima."""

from __future__ import annotations

import copy
import subprocess
import sys
import warnings
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from myosuite import make_env
from myosuite.core.model_builder import build_from_recipe
from myosuite.core.muscle_conditions import _peak_force
from myosuite.envs.myo.myoedits import edit_fn_arm_reaching
from myosuite.physics.joint_coupling import JointCouplings, project_joint_couplings
from myosuite.biomechanics.static_optimization import (
    StaticOptimizationConfig,
    StaticOptimizer,
    static_optimization,
)

pytestmark = pytest.mark.tier1
_SOLVERS = ("piqp", "daqp")


@pytest.mark.parametrize("solver", _SOLVERS)
@pytest.mark.parametrize("contacts", [False, True])
@pytest.mark.parametrize(
    "env_id", ["myoHandPoseRandom-v0", "myoLegWalk-v0", "myoFullBodyWaypoint-v0"]
)
def test_frames_meet_the_optimality_conditions(
    env_id: str, contacts: bool, solver: str
) -> None:
    """The conditions that make a frame the unique optimum, from MuJoCo's own forces."""
    env = make_env(env_id)
    model = env.unwrapped.model
    env.close()
    rng = np.random.default_rng(0)
    couplings = JointCouplings.from_model(model)
    qpos = (model.key_qpos[0] if model.nkey else model.qpos0).copy()
    qpos[model.jnt_qposadr[model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE]] += 0.05
    project_joint_couplings(couplings, qpos)
    # A config resolved for the default solver also suits the other one.
    config = StaticOptimizer(
        model, StaticOptimizationConfig(contact_forces=contacts)
    ).config
    optimizer = StaticOptimizer(model, replace(config, solver=solver))
    reserve_force = np.asarray(optimizer.config.reserve_optimal_force)
    penalised = np.ones(model.nv, dtype=bool)
    if not contacts:
        for j in np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE):
            penalised[model.jnt_dofadr[j] : model.jnt_dofadr[j] + 6] = False
    # At rest most muscles are free; under the heavy load many saturate.
    for load, atol in ((1.0, 1e-5), (20.0, 1e-3)):
        qvel = rng.normal(0, 0.3, model.nv)
        project_joint_couplings(couplings, qpos, qvel)
        frame = optimizer.solve(qpos, qvel, load * rng.normal(0, 1.0, model.nv))
        assert frame.status == "solved"
        # Torque of each muscle per unit activation.
        base = _qfrc_actuator(model, qpos, qvel, np.zeros(model.na))
        unit = np.array(
            [_qfrc_actuator(model, qpos, qvel, e) - base for e in np.eye(model.na)]
        )
        balance = (
            base + frame.activation @ unit + frame.reserve + frame.constraint_force
        )
        np.testing.assert_allclose(balance, frame.joint_torque, atol=1e-6)
        # Reserves give the multipliers; activations are their clipped torques.
        multiplier = np.zeros(model.nv)
        multiplier[penalised] = (2 * frame.reserve / reserve_force**2)[penalised]
        np.testing.assert_allclose(
            frame.activation,
            np.clip(unit @ multiplier / 2, 0.0, 1.0),
            atol=atol if solver == "piqp" else 1e-8,
        )
        # Free coupling forces: the multipliers do no work along the couplings.
        slope = np.zeros((len(couplings.dep_dof), model.nv))
        rows = np.arange(len(slope))
        slope[rows, couplings.dep_dof] = 1.0
        nudged = np.tile(qpos, (2, 1))
        for r, master in enumerate(couplings.master_qpos):
            nudged[:, master] = qpos[master] + np.array([1e-6, -1e-6])
            project_joint_couplings(couplings, nudged)
            step = nudged[0] - nudged[1]
            slope[r, couplings.master_dof[r]] -= step[couplings.dep_qpos[r]] / 2e-6
            nudged[:] = qpos
        work = slope @ multiplier
        assert np.abs(work).max(initial=0.0) <= 1e-5 * (1 + np.abs(multiplier).max())


def test_native_solver_diagnostics_are_returned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = make_env("myoElbowPose1D6MRandom-v0")
    try:
        optimizer = StaticOptimizer(env.unwrapped.model)
        qpos, zero = np.array([1.0]), np.zeros(1)
        native = []
        solve_qp = optimizer._solve_qp

        def capture(*args):
            native.append(solve_qp(*args))
            return native[-1]

        monkeypatch.setattr(optimizer, "_solve_qp", capture)
        result = optimizer.solve(qpos, zero, zero)
        _, status, info = native[0]
        assert result.iterations == info.iter > 0
        assert result.primal_residual == info.primal_res
        assert result.dual_residual == info.dual_res
        assert result.status == status == "solved"
        clip = static_optimization(
            env.unwrapped.model,
            np.tile(qpos, (2, 1)),
            np.zeros((2, 1)),
            np.zeros((2, 1)),
        )
        assert clip.iterations.shape == clip.primal_residual.shape == (2,)
    finally:
        env.close()


def test_daqp_agrees_with_piqp_and_starts_from_the_last_frame(arm_motion) -> None:
    model, rec = arm_motion
    clip, config = (rec["qpos"], rec["qvel"], rec["qacc"]), StaticOptimizationConfig()
    reference = static_optimization(model, *clip, config=config)
    config = replace(config, solver="daqp")
    result = static_optimization(model, *clip, config=config)
    assert (result.status == "solved").all()
    for name in ("activation", "reserve", "constraint_force"):
        np.testing.assert_allclose(
            getattr(result, name), getattr(reference, name), atol=1e-4, err_msg=name
        )
    assert result.primal_residual.max() < 1e-9 and result.dual_residual.max() < 1e-9
    alone = [StaticOptimizer(model, config).solve(*s).iterations for s in zip(*clip)]
    assert result.iterations.sum() < 0.5 * np.sum(alone)


def test_daqp_is_imported_only_when_it_is_selected() -> None:
    code = """
import sys
import mujoco
from myosuite.biomechanics.static_optimization import StaticOptimizationConfig, StaticOptimizer

model = mujoco.MjModel.from_xml_string("<mujoco/>")
StaticOptimizer(model)
assert "daqp" not in sys.modules
StaticOptimizer(model, StaticOptimizationConfig(solver="daqp"))
assert "daqp" in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_daqp_frames_do_not_depend_on_earlier_ones() -> None:
    env = make_env("myoLegWalk-v0")
    model = env.unwrapped.model
    env.close()
    config = StaticOptimizationConfig(solver="daqp", contact_forces=True)
    kept, rng, pushes = StaticOptimizer(model, config), np.random.default_rng(0), []
    for lift in (0.0, 0.3, 0.0, 0.0):  # the number of contacts changes
        qpos = model.key_qpos[0].copy()
        qpos[2] += lift
        state = qpos, rng.normal(0, 0.3, model.nv), rng.normal(0, 5.0, model.nv)
        frame, new = kept.solve(*state), StaticOptimizer(model, config).solve(*state)
        assert frame.status == new.status == "solved"
        np.testing.assert_allclose(frame.activation, new.activation, atol=1e-8)
        np.testing.assert_allclose(frame.contact_force, new.contact_force, atol=1e-5)
        pushes.append(np.abs(frame.contact_force).max() > 0)
    assert pushes == [True, False, True, True]


def test_daqp_accepts_redundant_couplings() -> None:
    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody><body>
          <joint name="a"/><geom size="0.1" pos="0.2 0 0"/>
          <body pos="0.4 0 0"><joint name="b"/><geom size="0.1" pos="0.2 0 0"/></body>
        </body></worldbody>
        <equality>
          <joint joint1="a" joint2="b"/><joint joint1="a" joint2="b"/>
        </equality>
        <actuator><motor joint="a" ctrlrange="-1 1" ctrllimited="true"/></actuator>
        </mujoco>""")
    state = np.zeros(2), np.zeros(2), np.array([0.3, -0.2])
    piqp_frame, daqp_frame = (
        StaticOptimizer(model, StaticOptimizationConfig(solver=solver)).solve(*state)
        for solver in _SOLVERS
    )
    assert daqp_frame.status == "solved" and daqp_frame.activation[0] != 0.0
    for name in ("activation", "reserve", "constraint_force"):
        np.testing.assert_allclose(
            getattr(daqp_frame, name), getattr(piqp_frame, name), atol=1e-6
        )


@pytest.mark.parametrize("solver", _SOLVERS)
def test_a_missing_frame_is_flagged_alone(arm_motion, solver: str) -> None:
    model, rec = arm_motion
    qpos, *rest = (rec[k][:4].copy() for k in ("qpos", "qvel", "qacc"))
    config = StaticOptimizationConfig(solver=solver, on_failure="nan")
    whole = static_optimization(model, qpos, *rest, config=config)
    qpos[1] = np.nan
    gap = static_optimization(model, qpos, *rest, config=config)
    assert (gap.status == "solved").tolist() == [True, False, True, True]
    assert np.isnan(gap.activation[1]).all()
    np.testing.assert_allclose(
        gap.activation[[0, 2, 3]], whole.activation[[0, 2, 3]], atol=1e-8
    )


@pytest.mark.parametrize("reserve_weight", [None, 2.0, 0.1, 0.0])
def test_daqp_agrees_with_piqp_for_every_reserve_weight(reserve_weight) -> None:
    env = make_env("myoElbowPose1D6MRandom-v0")
    model = env.unwrapped.model
    env.close()
    piqp_so, daqp_so = (
        StaticOptimizer(
            model, StaticOptimizationConfig(solver=s, reserve_weight=reserve_weight)
        )
        for s in _SOLVERS
    )
    rng = np.random.default_rng(0)
    for _ in range(5):  # one optimizer, so later frames update the cached problem
        state = rng.uniform(*model.jnt_range.T), rng.normal(size=1), rng.normal(size=1)
        frames = piqp_so.solve(*state), daqp_so.solve(*state)
        assert all(f.status == "solved" for f in frames)
        for name in ("activation", "reserve"):
            piqp_value, daqp_value = (getattr(f, name) for f in frames)
            np.testing.assert_allclose(daqp_value, piqp_value, rtol=1e-5, atol=1e-6)


def test_daqp_flags_frames_without_a_valid_solution() -> None:
    env = make_env("myoElbowPose1D6MRandom-v0")
    model = env.unwrapped.model
    env.close()
    config = StaticOptimizationConfig(
        solver="daqp", reserve_optimal_force=0.0, on_failure="nan"
    )
    optimizer = StaticOptimizer(model, config)
    state = np.array([1.0]), np.zeros(1), np.zeros(1)
    held = optimizer.solve(*state)
    assert held.status == "solved" and held.reserve == 0.0
    unsolvable = {
        "primal infeasible": {"external_qfrc": np.array([1e6])},
        "numerical error": {"max_activation": np.full(model.nu, np.nan)},
    }
    for status, change in unsolvable.items():
        frame = optimizer.solve(*state, **change)
        assert frame.status == status and np.isnan(frame.activation).all()
        after = optimizer.solve(*state)  # and leaves no trace
        np.testing.assert_allclose(after.activation, held.activation, atol=1e-10)
    assert optimizer.solve(*state, np.array([np.nan])).status == "numerical error"

    class Wrong:
        """A solver that reports a wrong solution as optimal."""

        model = optimizer._daqp

        def __getattr__(self, name: str):
            return getattr(self.model, name)

        def solve(self):
            x, *rest = self.model.solve()
            return x + 0.01, *rest

    optimizer._daqp = Wrong()
    assert optimizer.solve(*state).status == "numerical error"


def _qfrc_actuator(model: mujoco.MjModel, qpos, qvel, activation) -> np.ndarray:
    """Generalized actuator force MuJoCo computes for these activations."""
    data = mujoco.MjData(model)
    data.qpos[:], data.qvel[:], data.act[:] = qpos, qvel, activation
    mujoco.mj_fwdPosition(model, data)
    mujoco.mj_fwdVelocity(model, data)
    mujoco.mj_fwdActuation(model, data)
    return data.qfrc_actuator.copy()


@pytest.fixture(scope="module")
def arm_motion() -> tuple[mujoco.MjModel, dict[str, np.ndarray]]:
    """myoArm driven by known activations, without contacts or limits."""
    # The myoArmReach model (50 muscles, 11 joint equalities), built directly: two
    # modules register its env id with different models, so the id is order-dependent.
    model = build_from_recipe("full_arm", edit_fn=edit_fn_arm_reaching)[0]
    sim_model = copy.deepcopy(model)
    sim_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    sim_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_LIMIT)
    data = mujoco.MjData(sim_model)
    rng = np.random.default_rng(0)
    rec = {k: [] for k in ("qpos", "qvel", "qacc", "act")}
    for _ in range(40):
        data.ctrl[:] = rng.uniform(0.0, 0.6, model.nu)
        mujoco.mj_forward(sim_model, data)
        for k in rec:
            rec[k].append(getattr(data, k).copy())
        for _ in range(5):
            mujoco.mj_step(sim_model, data)
    return model, {k: np.array(v) for k, v in rec.items()}


def test_activations_reproduce_the_inverse_dynamics(arm_motion) -> None:
    model, rec = arm_motion
    res = static_optimization(model, rec["qpos"], rec["qvel"], rec["qacc"])
    assert (res.status == "solved").all()
    assert res.activation.min() >= 0.0 and res.activation.max() <= 1.0
    for t in range(len(res.activation)):
        qfrc = _qfrc_actuator(model, rec["qpos"][t], rec["qvel"][t], res.activation[t])
        np.testing.assert_allclose(
            qfrc + res.reserve[t] + res.constraint_force[t],
            res.joint_torque[t],
            atol=1e-4,
        )
    # Coupling forces act only on coupled dofs.
    coupled = np.zeros(model.nv, dtype=bool)
    c = JointCouplings.from_model(model)
    coupled[np.r_[c.dep_dof, c.master_dof, c.locked_dof]] = True
    assert np.abs(res.constraint_force[:, ~coupled]).max() < 1e-9
    assert np.abs(res.constraint_force[:, coupled]).max() > 1e-2


def test_optimum_is_no_worse_than_the_true_activations(arm_motion) -> None:
    model, rec = arm_motion
    res = static_optimization(model, rec["qpos"], rec["qvel"], rec["qacc"])
    # The true activations are feasible without reserves; the optimum costs at most as much.
    cost = (res.activation**2).sum(axis=1) + (res.reserve**2).sum(axis=1)
    assert (cost <= (rec["act"] ** 2).sum(axis=1) + 1e-6).all()
    # Reserves trade off against activations (r = F^2 mu / 2 at the optimum): with
    # F = 1 N m they stay under 0.2 N m while joint torques reach 20 N m.
    assert np.abs(res.reserve).max() < 0.2
    assert np.abs(res.joint_torque).max() > 10


def test_elbow_meets_the_optimality_conditions() -> None:
    env = make_env("myoElbowPose1D6MRandom-v0")
    model = env.unwrapped.model
    qpos, zero = np.array([1.0]), np.zeros(1)
    so = StaticOptimizer(model)
    frame = so.solve(qpos, zero, zero)  # hold the forearm against gravity at 57 degrees
    # Torque per unit activation of each muscle, from MuJoCo's generalized forces.
    base = _qfrc_actuator(model, qpos, zero, np.zeros(model.nu))
    c = np.array(
        [
            _qfrc_actuator(model, qpos, zero, np.eye(model.nu)[i])[0] - base[0]
            for i in range(model.nu)
        ]
    )
    mu = (
        2 * frame.reserve[0] / so.config.reserve_optimal_force[0] ** 2
    )  # multiplier of the torque row
    # Stationarity: a = mu c / 2 where that lies in [0, 1], else the bound.
    np.testing.assert_allclose(
        frame.activation, np.clip(mu * c / 2, 0.0, 1.0), atol=1e-5
    )
    assert (frame.activation > 1e-3).sum() >= 2 and (frame.activation < 1e-6).sum() >= 1
    env.close()


@pytest.mark.parametrize("reserve", [None, 1.0])
def test_motor_controls_match_the_closed_form(reserve: float | None) -> None:
    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco><worldbody><body><joint name="j" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 .3 0 0" size=".02" mass="1"/></body></worldbody>
          <actuator><motor joint="j" gear="10" ctrlrange="-2 1"/></actuator></mujoco>"""
    )
    so = StaticOptimizer(model, StaticOptimizationConfig(reserve_optimal_force=reserve))
    frame = so.solve(np.zeros(1), np.zeros(1), np.zeros(1))
    tau = frame.joint_torque[0]  # weight of the rod about the hinge
    # Default reserve: 0.005 of the motor's peak torque (gear 10 at control -2).
    f = 0.1 if reserve is None else reserve
    np.testing.assert_allclose(so.config.reserve_optimal_force, [f], rtol=1e-12)
    # min u^2 + (r / f)^2 s.t. 10 u + r = tau  ->  u = 10 tau / (100 + f^2).
    np.testing.assert_allclose(frame.activation, [10 * tau / (100 + f**2)], rtol=1e-6)
    np.testing.assert_allclose(frame.reserve, [f**2 * tau / (100 + f**2)], rtol=1e-5)
    np.testing.assert_allclose(
        frame.actuator_force, frame.activation, rtol=1e-12
    )  # before the gear


@pytest.mark.parametrize("reference", [0.0, 0.5, 2.0])
@pytest.mark.parametrize("gear", [1.0, -2.0])
def test_servo_peak_torque_includes_native_bias(reference: float, gear: float) -> None:
    model = mujoco.MjModel.from_xml_string(f"""
      <mujoco><compiler angle="radian"/><option gravity="0 0 0"/>
      <worldbody><body><joint name="j" ref="{reference}"/><geom size=".1"/></body></worldbody>
      <actuator><position joint="j" kp="100" gear="{gear}" ctrlrange="1 2"/></actuator></mujoco>
    """)
    data = mujoco.MjData(model)
    endpoints = []
    for ctrl in model.actuator_ctrlrange[0]:
        data.ctrl[0] = ctrl
        mujoco.mj_forward(model, data)
        endpoints.append(data.qfrc_actuator.copy())
    expected = np.max(np.abs(endpoints), axis=0)
    optimizer = StaticOptimizer(model)
    np.testing.assert_allclose(optimizer.peak_actuator_qfrc(), expected, rtol=1e-12)
    np.testing.assert_allclose(
        optimizer.config.reserve_optimal_force,
        StaticOptimizationConfig().reserve_fraction * expected,
        rtol=1e-12,
    )


@pytest.mark.parametrize("fraction", [0.005, 0.1])
def test_servo_reserves_match_the_biased_closed_form(fraction: float) -> None:
    model = mujoco.MjModel.from_xml_string("""
      <mujoco><compiler angle="radian"/><option gravity="0 0 0"/>
      <worldbody><body><joint name="j" ref="2"/><geom size=".1"/></body></worldbody>
      <actuator><position joint="j" kp="10" ctrlrange="-1 1"/></actuator></mujoco>
    """)
    optimizer = StaticOptimizer(
        model, StaticOptimizationConfig(reserve_fraction=fraction)
    )
    frame = optimizer.solve(model.qpos0, np.zeros(1), np.zeros(1), np.array([19.0]))
    # Native force is 10 u - 20, so its peak magnitude on [-1, 1] is 30.
    # min u^2 + (r / F)^2, 10 u - 20 + r = -19 -> u=10/(100+F^2).
    reserve = fraction * 30.0
    assert frame.status == "solved"
    np.testing.assert_allclose(
        frame.activation, [10.0 / (100.0 + reserve**2)], rtol=1e-6
    )
    np.testing.assert_allclose(
        frame.reserve, [reserve**2 / (100.0 + reserve**2)], rtol=1e-5
    )
    np.testing.assert_allclose(
        frame.actuator_force + frame.reserve, frame.joint_torque, atol=1e-8
    )


def _scaled_strength(model: mujoco.MjModel, k: float) -> mujoco.MjModel:
    """*model* without gravity or joint springs, its muscles *k* times as strong."""
    m = copy.deepcopy(model)
    muscle = m.actuator_gaintype == mujoco.mjtGain.mjGAIN_MUSCLE
    force = _peak_force(m)[muscle] * k
    m.actuator_gainprm[muscle, 2] = m.actuator_biasprm[muscle, 2] = force
    m.opt.gravity[:] = 0.0
    m.jnt_stiffness[:] = 0.0
    return m


@pytest.mark.parametrize("reserve", [None, 1.0])
def test_default_reserves_follow_the_muscle_strength(reserve: float | None) -> None:
    """A 100 times weaker elbow under a 100 times smaller load: scaled reserves give
    the same activations; OpenSim's fixed 1 N m reserve takes over the load."""
    env = make_env("myoElbowPose1D6MRandom-v0")
    qpos, zero, load = np.array([1.2]), np.zeros(1), np.array([-20.0])
    config = StaticOptimizationConfig(reserve_optimal_force=reserve)
    frames, optimizers = [], []
    for k in (1.0, 0.01):
        so = StaticOptimizer(_scaled_strength(env.unwrapped.model, k), config)
        frames.append(so.solve(qpos, zero, zero, k * load))
        optimizers.append(so)
    strong, weak = frames
    np.testing.assert_allclose(weak.joint_torque, 0.01 * strong.joint_torque, rtol=1e-9)
    share = [abs(f.reserve[0] / f.joint_torque[0]) for f in frames]
    assert share[0] < 0.01  # muscles carry the strong elbow's load either way
    if reserve is None:
        # 0.005 of sum_i |moment arm_i| * peak isometric force_i at qpos0.
        model = optimizers[0].model
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        arms = np.zeros((model.nu, model.nv))
        mujoco.mju_sparse2dense(
            arms,
            data.actuator_moment,
            data.moment_rownnz,
            data.moment_rowadr,
            data.moment_colind,
        )
        peak = np.abs(arms[:, 0]) @ np.abs(model.actuator_gainprm[:, 2])
        assert (model.actuator_gainprm[:, 2] > 0).all()  # explicit forces
        np.testing.assert_allclose(
            optimizers[0].config.reserve_optimal_force, [0.005 * peak], rtol=1e-12
        )
        np.testing.assert_allclose(
            optimizers[1].config.reserve_optimal_force,
            0.01 * np.asarray(optimizers[0].config.reserve_optimal_force),
            rtol=1e-9,
        )
        np.testing.assert_allclose(weak.activation, strong.activation, atol=1e-6)
    else:
        assert share[1] > 0.5
    # The resolved settings carry the weights to another model unchanged.
    again = StaticOptimizer(env.unwrapped.model, optimizers[0].config)
    assert (
        again.config.reserve_optimal_force == optimizers[0].config.reserve_optimal_force
    )
    env.close()


def test_floating_base_residuals_carry_the_root_wrench() -> None:
    env = make_env("myoLegWalk-v0")  # free root, 80 muscles, knee couplings
    model = env.unwrapped.model
    rng = np.random.default_rng(1)
    qpos = np.tile(model.key_qpos[0] if model.nkey else model.qpos0, (5, 1))
    hinges = model.jnt_qposadr[model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE]
    qpos[:, hinges] += rng.normal(0, 0.05, (5, len(hinges)))
    project_joint_couplings(JointCouplings.from_model(model), qpos)
    qvel, qacc = rng.normal(0, 0.3, (5, model.nv)), rng.normal(0, 1.0, (5, model.nv))
    res = static_optimization(model, qpos, qvel, qacc)
    assert (res.status == "solved").all()
    root = slice(0, 6)
    # Muscles and couplings exert no net force on the free root.
    np.testing.assert_allclose(
        res.reserve[:, root], res.joint_torque[:, root], rtol=1e-6, atol=1e-6
    )
    assert (
        np.abs(res.joint_torque[:, 2]).min() > 300
    )  # body weight on the vertical residual
    assert np.abs(res.reserve[:, 6:]).max() < 0.5
    # The body weight on the root must not swamp the solver's relative tolerance: a
    # loose solve stays close (with the root residuals in the cost it is 0.2 off).
    loose = static_optimization(
        model, qpos, qvel, qacc, config=StaticOptimizationConfig(tolerance=1e-5)
    )
    assert np.abs(loose.activation - res.activation).max() < 1e-3
    env.close()


def _two_motor_arm() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(
        """
        <mujoco><worldbody><body><joint name="a" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 .3 0 0" size=".02" mass="1"/>
          <body pos=".3 0 0"><joint name="b" axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 .3 0 0" size=".02" mass="1"/>
          </body></body></worldbody>
          <actuator><motor joint="a" gear="10"/><motor joint="b" gear="10"/></actuator>
        </mujoco>"""
    )


def test_reserve_weight_per_dof_matches_the_closed_form() -> None:
    model, zero = _two_motor_arm(), np.zeros(2)
    config = StaticOptimizationConfig(
        reserve_optimal_force=2.0, reserve_weight=(0.25, 0.0)
    )
    so = StaticOptimizer(model, config)
    frame = so.solve(zero, zero, zero)
    tau = frame.joint_torque
    # min u^2 + w (r / f)^2 s.t. 10 u + r = tau  ->  u = 10 tau / (100 + f^2 / w).
    np.testing.assert_allclose(frame.activation[0], 10 * tau[0] / 116, rtol=1e-5)
    # Without a cost the reserve carries the whole load of its dof.
    np.testing.assert_allclose(frame.activation[1], 0.0, atol=1e-6)
    np.testing.assert_allclose(frame.reserve[1], tau[1], rtol=1e-5)
    # The resolved settings keep both options and reproduce the solution.
    assert so.config.reserve_optimal_force == (2.0, 2.0)
    assert so.config.reserve_weight == (0.25, 0.0)
    again = StaticOptimizer(model, so.config).solve(zero, zero, zero)
    np.testing.assert_array_equal(again.activation, frame.activation)


def test_reserve_weight_does_not_change_free_joint_residuals() -> None:
    env = make_env("myoLegWalk-v0")
    model = env.unwrapped.model
    for contact_forces, expected in ((False, 0.0), (True, 1.0)):
        so = StaticOptimizer(
            model,
            StaticOptimizationConfig(contact_forces=contact_forces, reserve_weight=0.5),
        )
        assert so.config.reserve_weight == (expected,) * 6 + (0.5,) * (model.nv - 6)
    env.close()


@pytest.mark.parametrize("weight", [-1.0, np.nan, (1.0, np.inf)])
def test_rejects_invalid_reserve_weights(weight) -> None:
    with pytest.raises(ValueError, match="reserve_weight"):
        StaticOptimizer(
            _two_motor_arm(), StaticOptimizationConfig(reserve_weight=weight)
        )


def test_streaming_equals_batch_and_is_deterministic(arm_motion) -> None:
    model, rec = arm_motion
    batch = static_optimization(
        model, rec["qpos"][:10], rec["qvel"][:10], rec["qacc"][:10]
    )
    so = StaticOptimizer(model)
    for t in range(10):
        frame = so.solve(rec["qpos"][t], rec["qvel"][t], rec["qacc"][t])
        np.testing.assert_array_equal(frame.activation, batch.activation[t])


def test_rejects_clamped_actuator_forces() -> None:
    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco><worldbody><body><joint name="j"/><geom size=".1" mass="1"/></body></worldbody>
          <actuator><motor joint="j" forcerange="-1 1"/></actuator></mujoco>"""
    )
    with pytest.raises(ValueError, match="not supported"):
        StaticOptimizer(model)


def test_config_reserve_weight_trades_off_activations(arm_motion) -> None:
    model, rec = arm_motion
    cheap = StaticOptimizationConfig(reserve_optimal_force=100.0)
    a = static_optimization(model, rec["qpos"][:5], rec["qvel"][:5], rec["qacc"][:5])
    b = static_optimization(
        model, rec["qpos"][:5], rec["qvel"][:5], rec["qacc"][:5], config=cheap
    )
    assert np.abs(b.reserve).sum() > 10 * np.abs(a.reserve).sum()
    assert (b.activation**2).sum() < (a.activation**2).sum()


def test_max_activation_bounds_one_frame() -> None:
    env = make_env("myoElbowPose1D6MRandom-v0")
    model = env.unwrapped.model
    qpos, zero, load = np.array([1.2]), np.zeros(1), np.array([-20.0])
    so = StaticOptimizer(model)
    free = so.solve(qpos, zero, zero, load)
    i = int(np.argmax(free.activation))
    cap = np.full(model.nu, np.inf)
    cap[i] = 0.5 * free.activation[i]
    bounded = so.solve(qpos, zero, zero, load, max_activation=cap)
    np.testing.assert_allclose(bounded.activation[i], cap[i], atol=1e-6)
    # Synergists take over; the joint torque to balance is unchanged.
    rest = np.arange(model.nu) != i
    assert bounded.activation[rest].sum() > free.activation[rest].sum() + 0.05
    np.testing.assert_array_equal(bounded.joint_torque, free.joint_torque)
    # Optimality with the bound: a_j = clip(mu c_j / 2, 0, cap_j) for every muscle.
    base = _qfrc_actuator(model, qpos, zero, np.zeros(model.nu))
    c = np.array(
        [
            _qfrc_actuator(model, qpos, zero, np.eye(model.nu)[j])[0] - base[0]
            for j in range(model.nu)
        ]
    )
    mu = 2 * bounded.reserve[0] / so.config.reserve_optimal_force[0] ** 2
    np.testing.assert_allclose(
        bounded.activation, np.clip(mu * c / 2, 0.0, np.minimum(cap, 1.0)), atol=1e-5
    )
    # A floor lifts an idle muscle to it; the others relax, the torque is unchanged.
    j = int(np.argmin(free.activation))
    floor = np.zeros(model.nu)
    floor[j] = 0.3
    lifted = so.solve(qpos, zero, zero, load, min_activation=floor)
    np.testing.assert_allclose(lifted.activation[j], 0.3, atol=1e-6)
    np.testing.assert_allclose(lifted.joint_torque, free.joint_torque)
    # Optimality with the floor: a_k = clip(mu c_k / 2, floor_k, 1).
    mu = 2 * lifted.reserve[0] / so.config.reserve_optimal_force[0] ** 2
    np.testing.assert_allclose(
        lifted.activation, np.clip(mu * c / 2, floor, 1.0), atol=1e-5
    )
    # A floor above the frame's cap is held at the cap.
    both = so.solve(
        qpos,
        zero,
        zero,
        load,
        max_activation=cap,
        min_activation=np.full(model.nu, 0.9),
    )
    np.testing.assert_allclose(both.activation[i], cap[i], atol=1e-6)
    # A bound below the actuator range clamps to it; the next frame is unbounded again.
    low = so.solve(qpos, zero, zero, load, max_activation=np.full(model.nu, -1.0))
    np.testing.assert_array_equal(low.activation, np.zeros(model.nu))
    np.testing.assert_allclose(
        so.solve(qpos, zero, zero, load).activation, free.activation, atol=1e-6
    )
    env.close()


def test_public_optimizer_keeps_caller_model_unchanged() -> None:
    env = make_env("myoElbowPose1D6MRandom-v0")
    try:
        model = env.unwrapped.model
        original = copy.deepcopy(model)
        optimizer = StaticOptimizer(
            model, StaticOptimizationConfig(contact_forces=True, contact_distance=0.05)
        )
        optimizer.solve(np.array([1.0]), np.zeros(1), np.zeros(1))
        assert optimizer.model is not model
        assert (optimizer.model.geom_margin >= 0.05).all()
        np.testing.assert_array_equal(model.geom_margin, original.geom_margin)
        np.testing.assert_array_equal(
            model.actuator_actearly, original.actuator_actearly
        )
        assert model.opt.jacobian == original.opt.jacobian
        assert model.opt.disableflags == original.opt.disableflags
    finally:
        env.close()


@pytest.mark.parametrize("solver", _SOLVERS)
def test_unsolved_frames_warn_once_per_clip(arm_motion, solver: str) -> None:
    """Frames that stop early (here at ``max_iter``) are flagged, not returned silently.

    Before, a 1-iteration solve returned every frame as an ordinary result and
    warned nothing, with activations up to 0.7 off the solved clip.
    """
    model, rec = arm_motion
    clip = (model, rec["qpos"][:5], rec["qvel"][:5], rec["qacc"][:5])
    config = StaticOptimizationConfig(solver=solver)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        static_optimization(*clip, config=config)
        solved = [w for w in record if "did not solve" in str(w.message)]
        assert not solved
        out = static_optimization(*clip, config=replace(config, max_iter=1))
    failed = out.status != "solved"
    flagged = [w for w in record if "did not solve" in str(w.message)]
    assert failed.any()
    assert len(flagged) == 1, [str(w.message) for w in flagged]
    assert issubclass(flagged[0].category, UserWarning)
    assert f"did not solve {failed.sum()} of 5 frames" in str(flagged[0].message)


@pytest.mark.parametrize("solver", _SOLVERS)
def test_unsolved_frames_raise_or_become_nan(arm_motion, solver: str) -> None:
    """``on_failure="raise"`` names the frame; ``"nan"`` blanks only its solution."""
    model, rec = arm_motion
    clip = (model, rec["qpos"][:5], rec["qvel"][:5], rec["qacc"][:5])
    config = StaticOptimizationConfig(solver=solver, max_iter=1, on_failure="raise")
    message = f"{solver.upper()} did not solve"
    with pytest.raises(RuntimeError, match=rf"frame \d+ of 5: {message}"):
        static_optimization(*clip, config=config)
    with pytest.raises(RuntimeError, match=message):
        StaticOptimizer(model, config).solve(
            rec["qpos"][0], rec["qvel"][0], rec["qacc"][0]
        )
    out = static_optimization(*clip, config=replace(config, on_failure="nan"))
    failed = out.status != "solved"
    assert failed.any()
    assert (
        np.isnan(out.activation[failed]).all() and np.isnan(out.reserve[failed]).all()
    )
    assert np.isfinite(out.activation[~failed]).all()
    assert np.isfinite(out.joint_torque).all()
    with pytest.raises(ValueError, match="on_failure"):
        StaticOptimizer(model, replace(config, on_failure="ignore"))
    with pytest.raises(ValueError, match="solver must be one of"):
        StaticOptimizer(model, replace(config, solver="osqp"))
