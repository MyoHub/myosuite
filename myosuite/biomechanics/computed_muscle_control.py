# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""Computed muscle control (CMC): excitations that make a forward simulation track a motion.

Every control step from ``t`` to ``t + T`` (Thelen, Anderson & Delp 2003):

1. ``qacc* = qacc_ref + kv (qvel_ref - qvel) + kp (qpos_ref - qpos)``: the errors at
   ``t`` and, as feedforward, the reference's mean acceleration over the step.
2. For MuJoCo muscles, :class:`~myosuite.biomechanics.static_optimization.StaticOptimizer`
   solves for ``qacc*``. The simulation's ``qfrc_applied`` / ``xfrc_applied`` are known
   loads; each actuator is bounded by the activations its dynamics can reach
   within the step (as OpenSim bounds excitations); velocity-dependent forces
   (force-velocity, joint damping) are taken at the velocity that delivers
   ``qacc*`` over MuJoCo's Euler steps, which matters for light, stiffly damped
   segments such as the foot and the wrist.
3. Excitations from inverting MuJoCo's own Euler activation dynamics (any
   ``dyntype``, ``tausmooth`` included). For actuators without ``actearly``, a
   second solve holds their actual pre-update mean activations fixed so the step
   still realises ``qacc*``.
4. For De Groote and Fregly muscles, each trial simulates the current activation
   and tendon state. For free roots with contact estimation, the solver first
   minimizes unmet load on touching surfaces, then minimizes equilibrium effort.
   When reserves are enabled, it uses these bounded equilibrium excitations
   and fits a constant correction by forward simulation. At a joint limit it
   can reduce excitation toward zero to recover a feasible velocity target.
   For fixed bases, unestimated support or disabled reserves, shooting fits
   terminal activation and acceleration error scaled by the simulated reserve
   response. All applied reserves are reported.
5. The simulation advances with them and, as in OpenSim, with the reserves and
   residuals applied. It has no contacts: the optimization's estimated contact
   forces (``contact_forces=True``) are applied instead, as OpenSim applies
   measured ground reactions. MuJoCo enforces the couplings and joint limits.

::

    kin = clip_kinematics(model, qpos, dt, lowpass_hz=6.0)
    config = ComputedMuscleControlConfig(
        optimization=StaticOptimizationConfig(contact_forces=True)  # standing, walking
    )
    res = computed_muscle_control(model, kin.qpos, kin.qvel, kin.qacc, kin.dt, config=config)
    res.excitation, res.activation, res.tracking_error, res.optimization.reserve
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any

import mujoco
import numpy as np

from myosuite.biomechanics.static_optimization import (
    StaticOptimizationConfig,
    StaticOptimizationResult,
    StaticOptimizer,
)
from myosuite.physics.compliant_plant import has_dgf_actuators


@dataclass(frozen=True)
class ComputedMuscleControlConfig:
    """Feedback gains and the static optimization of every step.

    Attributes:
        kp: Position gain [1/s^2]. OpenSim uses 100; on MyoSuite's elbow and arm 400
            tracked 2-2.5 times closer at 50-250 Hz control. Larger gains track smooth
            references closer still and pass a noisy reference's noise to the
            excitations.
        kv: Velocity gain [1/s]; ``None`` is ``2 sqrt(kp)``, a critically damped error.
        apply_reserves: Apply the reserve and residual actuators in the simulation, as
            OpenSim does. Without them the simulation falls behind wherever the
            muscles cannot supply the load.
        optimization: Static-optimization settings.
    """

    kp: float = 400.0
    kv: float | None = None
    apply_reserves: bool = True
    optimization: StaticOptimizationConfig = field(
        default_factory=StaticOptimizationConfig
    )


@dataclass(frozen=True)
class ComputedMuscleControlResult:
    """One control step (no leading axis) or every step of a clip (leading axis).

    Attributes:
        excitation: ``(..., nu)`` controls written to ``data.ctrl``: muscle
            excitations, the optimised controls of actuators without activation state.
        activation: ``(..., nu)`` simulated activations at the end of the step
            (controls for actuators without activation state).
        qpos: ``(..., nq)`` simulated positions at the end of the step.
        qvel: ``(..., nv)`` simulated velocities at the end of the step.
        tracking_error: ``(..., nv)`` reference minus simulated position at the start
            of the step, the error the feedback corrects.
        qacc_desired: ``(..., nv)`` desired accelerations ``qacc*``.
        optimization: Mean activations, reserves, constraint and contact forces.
            For DGF muscles the forces and joint torques are substep means from
            the simulated trajectory. The primal residual is the maximum absolute
            acceleration error on independent coordinates. The dual residual
            measures first order optimality. Iterations count SciPy objective
            evaluations excluding finite differences.
        unmet_root_load: Minimum unmet generalized load after external forces
            and estimated support for DGF muscles, before forward corrections.
            Shape is ``(..., nfree, 6)`` in model order. Each row contains world
            force [N] and body torque [N m]. Failed estimates give NaN.
            The field is None when contact estimation is off or inapplicable.
    """

    excitation: np.ndarray
    activation: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    tracking_error: np.ndarray
    qacc_desired: np.ndarray
    optimization: StaticOptimizationResult
    unmet_root_load: np.ndarray | None = None


class ComputedMuscleControl:
    """Computed muscle control of one model (``mjINT_EULER``), step by step.

    Actuators without ``actearly`` apply pre-update activations during each physics
    substep: excitations are planned on post-update mean activations (minimum-phase
    under zero-order hold), then the step's static optimization is re-solved at the
    actual force-producing mean activations so stateless actuators, ``actearly``
    actuators and reserves supply the one-substep actuation lag.
    """

    def __init__(
        self, model: mujoco.MjModel, config: ComputedMuscleControlConfig | None = None
    ) -> None:
        """Prepare the static optimization of *model*.

        Args:
            model: Compiled model of the forward simulation (``mjINT_EULER``); it is
                not modified.
            config: Gains and settings (defaults if ``None``).

        Raises:
            ValueError: If *model* does not use ``mjINT_EULER``, has an actuator
                with activation state and no ``ctrlrange`` (other than a muscle),
                or is rejected by :class:`~myosuite.biomechanics.static_optimization.StaticOptimizer`.
        """
        if int(model.opt.integrator) != int(mujoco.mjtIntegrator.mjINT_EULER):
            integrator = mujoco.mjtIntegrator(int(model.opt.integrator)).name
            raise ValueError(
                f"ComputedMuscleControl requires mjINT_EULER, got {integrator}"
            )
        self.model, self.config = model, config or ComputedMuscleControlConfig()
        # No contacts in the simulation: the estimated ones are applied (as OpenSim
        # applies measured ground reactions to a model without contacts).
        self.sim_model = copy.deepcopy(model)
        self.sim_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        self.optimizer = StaticOptimizer(model, self.config.optimization)
        self._plant = None
        if has_dgf_actuators(model):
            from myo_sim.compliant import CompliantTendons

            from myosuite.physics.joint_coupling import JointCouplings

            self._plant = CompliantTendons(self.sim_model, install=True)
            couplings = JointCouplings.from_model(model)
            self._independent = np.ones(model.nv, dtype=bool)
            self._independent[couplings.dep_dof] = False
            self._independent[couplings.locked_dof] = False
        self._balance_root = (
            self._plant is not None
            and self.optimizer.config.contact_forces
            and self.optimizer._root.size > 0
        )
        self._stateful = idx = np.flatnonzero(model.actuator_actadr >= 0)
        self._actadr = model.actuator_actadr[idx]
        self._early = self.sim_model.actuator_actearly[idx] != 0
        self._lag_optimizer = (
            self.optimizer
            if self._plant is not None
            or self._early.all()
            or not self.config.optimization.contact_forces
            else StaticOptimizer(
                model, replace(self.optimizer.config, contact_forces=False)
            )
        )
        limited = model.actuator_ctrllimited != 0
        self._ctrl_lo = np.where(limited, model.actuator_ctrlrange[:, 0], -np.inf)
        self._ctrl_hi = np.where(limited, model.actuator_ctrlrange[:, 1], np.inf)
        muscle = model.actuator_dyntype == mujoco.mjtDyn.mjDYN_MUSCLE
        self._ctrl_lo[muscle] = np.maximum(self._ctrl_lo[muscle], 0.0)
        self._ctrl_hi[muscle] = np.minimum(self._ctrl_hi[muscle], 1.0)
        unbounded = ~(np.isfinite(self._ctrl_lo[idx]) & np.isfinite(self._ctrl_hi[idx]))
        if unbounded.any():
            names = [model.actuator(int(i)).name for i in idx[unbounded]]
            raise ValueError(
                f"Actuators with activation state need a ctrlrange: {names}"
            )
        # Activation update per unit act_dot, and its clamp, as MuJoCo integrates it.
        h, tau = model.opt.timestep, np.maximum(model.actuator_dynprm[idx, 0], 1e-15)
        exact = model.actuator_dyntype[idx] == mujoco.mjtDyn.mjDYN_FILTEREXACT
        self._act_step = np.where(exact, tau * -np.expm1(-h / tau), h)
        act_limited = model.actuator_actlimited[idx] != 0
        self._act_lo = np.where(act_limited, model.actuator_actrange[idx, 0], -np.inf)
        self._act_hi = np.where(act_limited, model.actuator_actrange[idx, 1], np.inf)
        self._probe = mujoco.MjData(self.sim_model)
        mujoco.mj_forward(self.sim_model, self._probe)
        euler_damp = not (
            model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_EULERDAMP
        )
        # Joint damping Euler integrates implicitly, and what it leaves explicit.
        self._damping_implicit = model.dof_damping * euler_damp
        self._damping_explicit = model.dof_damping * (not euler_damp)
        self._moment = np.zeros((model.nu, model.nv))
        self.kp = self.config.kp
        self.kv = 2.0 * np.sqrt(self.kp) if self.config.kv is None else self.config.kv

    def reset(
        self,
        data: mujoco.MjData,
        qpos: np.ndarray,
        qvel: np.ndarray,
        qacc: np.ndarray,
    ) -> StaticOptimizationResult:
        """Start tracking at a reference state, the muscles in equilibrium with it.

        Puts *data* at *qpos* and *qvel* with the controls and activations of the
        state's static optimization for *qacc* (``qfrc_applied`` and
        ``xfrc_applied`` are known loads, as in :meth:`step`) and forwards it.

        Args:
            data: Forward simulation of the model; its applied loads are kept.
            qpos: ``(nq,)`` reference positions.
            qvel: ``(nv,)`` reference velocities.
            qacc: ``(nv,)`` reference accelerations.

        Returns:
            The static optimization of the state.
        """
        state = data
        if self._plant is not None:
            state = mujoco.MjData(self.sim_model)
            mujoco.mj_copyData(state, self.sim_model, data)
        state.qpos[:], state.qvel[:] = qpos, qvel
        mujoco.mj_forward(self.sim_model, state)
        res = self.optimizer.solve(
            qpos,
            qvel,
            qacc,
            self._known_loads(state),
            balance_root=self._balance_root,
        )
        if self._plant is not None and not np.isfinite(res.activation).all():
            return res
        state.ctrl[:] = res.activation
        state.act[self._actadr] = res.activation[self._stateful]
        if self._plant is None:
            mujoco.mj_forward(self.sim_model, data)
        else:
            from myo_sim import compliant

            self._plant.equilibrate(self.sim_model, state)
            compliant.forward(self.sim_model, state, self._plant)
            mujoco.mj_copyData(data, self.sim_model, state)
        return res

    def _known_loads(self, data: mujoco.MjData) -> np.ndarray:
        """``qfrc_applied`` plus ``xfrc_applied`` as generalized forces."""
        loads = data.qfrc_applied.copy()
        for body in np.flatnonzero(np.any(data.xfrc_applied != 0, axis=1)):
            wrench = data.xfrc_applied[body]
            mujoco.mj_applyFT(
                self.model,
                data,
                wrench[:3],
                wrench[3:],
                data.xipos[body],
                int(body),
                loads,
            )
        return loads

    def step(
        self,
        data: mujoco.MjData,
        qpos_ref: np.ndarray,
        qvel_ref: np.ndarray,
        qacc_ref: np.ndarray,
        *,
        n_substeps: int = 1,
        max_activation: np.ndarray | float | None = None,
    ) -> ComputedMuscleControlResult:
        """Advance *data* by one control step towards the reference.

        Args:
            data: Forward simulation of the model, forwarded (``mj_forward``) at its
                state as this method leaves it; advanced in place. Its
                ``qfrc_applied`` and ``xfrc_applied`` are known loads and are kept.
                A failed DGF solve with ``on_failure="nan"`` leaves it unchanged.
            qpos_ref: ``(nq,)`` reference positions at ``data.time``, on the joint
                couplings.
            qvel_ref: ``(nv,)`` reference velocities at ``data.time``.
            qacc_ref: ``(nv,)`` mean reference acceleration over the step, e.g. the
                mean of the accelerations at its start and end.
            n_substeps: Physics steps per control step.
            max_activation: Optional scalar or ``(nu,)`` activation caps for this
                step (e.g. ``1 - MF`` of fatigued muscles).

        Returns:
            The step's excitations, simulated state and static optimization.

        Raises:
            ValueError: If ``n_substeps < 1`` or ``max_activation`` has an invalid
                shape, contains ``NaN``, or lies below the minimum activation
                reachable over the step.
        """
        if n_substeps < 1:
            raise ValueError(f"n_substeps must be >= 1, got {n_substeps}")
        m, idx = self.sim_model, self._stateful
        current = data.act[self._actadr]
        lo, hi = self._ctrl_lo[idx], self._ctrl_hi[idx]
        lo_out, hi_out = (
            self._rollout_activation(current, u, n_substeps) for u in (lo, hi)
        )
        reach_force = [lo_out[0], hi_out[0]]
        reach_post = [lo_out[1], hi_out[1]]
        reach_end = [lo_out[2], hi_out[2]]
        low, high = np.full(m.nu, -np.inf), np.full(m.nu, np.inf)
        low[idx], high[idx] = reach_post
        if max_activation is not None:
            cap = np.asarray(max_activation, dtype=np.float64)
            if cap.ndim not in (0, 1) or (cap.ndim == 1 and cap.shape != (m.nu,)):
                raise ValueError(
                    f"max_activation must be a scalar or shape ({m.nu},), got {cap.shape}"
                )
            cap = np.broadcast_to(cap, (m.nu,))
            if np.isnan(cap).any():
                raise ValueError("max_activation must not contain NaN")
            min_reachable = self.optimizer._lo.copy()
            min_reachable[idx] = np.maximum(min_reachable[idx], reach_force[0])
            below = cap < min_reachable - 1e-12
            if below.any():
                names = [m.actuator(int(i)).name for i in np.flatnonzero(below)]
                raise ValueError(
                    f"max_activation is below the minimum reachable activation "
                    f"({min_reachable[below].tolist()}) for actuators: {names}"
                )
            high = np.minimum(high, cap)
            if len(idx):
                keep_end = reach_end[0] <= cap[idx] + 1e-12
                peak_lo = np.where(
                    keep_end, np.maximum(reach_force[0], reach_end[0]), reach_force[0]
                )
                peak_hi = np.where(
                    keep_end, np.maximum(reach_force[1], reach_end[1]), reach_force[1]
                )
                binding = (cap[idx] < peak_hi) & (peak_hi > peak_lo)
                if binding.any():
                    u_cap = self._invert(
                        current,
                        np.clip(cap[idx], peak_lo, peak_hi),
                        n_substeps,
                        [peak_lo, peak_hi],
                        keep_end=keep_end,
                    )
                    max_post = self._rollout_activation(current, u_cap, n_substeps)[1]
                    high[idx] = np.where(
                        binding, np.minimum(high[idx], max_post), high[idx]
                    )

        qpos_ref = np.asarray(qpos_ref, dtype=np.float64)
        error = np.empty(m.nv)
        mujoco.mj_differentiatePos(m, error, 1.0, data.qpos, qpos_ref)
        qacc = qacc_ref + self.kv * (qvel_ref - data.qvel) + self.kp * error

        if self._plant is not None:
            lower, upper = self._ctrl_lo.copy(), np.minimum(self._ctrl_hi, high)
            lower[idx] = self._invert(
                current, self.optimizer._lo[idx], n_substeps, reach_post
            )
            upper[idx] = self._invert(current, high[idx], n_substeps, reach_post)
            return self._shoot(data, error, qacc, n_substeps, lower, upper)

        applied = data.qfrc_applied.copy()
        external = self._known_loads(data)

        # Velocity-dependent forces at the velocity that delivers qacc* over the step.
        qvel = data.qvel + self._velocity_fraction(data, n_substeps) * qacc * (
            n_substeps * m.opt.timestep
        )
        res = self.optimizer.solve(data.qpos, qvel, qacc, external, high, low)
        u_plan = self._invert(current, res.activation[idx], n_substeps, reach_post)
        if not self._early.all():
            actual = self._rollout_activation(current, u_plan, n_substeps)[0]
            delayed = idx[~self._early]
            low_f, high_f = low.copy(), high.copy()
            low_f[delayed] = high_f[delayed] = actual[~self._early]
            lag = self._lag_optimizer.solve(
                data.qpos,
                qvel,
                qacc,
                external + res.contact_qfrc,
                high_f,
                low_f,
            )
            res = replace(
                lag,
                joint_torque=res.joint_torque,
                constraint_force=lag.constraint_force + res.contact_qfrc,
                contact_force=res.contact_force,
                contact_qfrc=res.contact_qfrc,
            )
            if self._early.any():
                u_early = self._invert(
                    current, res.activation[idx], n_substeps, reach_post
                )
                u_plan = np.where(self._early, u_early, u_plan)

        excitation = res.activation.copy()
        excitation[idx] = u_plan
        excitation = np.clip(excitation, self._ctrl_lo, self._ctrl_hi)
        data.ctrl[:] = excitation
        if self.config.apply_reserves:
            data.qfrc_applied += res.reserve
        data.qfrc_applied += res.contact_qfrc
        for _ in range(n_substeps):
            mujoco.mj_step(m, data)
        data.qfrc_applied[:] = applied
        mujoco.mj_forward(m, data)

        activation = excitation.copy()
        activation[idx] = data.act[self._actadr]
        return ComputedMuscleControlResult(
            excitation=excitation,
            activation=activation,
            qpos=data.qpos.copy(),
            qvel=data.qvel.copy(),
            tracking_error=error,
            qacc_desired=qacc,
            optimization=res,
        )

    def _unmet_root_load(self, support: StaticOptimizationResult) -> np.ndarray | None:
        root = self.optimizer._root
        if not self._balance_root:
            return None
        if str(support.status) != "solved":
            return np.full((root.size // 6, 6), np.nan)
        return support.reserve[root].reshape(-1, 6)

    def _shoot(
        self,
        data: mujoco.MjData,
        error: np.ndarray,
        qacc: np.ndarray,
        n: int,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> ComputedMuscleControlResult:
        """Fit DGF excitations from independent copies of the same physical state."""
        from myo_sim import compliant
        from scipy.optimize import approx_fprime, least_squares

        m, start = self.sim_model, self._probe
        trial = mujoco.MjData(m)
        cfg = self.optimizer.config
        mujoco.mj_copyData(start, m, data)
        mujoco.mj_fwdPosition(m, start)
        contact = np.zeros((m.nbody, 3))
        contact_qfrc = np.zeros(m.nv)
        status = "solved"
        unmet = None
        target = start.ctrl
        fit_support = self._balance_root and self.config.apply_reserves
        if cfg.contact_forces:
            support = self.optimizer.solve(
                start.qpos,
                start.qvel,
                qacc,
                self._known_loads(start),
                max_activation=upper if self._balance_root else None,
                min_activation=lower if self._balance_root else None,
                balance_root=self._balance_root,
            )
            if self._balance_root:
                target = support.activation
            unmet = self._unmet_root_load(support)
            contact, contact_qfrc = support.contact_force, support.contact_qfrc
            status = str(support.status)
            if not np.isfinite(contact_qfrc).all():
                return ComputedMuscleControlResult(
                    support.activation,
                    support.activation,
                    data.qpos.copy(),
                    data.qvel.copy(),
                    error,
                    qacc,
                    support,
                    unmet,
                )

        def prepare(ctrl: np.ndarray, reserve: np.ndarray) -> None:
            mujoco.mj_copyData(trial, m, start)
            trial.ctrl[:] = ctrl
            trial.qfrc_applied += contact_qfrc + reserve

        def miss(ctrl: np.ndarray, reserve: np.ndarray, steps: int) -> np.ndarray:
            prepare(ctrl, reserve)
            compliant.step(m, trial, self._plant, steps)
            return (trial.qvel - start.qvel) / (steps * m.opt.timestep) - qacc

        # One step can change activation and pending fiber length before it
        # changes tendon tension. Look ahead one extra step in that case.
        horizon = max(2, n)
        free = upper > lower
        excitation = np.clip(target, lower, upper)
        reserve = np.zeros(m.nv)
        scale = np.asarray(cfg.reserve_optimal_force)
        independent = self._independent
        if not np.all(np.isfinite(scale) & (scale > 0)):
            raise ValueError(
                "DGF shooting needs finite positive reserve optimal forces"
            )

        def response(unit: np.ndarray) -> np.ndarray:
            applied = np.zeros(m.nv)
            applied[independent] = unit * scale[independent]
            return miss(excitation, applied, horizon)[independent]

        def objective(u: np.ndarray) -> np.ndarray:
            excitation[free] = u
            cost = inverse_response @ miss(excitation, reserve, horizon)[independent]
            effort = excitation.copy()
            effort[self._stateful] = trial.act[self._actadr]
            return np.concatenate((cost, effort))

        def reserve_error(force: np.ndarray) -> np.ndarray:
            # MuJoCo supplies the reactions of coupled and locked coordinates.
            reserve[independent] = force
            return miss(excitation, reserve, n)[independent]

        solves = []
        if free.any() and not fit_support:
            # Include damping and constraints over the whole control interval.
            inverse_response = np.empty((0, 0))
            if independent.any():
                jac = approx_fprime(
                    reserve[independent], response, epsilon=np.cbrt(np.finfo(float).eps)
                )
                inverse_response = np.linalg.pinv(np.atleast_2d(jac))
            lo, hi = lower[free], upper[free]
            margin = np.minimum((hi - lo) / 4, np.sqrt(cfg.tolerance))
            fit = least_squares(
                objective,
                np.clip(excitation[free], lo + margin, hi - margin),
                bounds=(lo, hi),
                ftol=cfg.tolerance,
                xtol=cfg.tolerance,
                gtol=cfg.tolerance,
                max_nfev=cfg.max_iter,
            )
            excitation[free] = fit.x
            solves.append(fit)
        tolerance = cfg.tolerance * (1 + np.max(np.abs(qacc[independent]), initial=0.0))
        discarded_evaluations = 0
        if self.config.apply_reserves and independent.any():
            stop = max(10 * np.finfo(float).eps, cfg.tolerance**2)
            epsilon = np.cbrt(np.finfo(float).eps)

            def correct(budget: int) -> Any:
                initial = np.zeros(independent.sum())
                if fit_support:
                    jac = approx_fprime(
                        initial, reserve_error, epsilon=epsilon * scale[independent]
                    )
                    initial = np.linalg.lstsq(
                        np.atleast_2d(jac), -reserve_error(initial), rcond=None
                    )[0]
                    if free.any():
                        # Share the budget across trials when a limit switches.
                        budget = min(budget, 2 * (initial.size + 1))
                return least_squares(
                    reserve_error,
                    initial,
                    ftol=stop,
                    xtol=stop,
                    gtol=stop,
                    max_nfev=budget,
                )

            correction = correct(cfg.max_iter)
            if fit_support and free.any():
                # A limit switch can make the velocity response discontinuous.
                # Test progressively larger reductions in effort.
                command = excitation.copy()
                direction = np.clip(np.zeros(m.nu), lower, upper) - command
                best = command
                fraction = epsilon
                while direction.any() and (
                    not correction.success or np.max(np.abs(correction.fun)) > tolerance
                ):
                    remaining = cfg.max_iter - discarded_evaluations - correction.nfev
                    if remaining <= 0:
                        break
                    excitation[:] = command + fraction * direction
                    shot = correct(remaining)
                    if shot.success and (
                        np.max(np.abs(shot.fun)) <= tolerance
                        or np.max(np.abs(shot.fun)) < np.max(np.abs(correction.fun))
                    ):
                        discarded_evaluations += correction.nfev
                        correction, best = shot, excitation.copy()
                    else:
                        discarded_evaluations += shot.nfev
                    if fraction == 1:
                        break
                    fraction = min(1.0, fraction * 2)
                excitation[:] = best
            reserve[independent] = correction.x
            solves.append(correction)

        prepare(excitation, reserve)
        mean_act = excitation.copy()
        mean_act[self._stateful] = 0.0
        force = np.zeros(m.nu)
        constraint = contact_qfrc.copy()
        torque = reserve.copy()
        for _ in range(n):
            pre = trial.act[self._actadr]
            compliant.step(m, trial, self._plant)
            mean_act[self._stateful] += (
                np.where(self._early, trial.act[self._actadr], pre) / n
            )
            force += trial.actuator_force / n
            constraint += trial.qfrc_constraint / n
            torque += trial.qfrc_actuator / n
        trial.qfrc_applied[:] = data.qfrc_applied
        compliant.forward(m, trial, self._plant)
        activation = excitation.copy()
        activation[self._stateful] = trial.act[self._actadr]
        achieved = (trial.qvel - data.qvel) / (n * m.opt.timestep)
        residual = np.max(np.abs(achieved - qacc)[independent], initial=0.0)
        status = next((s.message for s in solves if not s.success), status)
        if self.config.apply_reserves and residual > tolerance:
            status = "reserve acceleration residual above tolerance"
        result = StaticOptimizationResult(
            activation=mean_act,
            actuator_force=force,
            reserve=reserve,
            constraint_force=constraint,
            joint_torque=torque + constraint,
            status=np.asarray(status),
            contact_force=contact,
            contact_qfrc=contact_qfrc,
            iterations=np.asarray(discarded_evaluations + sum(s.nfev for s in solves)),
            primal_residual=np.asarray(residual),
            dual_residual=np.asarray(max((s.optimality for s in solves), default=0.0)),
        )
        result = self.optimizer._apply_failure_policy(
            result, solver_name="DGF shooting"
        )
        if np.isfinite(result.activation).all():
            mujoco.mj_copyData(data, m, trial)
        else:
            excitation = activation = result.activation
        return ComputedMuscleControlResult(
            excitation=excitation,
            activation=activation,
            qpos=data.qpos.copy(),
            qvel=data.qvel.copy(),
            tracking_error=error,
            qacc_desired=qacc,
            optimization=result,
            unmet_root_load=unmet,
        )

    def _velocity_fraction(self, data: mujoco.MjData, n_substeps: int) -> np.ndarray:
        """Per dof, the fraction ``c`` of the step's velocity change ``T qacc*`` at which
        the optimization evaluates velocity-dependent forces.

        For one dof with inertia ``I``, actuator damping ``B`` (force-velocity, which
        MuJoCo's Euler step treats explicitly) and joint damping ``D`` (implicit), ``n``
        physics steps of length ``h`` give ``v_n`` exactly when the forces are taken at
        ``v_0 + c T qacc*`` with ``c = 1 / (1 - rho^n) - 1 / x``, ``rho = (1 - h B / I)
        / (1 + h D / I)`` and ``x = n h (B + D) / I``. ``c`` is 0 for explicit damping
        at one step, 1 for implicit damping or a stiff dof, and 1/2 for a smooth one.
        ``B`` is the diagonal of ``R^T (dF/dv) R`` at the current activations, ``I``
        that of the inverse mass matrix (dofs taken one at a time).
        """
        m, d, h = self.sim_model, self._probe, self.sim_model.opt.timestep
        d.qpos[:], d.qvel[:], d.act[:] = data.qpos, data.qvel, data.act
        d.ctrl[:] = data.ctrl
        mujoco.mj_fwdPosition(m, d)
        mujoco.mj_fwdVelocity(m, d)
        velocity, force = d.actuator_velocity.copy(), []
        for dv in (1e-6, -1e-6):
            d.actuator_velocity[:] = velocity + dv
            mujoco.mj_fwdActuation(m, d)
            force.append(d.actuator_force.copy())
        mujoco.mju_sparse2dense(
            self._moment,
            d.actuator_moment,
            d.moment_rownnz,
            d.moment_rowadr,
            d.moment_colind,
        )
        damping = -(self._moment**2).T @ ((force[0] - force[1]) / 2e-6)
        explicit = np.maximum(damping, 0.0) + self._damping_explicit
        inv_mass = np.empty((m.nv, m.nv))
        mujoco.mj_solveM(m, d, inv_mass, np.eye(m.nv))
        b = h * explicit * np.diag(inv_mass)
        g = h * self._damping_implicit * np.diag(inv_mass)
        n, x = n_substeps, n_substeps * (b + g)
        with np.errstate(divide="ignore", invalid="ignore"):
            exact = 1.0 / (1.0 - ((1.0 - b) / (1.0 + g)) ** n) - 1.0 / x
            smooth = (n - 1) / (2 * n) + np.where(b + g > 0, g / (b + g), 0.0) / n
        return np.clip(np.where(x > 1e-4, exact, smooth), 0.0, 1.0)

    def _rollout_activation(
        self, start: np.ndarray, control: np.ndarray, n_substeps: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Force-producing mean, post-update mean and end activation over *n_substeps*.

        Integrates MuJoCo's own ``act_dot`` (``mj_fwdActuation``) for every actuator
        with activation state at once: Euler steps (exact for ``filterexact``),
        clamped to ``actrange``.
        """
        m, d, adr = self.sim_model, self._probe, self._actadr
        if not len(adr):
            empty = start.copy()
            return empty, empty, empty
        d.ctrl[self._stateful] = control
        act = start.copy()
        pre, post = np.zeros_like(start), np.zeros_like(start)
        for _ in range(n_substeps):
            pre += act
            d.act[adr] = act
            mujoco.mj_fwdActuation(m, d)
            act = np.clip(
                act + self._act_step * d.act_dot[adr], self._act_lo, self._act_hi
            )
            post += act
        mean_post = post / n_substeps
        mean_force = np.where(self._early, mean_post, pre / n_substeps)
        return mean_force, mean_post, act

    def _invert(
        self,
        start: np.ndarray,
        target: np.ndarray,
        n_substeps: int,
        reach: list[np.ndarray],
        *,
        keep_end: np.ndarray | None = None,
    ) -> np.ndarray:
        """Controls whose step activation metric is *target*.

        The metric is continuous and non-decreasing in the control (flat where
        ``actrange`` clamps it), so a safeguarded secant iteration finds it from
        the control bounds, whose values are *reach*: secant steps, bisection where
        they leave the bracket. Targets out of reach get the bound.
        """
        a, b = self._ctrl_lo[self._stateful], self._ctrl_hi[self._stateful]
        fa, fb = reach[0] - target, reach[1] - target
        u = np.where(fa >= 0, a, b)
        active = (fa < 0) & (fb > 0)
        x0, f0, x1, f1 = a, fa, b, fb
        for _ in range(60):
            if not active.any():
                break
            # Secant on the last two iterates, bisection when it leaves the bracket.
            with np.errstate(divide="ignore", invalid="ignore"):
                c = x1 - f1 * (x1 - x0) / (f1 - f0)
            c = np.where(np.isfinite(c) & (c > a) & (c < b), c, 0.5 * (a + b))
            c = np.where(active, c, u)
            mean_force, mean_post, end_act = self._rollout_activation(
                start, c, n_substeps
            )
            val = (
                mean_post
                if keep_end is None
                else np.where(keep_end, np.maximum(mean_force, end_act), mean_force)
            )
            fc = val - target
            right = active & (fc > 0)
            left = active & (fc <= 0)
            a, fa = np.where(left, c, a), np.where(left, fc, fa)
            b, fb = np.where(right, c, b), np.where(right, fc, fb)
            x0, f0, x1, f1 = x1, f1, c, fc
            u = np.where(active, c, u)
            active &= (np.abs(fc) > 1e-13) & (b - a > 1e-15)
        return u


def _stack(steps: list[Any]) -> Any:
    """Stack per-step dataclasses (nested ones included) along a leading axis."""
    stacked = {}
    for f in fields(steps[0]):
        values = [getattr(s, f.name) for s in steps]
        if values[0] is None:
            stacked[f.name] = None
            continue
        stacked[f.name] = (
            _stack(values) if is_dataclass(values[0]) else np.stack(values)
        )
    return type(steps[0])(**stacked)


def computed_muscle_control(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    qvel: np.ndarray,
    qacc: np.ndarray,
    dt: float,
    *,
    external_qfrc: np.ndarray | None = None,
    config: ComputedMuscleControlConfig | None = None,
) -> ComputedMuscleControlResult:
    """Track a motion clip with computed muscle control.

    The simulation starts at the first frame with the activations of its static
    optimization and takes one control step per frame interval. With DGF muscles,
    ``on_failure="nan"`` leaves the remaining states undefined after a failed
    initialization or step.

    Args:
        model: Compiled model; ``dt`` must be a whole number of its physics steps.
        qpos: ``(T, nq)`` reference positions.
        qvel: ``(T, nv)`` reference velocities.
        qacc: ``(T, nv)`` reference accelerations, e.g. from
            :func:`~myosuite.biomechanics.inverse_dynamics.clip_kinematics`.
        dt: Frame period [s].
        external_qfrc: Optional ``(T, nv)`` known external generalized forces,
            applied in the simulation (``qfrc_applied``) and known to the
            optimization.
        config: Gains and settings.

    Returns:
        The ``T - 1`` control steps stacked along a leading axis.

    Raises:
        ValueError: If ``dt`` is not a whole number of physics steps.
    """
    n_substeps = round(dt / model.opt.timestep)
    if n_substeps < 1 or abs(n_substeps * model.opt.timestep - dt) > 1e-9 * dt:
        raise ValueError(
            f"dt={dt} must be a whole number of physics steps "
            f"({model.opt.timestep}); resample the clip or change the timestep"
        )
    cmc = ComputedMuscleControl(model, config)
    data = mujoco.MjData(model)
    loads = np.zeros((len(qpos), model.nv)) if external_qfrc is None else external_qfrc
    data.qfrc_applied[:] = loads[0]
    last = cmc.reset(data, qpos[0], qvel[0], qacc[0])
    steps = []
    for t in range(len(qpos) - 1):
        if cmc._plant is not None and not np.isfinite(last.activation).all():
            if steps:
                last = replace(
                    last,
                    status=np.asarray("no state after failed solve"),
                    iterations=np.asarray(0),
                    primal_residual=np.asarray(np.nan),
                    dual_residual=np.asarray(np.nan),
                    joint_torque=np.full(model.nv, np.nan),
                )
            missing = np.full(model.nv, np.nan)
            steps.append(
                ComputedMuscleControlResult(
                    last.activation,
                    last.activation,
                    np.full(model.nq, np.nan),
                    missing,
                    missing,
                    missing,
                    last,
                    cmc._unmet_root_load(last),
                )
            )
            continue
        data.qfrc_applied[:] = loads[t]
        mean_qacc = 0.5 * (qacc[t] + qacc[t + 1])
        steps.append(cmc.step(data, qpos[t], qvel[t], mean_qacc, n_substeps=n_substeps))
        last = steps[-1].optimization
    return _stack(steps)
