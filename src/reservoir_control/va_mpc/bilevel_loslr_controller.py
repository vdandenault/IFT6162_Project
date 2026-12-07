"""Bilevel VA-MPC with implicit differentiation of Ottawa's best response.

Source: original BVAMPC and reservoir_control.systems.ottawa.
Ontario's objective, constraints and SLSQP solver are inherited from VA-MPC.
"""

from dataclasses import replace
from functools import cache

import jax
import jax.numpy as jnp
import numpy as np

from reservoir_control.systems.loslr.physics import FLOW_SCALE
from reservoir_control.va_mpc.loslr.constraints import N_CONSTRAINTS, constraints, f_limit
from reservoir_control.va_mpc.loslr.dynamics import rollout
from reservoir_control.va_mpc.loslr_controller import VAMPC, objective_components
from reservoir_control.va_mpc.ottawa_controller import RecedingHorizonShooting
from reservoir_control.va_mpc.utils import (
    CoupledInfeasible,
    enable_x64,
    objective_inputs,
    physics_inputs,
    with_slon,
)


@jax.jit
def metrics(u, slon, physics, routing, erie, tables, weights, theta, beta):
    physics = (*physics[:4], slon, *physics[5:])
    routing = dict(routing, slonFlow=slon)

    stage, terminal = objective_components(u, physics, routing, erie, tables, weights, theta, beta)

    g = constraints(u, *physics).reshape(-1, N_CONSTRAINTS)

    # TODO review this
    # Ice-limit precedence over the J- stability constraint.
    ice0, ice = physics[2], physics[5]
    previous_ice = jnp.concatenate((jnp.atleast_1d(ice0), ice[:-1]))
    unstable = (ice == 2) | (previous_ice == 2)
    g = g.at[:, 3].set(jnp.where(unstable, jnp.maximum(g[:, 3], -g[:, 0]), g[:, 3]))
    return jnp.concatenate((jnp.atleast_1d(stage + terminal), g.ravel()))


metrics_jacobian = jax.jit(jax.jacfwd(metrics, argnums=(0, 1)))


class BVAMPC(VAMPC):
    """VA-MPC with endogenous downstream flows."""

    def __init__(self, model, learner, tolerance, *, settings=None, maxiter=100):
        super().__init__(model, learner, fallback_on_failure=True, settings=settings)
        self.ottawa = RecedingHorizonShooting(tolerance)
        self.tolerance = tolerance
        self.maxiter = maxiter
        self.selected = None

    def plan(self, initial, decision, start, *, follower_problem):
        self.selected = None
        self.last_audit = {}

        with enable_x64(True):
            n = min(4, len(follower_problem.duration_seconds))
            problem = self.prepare(initial, decision, start, horizon=n)

            # Ordinary VA-MPC provides the initial release trajectory.
            p = follower_problem
            nominal = np.clip(p.net_inflow_m3_s, p.release_minimum_m3_s, p.release_maximum_m3_s)
            slon = (
                p.routing_matrix @ nominal
                + p.in_transit_contribution_m3_s
                + p.other_downstream_m3_s
            )

            problem = with_slon(problem, slon[:n])
            seed = super().optimize(problem)

            return self.optimize_coupled(problem, p, seed)

    def optimize_coupled(self, problem, base, seed_plan):
        n = len(problem.stages)
        scale = self.scale
        fac = scale / FLOW_SCALE

        inputs = objective_inputs(self.model, self.settings, problem, physics_inputs(problem))

        upper = (
            np.asarray(base.downstream_capacity_m3_s)[:n]
            - np.asarray(base.other_downstream_m3_s)[:n]
        ) / scale

        if np.any(upper < 0):
            raise CoupledInfeasible("Background exceeds downstream capacity")

        best = None
        kkt_jacobians = fd_jacobians = 0

        @cache
        def trial(key):
            nonlocal best

            u = scale * np.asarray(key)

            # 1. Construct and solve Ottawa's lower-level problem.
            schedule = np.asarray(base.ontario_executable_release_m3_s, float).copy()
            schedule[:n] = (u / FLOW_SCALE) * FLOW_SCALE

            p = replace(base, ontario_executable_release_m3_s=tuple(schedule))

            response = self.ottawa.plan(p)

            if not response.success:
                return (np.r_[1e6, np.full(N_CONSTRAINTS * n, -1.0)], p, response)

            # 2. Evaluate Ontario given Ottawa's optimal response.
            u = schedule[:n]
            slon = response.slon_m3_s[:n]

            values = np.array(metrics(u, slon, *inputs), dtype=float)
            values[1:] /= fac

            if not np.isfinite(values).all():
                raise CoupledInfeasible("Nonfinite Ontario metrics")

            # Retain only feasible and executable solutions.
            if values[1:].min() >= -1e-7 and (best is None or values[0] < best[0]):
                plan = self.native_plan(problem, u, slon)

                if plan is not None:
                    best = values[0], plan, p, response

            return values, p, response

        def evaluate(z):
            return trial(tuple(np.asarray(z, float)))

        def jacobian(z):
            nonlocal kkt_jacobians, fd_jacobians

            values, p, response = evaluate(z)
            sens = response.sensitivity

            # 3. Implicit differentiation through Ottawa.
            if response.success and sens is not None and sens.valid:
                u = np.asarray(p.ontario_executable_release_m3_s)[:n]
                slon = response.slon_m3_s[:n]

                M_u, M_s = map(np.asarray, metrics_jacobian(u, slon, *inputs))

                ds_du = sens.slon_jacobian[:n, :n]

                J = scale * (M_u + M_s @ ds_du)
                J[1:] /= fac

                if np.isfinite(J).all():
                    kkt_jacobians += 1
                    return J

            # Numerical derivative at nonregular KKT points.
            fd_jacobians += 1
            J = np.zeros((len(values), n))

            for j in range(n):
                step = np.zeros(n)
                step[j] = 1e-4

                left = np.maximum(z - step, 0)
                right = np.minimum(z + step, upper)
                width = right[j] - left[j]

                if width > 0:
                    J[:, j] = (evaluate(right)[0] - evaluate(left)[0]) / width

            return J

        def seed_from(plan):
            releases = np.array([s.release_m3_s for s in plan.steps])
            return np.clip(releases / scale, 0, upper)

        # 4. Solve Ontario's upper-level problem.
        seed = seed_from(seed_plan)

        evaluate(seed)

        fit = self.solve_controls(
            lambda z: (evaluate(z)[0][0], jacobian(z)[0]),
            lambda z: evaluate(z)[0][1:],
            lambda z: jacobian(z)[1:],
            seed,
            list(zip(np.zeros(n), upper)),
            self.maxiter,
        )

        if np.isfinite(fit.x).all():
            evaluate(np.clip(fit.x, 0, upper))

        if best is None:
            evaluate(seed_from(self.evaluate_sequence(None, problem)))

        if best is None:
            raise CoupledInfeasible("No feasible coupled solution found")

        value, plan, p, response = best

        # Use the actual native-executable Ontario commitments.
        schedule = np.array(p.ontario_executable_release_m3_s, float)
        schedule[:n] = [s.release_m3_s for s in plan.steps]

        p = replace(p, ontario_executable_release_m3_s=tuple(schedule))

        response = self.ottawa.plan(p)

        if not response.success:
            raise CoupledInfeasible("Reconciled Ottawa response infeasible")

        # Strictly revalidate the reconciled trajectory.
        u = schedule[:n]
        s = response.slon_m3_s[:n]

        plan = self.evaluate_sequence(u, with_slon(problem, s), direct=True)

        executed = np.array([step.release_m3_s for step in plan.steps])

        if np.max(np.abs(executed - u)) > self.tolerance.flow_m3_s:
            raise CoupledInfeasible("Reconciled commitment mismatch")

        self.selected = p, response

        self.last_audit = dict(
            solver_success=bool(fit.success),
            solver_message=str(fit.message),
            solver_iterations=int(fit.nit),
            follower_solves=trial.cache_info().misses,
            kkt_jacobians=kkt_jacobians,
            fd_jacobians=fd_jacobians,
            fallback_used=not bool(fit.success),
            plan_source="coupled_slsqp",
            surrogate_objective=value,
            projected_objective=plan.objective,
        )

        return plan

    def native_plan(self, problem, u, slon):
        """Verify that native regulation preserves Ontario's commitment."""
        try:
            plan = self.evaluate_sequence(u, with_slon(problem, slon), direct=True)
            self._check_finite_plan(plan)

            executed = np.array([s.release_m3_s for s in plan.steps])

            rounding_tol = FLOW_SCALE / 2

            if np.max(np.abs(executed - u)) <= (rounding_tol + self.tolerance.flow_m3_s):
                return plan

        except (ValueError, ArithmeticError, RuntimeError):
            pass

        return None
