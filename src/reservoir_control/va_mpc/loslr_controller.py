"""Value-approximated MPC for Lake Ontario.

Native regulation, routing and PI scoring follow the pinned LOSLR reference:
https://github.com/ksemmendinger/loslr_regulation_optimization
The MPC objective and solver are defined here.
"""

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from reservoir_control.core.contracts import DecisionTime
from reservoir_control.systems.loslr.model import (
    DecisionInputs,
    OntarioModel,
    OntarioState,
    Plan2014,
    ReleaseRequest,
)
from reservoir_control.systems.loslr.operator import ontario_stage_costs
from reservoir_control.systems.loslr.physics import FLOW_SCALE
from reservoir_control.va_mpc.loslr.constraints import constraint_jacobian
from reservoir_control.va_mpc.loslr.constraints import constraints as analytical_constraints
from reservoir_control.va_mpc.loslr.dynamics import rollout
from reservoir_control.va_mpc.loslr.objectives import PI_WEIGHTS, stage_indicators
from reservoir_control.va_mpc.loslr.routing import st_lawrence_routing
from reservoir_control.va_mpc.loslr.terminal_cost import terminal_cost
from reservoir_control.va_mpc.utils import enable_x64, objective_inputs, physics_inputs


@dataclass(frozen=True)
class MPCSettings:
    ontario_max_m: float = 75.50
    pointe_claire_max_m: float = 22.10
    terminal_weight: float = 1.0


@dataclass(frozen=True)
class ForecastStep:
    state: OntarioState
    release_m3_s: float
    pointe_claire_m: float


@dataclass(frozen=True)
class ShootingPlan:
    actions: tuple[ReleaseRequest, ...]
    steps: tuple[ForecastStep, ...]
    terminal_cost: float
    max_excess_m: float
    total_excess_m: float
    pi_cost: float = 0.0

    @property
    def objective(self) -> float:
        return self.pi_cost + self.terminal_cost

    @property
    def feasible(self) -> bool:
        """Whether forecast water levels stay below the reporting thresholds."""
        return self.max_excess_m <= 1e-9


@dataclass(frozen=True)
class ShootingProblem:
    initial_state: OntarioState
    stages: tuple
    theta: np.ndarray


def objective_components(u, physics_inputs, routing_data, erie, tables, weights, theta, beta):
    """Weighted stage costs plus learned terminal value."""
    h0, _, _, nts, _, _, qm, *_ = physics_inputs
    h = jnp.concatenate([jnp.atleast_1d(h0), rollout(u, h0, nts)])
    h_mean = (h[:-1] + h[1:]) / 2.0

    def stage(h, q, period, erie_out, data):
        routing = st_lawrence_routing(h, q, data)
        return stage_indicators(h, q, period, erie_out, routing, tables)

    pi = jax.vmap(stage)(h_mean, u / FLOW_SCALE, qm, erie, routing_data)
    terminal = terminal_cost(h[-1], qm[-1] % 48 + 1, theta, beta, xp=jnp)
    return jnp.sum(pi @ weights), terminal


def objective(u, *inputs):
    stage, terminal = objective_components(u, *inputs)
    return stage + terminal


objective_value_and_grad = jax.jit(jax.value_and_grad(objective))


def finite(*values):
    return all(np.isfinite(v).all() for v in values)


class VAMPC:
    """Single-start SLSQP with learned terminal value and native Bv7 execution."""

    def __init__(self, model: OntarioModel, learner, *, fallback_on_failure=False, settings=None):
        self.model = model
        self.settings = settings if settings is not None else MPCSettings()
        self.learner = learner
        self.rule = Plan2014(model.reference)
        self.fallback_on_failure = bool(fallback_on_failure)
        self.last_audit = {}
        self.scale = 1000.0  # Numerical scaling for SLSQP.

    def prepare(
        self, initial: OntarioState, decision: DecisionInputs, start: DecisionTime, horizon=4
    ):
        """Build the four decision-time forecasts and freeze the terminal value."""
        forecast = decision.forecast
        if len(forecast.nts_m3_s) != 4:
            raise RuntimeError("Expected four forecast QMs")

        stages = []
        for k in range(horizon):
            year_offset, period = divmod(start.period - 1 + k, 48)
            time = DecisionTime(
                start.index + k, start.year + year_offset, period + 1, start.duration_seconds
            )
            if k == 0:
                stages.append((decision, time))
                continue

            remaining = forecast.nts_m3_s[k:]
            slon = (
                forecast.slon_leads_m3_s[k]
                if forecast.slon_leads_m3_s is not None
                else forecast.slon_m3_s
            )
            estimate = replace(forecast, nts_m3_s=remaining + (remaining[-1],) * k, slon_m3_s=slon)
            stages.append((replace(decision, forecast=estimate), time))

        return ShootingProblem(initial, tuple(stages), self.learner.fit())

    def evaluate_sequence(self, controls, problem, *, direct=False):
        """Native forecast rollout and PI scoring; None selects Plan 2014."""
        if controls is not None and len(controls) != len(problem.stages):
            raise ValueError("Invalid control sequence length")

        state = problem.initial_state
        actions, steps = [], []
        pi_cost = max_excess = total_excess = 0.0

        for k, (decision, time) in enumerate(problem.stages):
            forecast = decision.forecast
            if controls is None:
                action = self.rule.action(state, forecast, time)
            elif direct:
                action = ReleaseRequest(float(controls[k]))
            else:
                action = self.model.discharge_request(state, float(controls[k]), time)

            # Native regulation and storage transition.
            limits = self.model.release_limits(state, action, time, decision=decision)
            release = float(limits["ontFlow"]) * FLOW_SCALE
            following = self.model.advance_storage(
                state, release, forecast.nts_m3_s[0], decision.ice, time
            )
            pc = self.model.reference.utils.round_d(
                16.57
                + (decision.pointe_claire_roughness * (release + forecast.slon_m3_s) / 604.0)
                ** 0.58,
                2,
            )

            # Native routing and weighted performance indicators.
            level = (state.level_m + following.level_m) / 2
            flow = release / FLOW_SCALE
            inputs = {
                **decision.routing_metadata,
                "slonFlow": forecast.slon_m3_s,
                "iceInd": decision.ice,
            }
            inputs["jetty1R"] = inputs["varennesR"]
            routing = self.model.reference.routing.stLawrenceRouting(level, flow, inputs)
            data = {
                **inputs,
                **routing,
                "ontLevel": level,
                "ontFlow": flow,
                "ontNTS": forecast.nts_m3_s[0],
                "stlouisontOut": forecast.slon_m3_s,
                "Year": time.year,
                "QM": time.period,
                "Month": (time.period - 1) // 4 + 1,
            }
            pi_cost += float(
                ontario_stage_costs({key: np.asarray([value]) for key, value in data.items()})[0]
                @ PI_WEIGHTS
            )

            # Flood-level diagnostics (not additional hard constraints).
            upstream = max(0.0, following.level_m - self.settings.ontario_max_m)
            downstream = max(0.0, pc - self.settings.pointe_claire_max_m)
            max_excess = max(max_excess, upstream, downstream)
            total_excess += upstream + downstream
            actions.append(action)
            steps.append(ForecastStep(following, release, pc))
            state = following

        terminal = float(
            terminal_cost(
                state.level_m,
                problem.stages[-1][1].period % 48 + 1,
                problem.theta,
                self.settings.terminal_weight,
            )
        )
        return ShootingPlan(
            actions=tuple(actions),
            steps=tuple(steps),
            terminal_cost=terminal,
            max_excess_m=max_excess,
            total_excess_m=total_excess,
            pi_cost=pi_cost,
        )

    def plan(self, initial, decision, start):
        return self.optimize(self.prepare(initial, decision, start))

    @staticmethod
    def solve_controls(objective, margins, jacobian, z0, bounds, maxiter=200):
        return minimize(
            objective,
            z0,
            jac=True,
            method="SLSQP",
            bounds=bounds,
            constraints=[dict(type="ineq", fun=margins, jac=jacobian)],
            options=dict(ftol=1e-9, maxiter=maxiter),
        )

    def optimize(self, problem):
        """Solve the shared Ontario problem and evaluate native releases."""
        self.last_audit = {}
        initial = problem.initial_state
        with enable_x64(True):
            horizon = len(problem.stages)
            physics = physics_inputs(problem)
            obj = objective_inputs(self.model, self.settings, problem, physics)

            # Optimize z = u / scale; normalize constraint margins as well.
            scale = self.scale
            fac = scale / FLOW_SCALE
            z0 = np.full(horizon, initial.previous_release_m3_s / scale)

            def value_and_grad(z):
                value, grad = objective_value_and_grad(scale * z, *obj)
                return float(value), scale * np.asarray(grad)

            def margins(z):
                g = np.asarray(analytical_constraints(scale * z, *physics)).reshape(-1, 7).copy()

                # Allow native rounding of I, L, M and F.
                g[:, [0, 1, 2, 5]] += 0.5

                return g.ravel() / fac

            def jacobian(z):
                return np.asarray(constraint_jacobian(scale * z, *physics)) * scale / fac

            value, grad = value_and_grad(z0)
            if not finite(value, grad, margins(z0), jacobian(z0)):
                return self._failed_plan(problem, "Nonfinite initial model", 0)

            result = self.solve_controls(
                value_and_grad, margins, jacobian, z0, [(0.0, None)] * horizon
            )

            if not result.success or not finite(result.x, result.fun):
                return self._failed_plan(problem, str(result.message), int(result.nit))

            g = margins(result.x)
            _, grad = value_and_grad(result.x)
            if not finite(g, grad, jacobian(result.x)) or g.min() < -1e-7:
                return self._failed_plan(problem, "Invalid optimized controls", int(result.nit))

            u = scale * result.x
            levels = np.asarray(rollout(u, physics[0], physics[3]))

            # Evaluate the chosen requests using native Bv7 regulation.
            try:
                plan = self.evaluate_sequence(u, problem)
                self._check_finite_plan(plan)
            except (ValueError, RuntimeError, ArithmeticError) as exc:
                return self._failed_plan(problem, str(exc), int(result.nit))

            self.last_audit = dict(
                solver_success=True,
                solver_message=str(result.message),
                solver_iterations=int(result.nit),
                min_tightened_margin=float(g.min() * fac),
                fallback_used=False,
                plan_source="optimized_bv7_projected",
                surrogate_objective=float(result.fun),
                projected_objective=float(plan.objective),
            )
            releases = np.array([step.release_m3_s for step in plan.steps])
            native_levels = np.array([step.state.level_m for step in plan.steps])
            corrections = releases - np.array([action.m3_s for action in plan.actions])
            self.last_audit.update(
                forecast_projection_count=int(np.sum(np.abs(corrections) > 1e-4)),
                max_forecast_projection_m3_s=float(np.max(np.abs(corrections))),
                forecast_projection_m3_s=corrections.tolist(),
                max_surrogate_release_error_m3_s=float(np.max(np.abs(releases - u))),
                max_surrogate_level_error_m=float(np.max(np.abs(native_levels - levels))),
            )
            return plan

    def _failed_plan(self, problem, message, iterations):
        self.last_audit = dict(
            solver_success=False,
            solver_message=message,
            solver_iterations=iterations,
            fallback_used=self.fallback_on_failure,
            plan_source="rule_curve_fallback" if self.fallback_on_failure else "failed",
        )
        if not self.fallback_on_failure:
            raise RuntimeError(message)
        plan = self.evaluate_sequence(None, problem)
        self._check_finite_plan(plan)
        return plan

    @staticmethod
    def _check_finite_plan(plan):
        values = [plan.objective, plan.max_excess_m, plan.total_excess_m]
        for action, step in zip(plan.actions, plan.steps):
            values.extend(
                (action.m3_s, step.release_m3_s, step.state.level_m, step.pointe_claire_m)
            )
            if action.m3_s < 0 or step.release_m3_s < 0:
                raise RuntimeError("Negative release in native projected plan")
        if not np.all(np.isfinite(values)):
            raise RuntimeError("Nonfinite native projected plan")
