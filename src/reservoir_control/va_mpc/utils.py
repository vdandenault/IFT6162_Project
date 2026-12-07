"""Decision-time inputs and cached Plan 2014 replay.

Reference: https://github.com/ksemmendinger/loslr_regulation_optimization
"""

from dataclasses import dataclass, replace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from reservoir_control.systems.loslr.adapter import decision_time
from reservoir_control.systems.loslr.data import BALANCE_CONVERSION
from reservoir_control.systems.loslr.model import DecisionInputs, OntarioState, ReleaseRequest
from reservoir_control.systems.loslr.operator import ontario_stage_costs
from reservoir_control.systems.loslr.physics import FLOW_SCALE
from reservoir_control.systems.ottawa.hard_follower import make_problem
from reservoir_control.systems.ottawa.routing import TransitState
from reservoir_control.va_mpc.loslr.objectives import PI_WEIGHTS, load_pi_tables
from reservoir_control.va_mpc.loslr.routing import ROUTING_KEYS

# JAX moved this context manager out of experimental in 0.9.
enable_x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64


@dataclass(frozen=True)
class SupplyForecast:
    nts_m3_s: tuple[float, float, float, float]
    annual_nts_m3_s: float
    slon_m3_s: float
    source: str = "Original supplied forecasts"
    slon_leads_m3_s: tuple[float, ...] | None = None


def information(frame, index, state):
    """Read the supplied forecasts for the current decision only."""
    if not 0 <= index < len(frame):
        raise RuntimeError("Replay is complete")

    row = frame.iloc[index]
    nts = tuple(float(row[f"ontNTS_QM{k}"]) for k in range(1, 5))
    slon = tuple(float(row[f"slonFlow_QM{k}"]) for k in range(1, 5))
    forecast = SupplyForecast(nts, float(row.forNTS), slon[0], slon_leads_m3_s=slon)
    metadata = row.to_dict()
    metadata["iceIndPrev"] = state.previous_ice

    return DecisionInputs(
        forecast,
        int(row.iceInd),
        float(row.longsaultR),
        float(row.ptclaireR),
        routing_metadata=metadata,
    ), decision_time(row, index)


def physics_inputs(problem):
    """Fixed input tuple shared by dynamics and constraints."""
    state, stages = problem.initial_state, problem.stages
    with enable_x64(True):
        return (
            jnp.asarray(state.level_m, dtype=jnp.float64),
            jnp.asarray(state.previous_release_m3_s / FLOW_SCALE, dtype=jnp.float64),
            jnp.asarray(state.previous_ice, dtype=jnp.int32),
            jnp.asarray([d.forecast.nts_m3_s[0] for d, _ in stages], dtype=jnp.float64),
            jnp.asarray([d.forecast.slon_m3_s for d, _ in stages], dtype=jnp.float64),
            jnp.asarray([d.ice for d, _ in stages], dtype=jnp.int32),
            jnp.asarray([t.period for _, t in stages], dtype=jnp.int32),
            jnp.asarray([d.longsault_roughness for d, _ in stages], dtype=jnp.float64),
            jnp.asarray([d.pointe_claire_roughness for d, _ in stages], dtype=jnp.float64),
            jnp.asarray(state.september_level_m, dtype=jnp.float64),
            jnp.asarray(state.september_release_m3_s / FLOW_SCALE, dtype=jnp.float64),
        )


def routing_inputs(problem):
    """Collect fixed routing data for each forecast step."""
    stages = problem.stages
    data = {
        key: np.asarray([d.routing_metadata[key] for d, _ in stages], dtype=np.float64)
        for key in ROUTING_KEYS
    }
    data.update(
        longsaultR=np.asarray([d.longsault_roughness for d, _ in stages]),
        ptclaireR=np.asarray([d.pointe_claire_roughness for d, _ in stages]),
        slonFlow=np.asarray([d.forecast.slon_m3_s for d, _ in stages]),
        iceInd=np.asarray([d.ice for d, _ in stages], dtype=np.int32),
    )
    erie = np.asarray([d.routing_metadata["erieOut"] for d, _ in stages], dtype=np.float64)
    return data, erie


def objective_inputs(model, settings, problem, physics_inputs):
    """Fixed data for the stage cost and terminal value."""
    routing, erie = routing_inputs(problem)

    return (
        physics_inputs,
        routing,
        erie,
        load_pi_tables(str(model.reference.root)),
        PI_WEIGHTS,
        problem.theta,
        settings.terminal_weight,
    )


def cached_state(frame, index):
    """Recover the native initial state and its preceding 48 periods."""
    if not 48 <= index < len(frame):
        raise ValueError("Insufficient history for cached state")
    history = frame.iloc[index - 48 : index]
    previous = history.iloc[-1]
    september = history.loc[history.QM == 32].iloc[-1]

    return OntarioState(
        level_m=float(frame.iloc[index].ontLevelBOQ),
        previous_release_m3_s=float(previous.ontFlow) * FLOW_SCALE,
        previous_ice=int(previous.iceInd),
        mean_level_history_m=tuple(history.ontLevelMOQ.astype(float)),
        september_level_m=float(september.ontLevelBOQ),
        september_release_m3_s=float(september.ontFlow) * FLOW_SCALE,
    )


def cached_action(reference, state, row, time):
    """Recover the complete original Plan 2014 request, not just its release."""
    flow, regime = reference.september.septemberRule(
        time.period,
        state.level_m,
        float(row.rfFlow),
        "RF",
        state.september_level_m,
        state.september_release_m3_s / FLOW_SCALE,
        conv=BALANCE_CONVERSION,
    )
    return ReleaseRequest(
        m3_s=float(flow * FLOW_SCALE),
        regime=str(regime),
        round_preliminary_level=regime != "RF",
        rulecurve_flow_m3_s=float(row.rfFlow * FLOW_SCALE),
        preproject_flow_m3_s=float(row.pprFlow * FLOW_SCALE),
        rulecurve_adjustment_native=float(row.rfOutput),
        rulecurve_regime=str(row.rfRegime),
    )


def native_data(t, st, realized, res):
    """Prepare an executed transition for native PI scoring."""
    return {
        **realized.to_dict(),
        **res.info["native_routing"],
        "Year": t.year,
        "QM": t.period,
        "Month": (t.period - 1) // 4 + 1,
        "ontLevelBOQ": st.level_m,
        "ontLevelEOQ": res.metrics["ontario_level_end_m"],
        "ontLevelMOQ": res.state.mean_level_history_m[-1],
        "ontLevel": res.metrics["ontario_level_mean_m"],
        "ontFlow": res.metrics["executed_release_m3_s"] / FLOW_SCALE,
        "flowRegime": res.info["flow_regime"],
    }


def independent_gauge_inputs(gauges, predictions, year, method="direct_ar", horizon=5):
    if method not in ("direct_ar", "persistence") or horizon != 5:
        raise ValueError("Expected a causal five-lead forecast bank")
    g = gauges.loc[gauges.gauge.eq("britannia")].set_index(["year", "qm"]).flow.sort_index()
    q = g.loc[year].reindex(range(1, 49)).to_numpy(float)
    prior = float(g.loc[(year - 1, 48)])
    if not np.isfinite(np.r_[prior, q]).all() or np.any(np.r_[prior, q] < 0):
        raise ValueError(f"Invalid Britannia observations: {year}")

    p = predictions.loc[(predictions.year == year) & (predictions.method == method)]
    bank = (
        p.pivot(index="qm", columns="lead", values="predicted_m3_s")
        .reindex(index=range(1, 49), columns=range(1, 6))
        .to_numpy(float, copy=True)
    )
    for k in range(48):
        h = min(5, 48 - k)
        if not np.isfinite(bank[k, :h]).all():
            raise ValueError(f"Missing forecast: {year} QM{k + 1}")
        bank[k, h:] = bank[k, h - 1]
    bank = np.maximum(bank, 0.0)
    if method == "persistence" and not np.allclose(bank, np.r_[prior, q[:-1]][:, None]):
        raise ValueError("Persistence forecast uses the wrong observation")
    return q, prior, bank


def independent_problem(problem, scenario, k):
    h = len(problem.duration_seconds)
    bank = np.asarray(scenario["background_forecast_bank_m3_s"], dtype=float)
    if (
        bank.ndim != 2
        or bank.shape[0] != len(scenario["realized_net_inflow_m3_s"])
        or bank.shape[1] < h
    ):
        raise ValueError("Invalid background forecast bank")
    bg = bank[k, :h].copy()
    if (
        not np.isfinite(bg).all()
        or np.any(bg < 0)
        or not np.isclose(bg[0], scenario["realized_background_m3_s"][k], rtol=0, atol=1e-8)
    ):
        raise ValueError("Invalid background forecast")

    schedule = np.array(problem.ontario_executable_release_m3_s, dtype=float, copy=True)
    if h > 4:
        nominal = np.clip(
            problem.net_inflow_m3_s, problem.release_minimum_m3_s, problem.release_maximum_m3_s
        )
        arrivals = problem.routing_matrix @ nominal + problem.in_transit_contribution_m3_s
        room = np.asarray(problem.downstream_capacity_m3_s) - bg - arrivals
        schedule[4:] = np.maximum(
            0.0, np.minimum(scenario["tail_target_m3_s"], room[4:] - scenario["tail_reserve_m3_s"])
        )

    # First-period safety reserve, in m3; retain the original protocol.
    upper = np.array(problem.storage_maximum_m3, dtype=float, copy=True)
    upper[1] -= 400.0 * problem.duration_seconds[0]
    return replace(
        problem,
        other_downstream_m3_s=bg,
        ontario_executable_release_m3_s=schedule,
        storage_maximum_m3=upper,
    )


def with_slon(problem, slon):
    """Use the same coupled downstream flows in native and JAX evaluation."""
    slon = tuple(float(s) for s in slon)
    if len(slon) != len(problem.stages) or not np.isfinite(slon).all():
        raise ValueError("Invalid coupled SLON trajectory")
    stages = tuple(
        (replace(d, forecast=replace(d.forecast, slon_m3_s=s, slon_leads_m3_s=slon[j:])), t)
        for j, ((d, t), s) in enumerate(zip(problem.stages, slon))
    )
    return replace(problem, stages=stages)


def score_transition(time, state, realized, result):
    data = native_data(time, state, realized, result)
    raw = ontario_stage_costs({k: np.asarray([v]) for k, v in data.items()})[0]
    cost = float(raw @ PI_WEIGHTS)
    if not np.isfinite(raw).all() or not np.isfinite(cost):
        raise ValueError("Nonfinite native PI cost")
    return raw * PI_WEIGHTS, cost


def learn(learner, time, state, result, cost):
    learner.update(state.level_m, time.period, cost, result.state.level_m, time.period % 48 + 1)


def ottawa_year(
    year,
    initial,
    config,
    capacity,
    gauges,
    predictions,
    *,
    alpha=0.4,
    method="direct_ar",
    tail_target=8500.0,
    tail_reserve=250.0,
):
    """Causal gauge proxy; not a calibrated physical reservoir inflow."""
    if (
        not 0 < alpha <= 1
        or not np.isfinite([capacity, tail_target, tail_reserve]).all()
        or capacity <= 0
        or min(tail_target, tail_reserve) < 0
    ):
        raise ValueError("Invalid Ottawa scenario settings")
    q, prior, forecast = independent_gauge_inputs(gauges, predictions, year, method)
    lag = np.r_[prior, q[:-1]]
    background = (1 - alpha) * lag
    bank = alpha * forecast
    previous = float(
        np.clip(alpha * prior, config["release_minimum_m3_s"], config["release_maximum_m3_s"])
    )
    dt = config["clock"]["duration_seconds"]
    scenario = dict(
        id=f"britannia_{year}",
        realized_net_inflow_m3_s=(alpha * q).tolist(),
        downstream_capacity_m3_s=[float(capacity)] * 48,
        routing_delay_periods=1,
        initial_transit_volumes_m3=[previous * dt],
        realized_background_m3_s=background.tolist(),
        background_forecast_bank_m3_s=(
            (1 - alpha) * np.column_stack((lag, forecast[:, :-1]))
        ).tolist(),
        tail_target_m3_s=tail_target,
        tail_reserve_m3_s=tail_reserve,
    )
    cfg = dict(
        config,
        scenarios=[scenario],
        known_ontario_executable_schedule_m3_s=[initial.previous_release_m3_s] * 48,
        known_other_downstream_forecast_m3_s=[float(background[0])] * 48,
        previous_executed_release_m3_s=previous,
    )
    return cfg, scenario, bank, TransitState((previous * dt,))


def ottawa_problem(config, scenario, bank, k, storage, previous, queue):
    forecast = bank[k, : min(5, 48 - k)]
    p = make_problem(config, scenario, k, storage, previous, queue, forecast)
    return independent_problem(p, scenario, k)


class CoupledInfeasible(RuntimeError):
    """No native-admissible coupled commitment was found."""


class Trial(NamedTuple):
    values: np.ndarray  # [objective, Ottawa feasibility margin, Ontario margins]
    problem: object
    ottawa: object
    margin_dual: np.ndarray


def finite_difference(evaluate, z, current, upper):
    """Differentiate the full bilevel response, including a new Ottawa solve."""
    J = np.zeros((len(current.values), len(z)))
    for j in range(len(z)):
        step = np.zeros(len(z))
        step[j] = 1e-4  # 0.1 m3/s
        plus = evaluate(z + step) if z[j] + step[j] <= upper[j] else None
        minus = evaluate(z - step) if z[j] - step[j] >= 0 else None
        if plus is not None and minus is not None and plus.ottawa.success and minus.ottawa.success:
            J[:, j] = (plus.values - minus.values) / (2 * step[j])
        elif plus is not None and (minus is None or plus.ottawa.success == current.ottawa.success):
            J[:, j] = (plus.values - current.values) / step[j]
        elif minus is not None:
            J[:, j] = (current.values - minus.values) / step[j]
    return J
