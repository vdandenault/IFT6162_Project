"""One entry point for VA-MPC and BVA-MPC, with causal annual branches."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from reservoir_control.systems.loslr.data import forcing_from_row, load_inputs
from reservoir_control.systems.loslr.model import OntarioModel
from reservoir_control.systems.loslr.native import NativeReference
from reservoir_control.systems.ottawa.hard_follower import FollowerTolerances
from reservoir_control.va_mpc.bilevel_loslr_controller import BVAMPC, CoupledInfeasible
from reservoir_control.va_mpc.loslr.objectives import OBJECTIVES
from reservoir_control.va_mpc.loslr.terminal_cost import TerminalCost, features
from reservoir_control.va_mpc.loslr_controller import VAMPC, MPCSettings
from reservoir_control.va_mpc.utils import (
    cached_action,
    cached_state,
    information,
    learn,
    native_data,
    ottawa_problem,
    ottawa_year,
    score_transition,
)

ROOT = Path(__file__).resolve().parent


def native_row(time, state, decision, realized, result, costs, cost):
    """One common record schema for Plan 2014 and both controllers."""
    row = native_data(time, state, realized, result)
    row.update(
        year=time.year,
        quarter_month=time.period,
        decision_index=time.index,
        status="executed",
        ontario_start_m=state.level_m,
        ontario_end_m=result.state.level_m,
        previous_release_m3_s=state.previous_release_m3_s,
        previous_ice=state.previous_ice,
        september_level_m=state.september_level_m,
        september_release_m3_s=state.september_release_m3_s,
        initial_mean_level_history=json.dumps(state.mean_level_history_m)
        if time.period == 1
        else "",
        release_m3_s=result.metrics["executed_release_m3_s"],
        release_change_m3_s=abs(
            result.metrics["executed_release_m3_s"] - state.previous_release_m3_s
        ),
        pointe_claire_m=result.metrics["pointe_claire_level_m"],
        flow_regime=result.info["flow_regime"],
        realized_weighted_cost=cost,
        forecast_nts_m3_s=decision.forecast.nts_m3_s[0],
        forecast_slon_m3_s=decision.forecast.slon_m3_s,
        forecast_annual_nts_m3_s=decision.forecast.annual_nts_m3_s,
        realized_nts_m3_s=float(realized.ontNTS),
        realized_slon_m3_s=float(realized.stlouisontOut),
        **dict(zip(OBJECTIVES, costs)),
    )
    for j, value in enumerate(decision.forecast.nts_m3_s, 1):
        row[f"forecast_nts_qm{j}_m3_s"] = value
    for j, value in enumerate(decision.forecast.slon_leads_m3_s or (), 1):
        row[f"forecast_slon_qm{j}_m3_s"] = value
    return row


def run_year(
    model, frame, index, state, learner, *, settings, max_qms=48, coupled=None, maxiter=100
):
    """The same receding-horizon loop, with optional Ottawa state and best response."""
    learner = learner.copy()
    controller = VAMPC(model, learner, settings=settings, fallback_on_failure=True)
    if coupled is not None:
        config, scenario, bank, queue = coupled
        storage = config["initial_storage_m3"]
        previous = config["previous_executed_release_m3_s"]
        tol = FollowerTolerances(**config["acceptance"])
        controller = BVAMPC(model, learner, tol, settings=settings, maxiter=maxiter)
    records = []
    for k in range(max_qms):
        i = index + k
        decision, time = information(frame, i, state)
        realized = frame.iloc[i].copy()
        theta = learner.fit()
        started = perf_counter()
        if coupled is None:
            plan = controller.plan(state, decision, time)
            ottawa = {}
        else:
            p = ottawa_problem(config, scenario, bank, k, storage, previous, queue)
            try:
                plan = controller.plan(state, decision, time, follower_problem=p)
            except CoupledInfeasible as exc:
                records.append(
                    dict(
                        year=time.year,
                        quarter_month=time.period,
                        policy="mpc",
                        status="no_admissible_candidate",
                        reason=str(exc),
                    )
                )
                break
            p, response = controller.selected
            release = float(response.result.first_release_m3_s)
            dt = float(p.duration_seconds[0])
            next_queue, arrival, routing_error = queue.advance(release, dt)
            inflow = float(scenario["realized_net_inflow_m3_s"][k])
            background = float(scenario["realized_background_m3_s"][k])
            slon = background + arrival
            commitment = float(p.ontario_executable_release_m3_s[0])
            next_storage = storage + dt * (inflow - release)
            balance = (
                next_storage
                + next_queue.total_m3
                - storage
                - queue.total_m3
                - dt * (inflow - arrival)
            )
            combined = commitment + slon
            if (
                abs(balance) > tol.storage_m3
                or abs(routing_error) > tol.storage_m3
                or abs(
                    storage + dt * (p.net_inflow_m3_s[0] - release) - response.result.storage_m3[1]
                )
                > tol.storage_m3
                or abs(combined - response.result.downstream_flow_m3_s[0]) > tol.flow_m3_s
                or combined > p.downstream_capacity_m3_s[0] + tol.flow_m3_s
            ):
                raise ArithmeticError("Coupled mass balance or capacity mismatch")
            # With a one-period delay, first-period SLON is known before execution.
            realized["stlouisontOut"] = realized["slonFlow_QM1"] = slon
            slon_leads = np.asarray(response.slon_m3_s)[:4]
            slon_leads = np.pad(slon_leads, (0, 4 - len(slon_leads)), mode="edge")
            for j, value in enumerate(slon_leads, 1):
                realized[f"slonFlow_QM{j}"] = value
            decision = replace(
                decision,
                forecast=replace(
                    decision.forecast, slon_m3_s=slon, slon_leads_m3_s=tuple(slon_leads)
                ),
            )
            violation = max(
                0.0,
                config["storage_minimum_m3"] - next_storage,
                next_storage - config["storage_maximum_m3"],
            )
            ottawa = dict(
                ottawa_start_storage_m3=storage,
                ottawa_end_storage_m3=next_storage,
                ottawa_executed_release_m3_s=release,
                ottawa_arrival_m3_s=arrival,
                ottawa_net_inflow_m3_s=inflow,
                ottawa_forecast_inflow_m3_s=p.net_inflow_m3_s[0],
                ottawa_predicted_storage_m3=response.result.storage_m3[1],
                ottawa_storage_violation_m3=violation,
                ottawa_system_balance_residual_m3=balance,
                ottawa_start_transit_m3=queue.total_m3,
                ottawa_end_transit_m3=next_queue.total_m3,
                ontario_committed_m3_s=commitment,
                realized_slon_m3_s=slon,
                selected_schedule_m3_s=json.dumps(list(p.ontario_executable_release_m3_s)),
                selected_ottawa_response_m3_s=json.dumps(response.result.release_m3_s.tolist()),
            )
        plan_seconds = perf_counter() - started
        result = model.transition(state, plan.actions[0], forcing_from_row(realized), time)
        if (
            coupled is not None
            and abs(result.metrics["executed_release_m3_s"] - commitment) > tol.flow_m3_s
        ):
            records.append(
                dict(
                    year=time.year,
                    quarter_month=time.period,
                    policy="mpc",
                    status="commitment_rejected",
                    reason="Native execution changes coupled commitment",
                    ontario_committed_m3_s=commitment,
                    ontario_allowed_m3_s=result.metrics["executed_release_m3_s"],
                )
            )
            break
        costs, cost = score_transition(time, state, realized, result)
        row = native_row(time, state, decision, realized, result, costs, cost)
        phi = features(state.level_m, time.period)
        phi_next = features(result.state.level_m, time.period % 48 + 1)
        row.update(
            policy="mpc",
            plan_seconds=plan_seconds,
            plan_feasible=plan.feasible,
            predicted_stage_cost=plan.pi_cost,
            terminal_cost=plan.terminal_cost,
            predicted_terminal_level=plan.steps[-1].state.level_m,
            predicted_max_excess_m=plan.max_excess_m,
            predicted_pointe_claire_m=plan.steps[0].pointe_claire_m,
            planned_release_m3_s=plan.steps[0].release_m3_s,
            execution_correction_m3_s=result.metrics["executed_release_m3_s"]
            - plan.steps[0].release_m3_s,
            value_samples=learner.count,
            value_coefficients=json.dumps(theta.tolist()),
            td_error=float(cost + learner.gamma * (theta @ phi_next) - theta @ phi),
            **ottawa,
            **controller.last_audit,
        )
        records.append(row)
        learn(learner, time, state, result, cost)
        state = result.state
        if coupled is not None:
            storage, previous, queue = next_storage, release, next_queue
            if violation > tol.storage_m3:
                row["status"] = "realized_storage_violation"
                row["reason"] = "Realized Ottawa storage left its bounds"
                break
    return records


def compare(
    reference,
    baseline_frame,
    years,
    *,
    bilevel=False,
    settings=None,
    max_qms=48,
    ridge=1e-6,
    condition_cap=3000.0,
    gamma=0.98,
    maxiter=100,
    ottawa_alpha=0.4,
    ottawa_forecast="direct_ar",
    study_cap=None,
    tail_target=8500.0,
    tail_reserve=250.0,
):
    """Replay cached native Plan 2014 once; copy the causal learner each January."""
    model = OntarioModel(reference)
    frame = (
        load_inputs(reference)
        .set_index(["Year", "QM"])
        .loc[pd.MultiIndex.from_frame(baseline_frame[["Year", "QM"]])]
        .reset_index()
    )
    years = sorted(set(years))
    if not years or not set(years) <= set(frame.Year.iloc[48:]):
        raise ValueError("Requested years not covered by cached baseline")
    dates = frame.Year.to_numpy() * 48 + frame.QM.to_numpy()
    if len(frame) != len(baseline_frame) or not np.all(np.diff(dates) == 1):
        raise ValueError("Cached baseline and forcing must have consecutive matching dates")
    settings = settings or MPCSettings()
    state = cached_state(baseline_frame, 48)
    learner = TerminalCost(gamma=gamma, ridge=ridge, condition_cap=condition_cap)
    rows = []
    if bilevel:
        from reservoir_control.study_config import (  # noqa: PLC0415
            COUPLED_CONFIG,
            load_follower_config,
            load_settings,
        )

        cfg = load_follower_config()
        cfg["storage_maximum_m3"] = 12.5e9
        design = load_settings(COUPLED_CONFIG, "annual")
        capacity = design["annual_downstream_capacity_m3_s"] if study_cap is None else study_cap
        gauges = pd.read_csv(ROOT / "ottawa/ottawa_gauge_quarter_months.csv")
        predictions = pd.read_csv(ROOT / "ottawa/ottawa_gauge_forecast_final_seven.csv")
        available = set(predictions.loc[predictions.method.eq(ottawa_forecast), "year"])
        if not set(years) <= available:
            raise ValueError(f"Ottawa forecast bank covers only {sorted(available)}")
    for i in range(48, len(frame)):
        decision, time = information(frame, i, state)
        if time.year > years[-1]:
            break
        if time.year in years and time.period == 1:
            if i + 48 > len(frame):
                raise ValueError(f"Incomplete evaluation year {time.year}")
            print(f"{time.year}: {'BVA-MPC' if bilevel else 'VA-MPC'}", flush=True)
            coupled = (
                ottawa_year(
                    time.year,
                    state,
                    cfg,
                    capacity,
                    gauges,
                    predictions,
                    alpha=ottawa_alpha,
                    method=ottawa_forecast,
                    tail_target=tail_target,
                    tail_reserve=tail_reserve,
                )
                if bilevel
                else None
            )
            rows.extend(
                run_year(
                    model,
                    frame,
                    i,
                    state,
                    learner,
                    settings=settings,
                    max_qms=max_qms,
                    coupled=coupled,
                    maxiter=maxiter,
                )
            )
        realized = frame.iloc[i]
        result = model.transition(
            state,
            cached_action(reference, state, baseline_frame.iloc[i], time),
            forcing_from_row(realized),
            time,
        )
        costs, cost = score_transition(time, state, realized, result)
        if time.year in years and time.period <= max_qms:
            rows.append(
                dict(
                    policy="rule_curve",
                    fallback_used=False,
                    **native_row(time, state, decision, realized, result, costs, cost),
                )
            )
        learn(learner, time, state, result, cost)
        state = result.state
    return pd.DataFrame(rows)


def annual_summary(rows, years, periods, bilevel):
    label = "BVA_MPC" if bilevel else "VA_MPC"
    records = []
    for year in years:
        record = dict(year=year)
        for policy, name in (("rule_curve", "Plan2014"), ("mpc", label)):
            r = rows[(rows.year == year) & (rows.policy == policy)]
            complete = (
                len(r) == periods
                and set(r.quarter_month) == set(range(1, periods + 1))
                and r.status.eq("executed").all()
                and np.isfinite(r.realized_weighted_cost).all()
            )
            record[name] = float(r.realized_weighted_cost.sum()) if complete else np.nan
            record[f"{name}_periods"] = int(r.status.eq("executed").sum())
            if policy == "mpc":
                record["complete"] = bool(complete)
                record["fallbacks"] = int(
                    r.get("fallback_used", pd.Series(False, index=r.index)).fillna(False).sum()
                )
        records.append(record)
    annual = pd.DataFrame(records).set_index("year")
    annual["saving"] = annual.Plan2014 - annual[label]
    percentage = "historical_cost_difference_pct" if bilevel else "improvement_pct"
    annual[percentage] = 100 * annual.saving / annual.Plan2014.where(annual.Plan2014 > 0)
    valid = annual.dropna(subset=["Plan2014", label])
    total = float(valid.Plan2014.sum())
    aggregate = (
        "aggregate_historical_cost_difference_pct" if bilevel else "aggregate_improvement_pct"
    )
    timing = (
        rows.loc[rows.policy.eq("mpc") & rows.status.eq("executed"), "plan_seconds"]
        if "plan_seconds" in rows
        else pd.Series(dtype=float)
    )
    summary = dict(
        policy=label,
        years=len(annual),
        complete_years=len(valid),
        periods_requested_per_year=periods,
        incomplete_years=annual.index[~annual.complete].tolist(),
        Plan2014_cost=total if len(valid) else None,
        **{
            f"{label}_cost": float(valid[label].sum()) if len(valid) else None,
            aggregate: 100 * float(valid.saving.sum()) / total if total > 0 else None,
        },
        years_lower_cost=int((valid.saving > 1e-8).sum()),
        fallbacks=int(annual.fallbacks.sum()),
        median_plan_ms=1000 * float(timing.median()) if len(timing) else None,
        p95_plan_ms=1000 * float(timing.quantile(0.95)) if len(timing) else None,
        protocol="Independent annual branches from cached Plan 2014 state and causal learner",
        comparison_note="Coupled gauge proxy changes SLON forcing; Plan 2014 is historical, not a matched coupled baseline"
        if bilevel
        else "Matched historical forcing",
    )
    return annual, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bilevel", action="store_true")
    parser.add_argument("--years", nargs="+", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkout", type=Path)
    parser.add_argument("--max-qms", type=int, choices=range(1, 49), default=48)
    parser.add_argument("--maxiter", type=int, default=100, help="Bilevel outer iterations")
    parser.add_argument("--terminal-weight", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.98)
    parser.add_argument("--value-ridge", type=float, default=1e-6)
    parser.add_argument("--condition-cap", type=float, default=3000.0)
    parser.add_argument("--ottawa-alpha", type=float, default=0.4)
    parser.add_argument(
        "--ottawa-forecast", choices=("direct_ar", "persistence"), default="direct_ar"
    )
    parser.add_argument("--study-cap", type=float)
    parser.add_argument("--tail-target", type=float, default=8500.0)
    parser.add_argument("--tail-reserve", type=float, default=250.0)
    args = parser.parse_args()
    years = sorted(
        set(
            args.years
            or ([2010, 2011, 2014, 2017, 2018, 2019, 2020] if args.bilevel else [2017, 2019])
        )
    )
    if any(y < 1902 or y > 2020 for y in years):
        parser.error("Require years in 1902–2020")
    if not (
        0 <= args.gamma < 1
        and args.value_ridge >= 0
        and args.maxiter > 0
        and args.terminal_weight >= 0
    ):
        parser.error("Invalid learning or optimization settings")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    ref = NativeReference(args.checkout)
    baseline = pd.read_pickle(ROOT / "loslr/output.pkl")
    rows = compare(
        ref,
        baseline,
        years,
        bilevel=args.bilevel,
        settings=MPCSettings(terminal_weight=args.terminal_weight),
        max_qms=args.max_qms,
        ridge=args.value_ridge,
        condition_cap=args.condition_cap,
        gamma=args.gamma,
        maxiter=args.maxiter,
        ottawa_alpha=args.ottawa_alpha,
        ottawa_forecast=args.ottawa_forecast,
        study_cap=args.study_cap,
        tail_target=args.tail_target,
        tail_reserve=args.tail_reserve,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.output / "trajectories.csv", index=False)
    rows.to_csv(args.output / "comparison.csv", index=False)  # previous VA-MPC artifact name
    annual, summary = annual_summary(rows, years, args.max_qms, args.bilevel)
    annual.to_csv(args.output / "annual.csv")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(annual.round(4).to_string())
    print(json.dumps(summary, indent=2))
    if args.bilevel:
        print("Note: historical Plan 2014 and coupled BVA-MPC do not have matched SLON forcing.")


if __name__ == "__main__":
    main()
