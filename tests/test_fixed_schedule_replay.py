from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from gymnasium.spaces import Box

from reservoir_control.controllers.mpc.forecast_and_stackelberg import MPC_ARMS, CoupledPlanner
from reservoir_control.experiments.coupled_cases import attach_scaled_background
from reservoir_control.experiments.coupled_forecast import (
    capped_follower,
    forecast_f_ceiling,
    forecast_forcing,
    forecast_trajectory,
    native_step,
    stage_flow_boundary,
)
from reservoir_control.experiments.fixed_schedule_replay import replay
from reservoir_control.systems.loslr.coupled import f_limit_target, load_protocol
from reservoir_control.systems.loslr.data import read_trace, trace_path
from reservoir_control.systems.loslr.operator import AdjustFlow
from reservoir_control.systems.ottawa.forecasts import forecast_bank, recession_bank
from reservoir_control.systems.ottawa.hard_follower import FollowerTolerances, make_problem
from reservoir_control.systems.ottawa.routing import TransitState
from reservoir_control.utils import REPO_ROOT, load_follower_config

@pytest.fixture
def inputs():
    config = load_follower_config()
    path = trace_path(REPO_ROOT / "data", Path("historic/1961_2020/12month_sqAR"))
    trajectory = read_trace(path).iloc[48:60].copy()
    trajectory["ontLevelBOQ"] = 74.55
    trajectory["ontFlow"] = [623, 693, 710, 687, 672, 666, 653, 667, 737, 769, 795, 821]
    return trajectory, config, {case["id"]: case for case in config["scenarios"]}


def test_annual_background_uses_only_the_forecasts_available_at_issue(inputs):
    """A later forecast or observation cannot change the five values known at the first decision."""
    trajectory, _, _ = inputs
    trajectory["stlouisontOut"] = 1000.0
    for lead in range(1, 5):
        trajectory[f"slonFlow_QM{lead}"] = np.arange(len(trajectory)) * 1000.0 + 100.0 * lead
    case = {"trajectory": trajectory, "config": {}}
    attach_scaled_background(case, 0.045, 0.45)
    np.testing.assert_allclose(case["config"]["issued_background_m3_s"][0], [4.5, 9, 13.5, 18, 18])
    np.testing.assert_allclose(case["config"]["realized_background_m3_s"], 45.0)
    assert case["config"]["ottawa_lake_share"] == 0.45

    trajectory.loc[trajectory.index[1:], "slonFlow_QM1"] = 4200.0
    trajectory["stlouisontOut"] = 2000.0
    attach_scaled_background(case, 0.045, 0.45)
    np.testing.assert_allclose(case["config"]["issued_background_m3_s"][0], [4.5, 9, 13.5, 18, 18])
    np.testing.assert_allclose(case["config"]["realized_background_m3_s"], 90.0)


def test_rejects_f_limit_change_without_executing_ottawa(inputs):
    trajectory, config, cases = inputs
    records, plans = replay(
        trajectory,
        config,
        cases["one_period_delay_feasible"],
        previous_flow=595.0,
        previous_ice=2.0,
    )
    executed, rejected = records
    assert executed["status"] == "executed"
    assert executed["ontario_applied_m3_s"] == executed["ontario_committed_m3_s"] == 6230
    assert executed["st_louis_flow_m3_s"] == pytest.approx(
        6230 + executed["background_m3_s"] + executed["ottawa_arrival_m3_s"]
    )
    assert abs(executed["ottawa_system_balance_residual_m3"]) < 0.01
    assert plans[0]["problem"]["ontario_executable_release_m3_s"] == [6230, 6930, 7100, 6870, 6720]
    assert rejected["status"] == "commitment_rejected"
    assert rejected["ontario_limit_regime"] == "F"
    assert rejected["ontario_allowed_m3_s"] == 6220
    assert rejected["ottawa_start_queue_m3"] == executed["ottawa_end_queue_m3"]
    assert "ottawa_executed_release_m3_s" not in rejected
    assert "ontario_applied_m3_s" not in rejected


def test_physical_only_executes_native_ice_reduction_and_carries_both_states(inputs):
    """An excessive announcement is reduced before routing, storage and cost updates."""
    trajectory, config, cases = inputs
    trajectory["ontFlow"] = 850.0
    scenario = {**cases["one_period_delay_feasible"], "downstream_capacity_m3_s": [np.inf] * 12}
    records, plans = replay(
        trajectory,
        {**config, "lake_ontario_limit_mode": "onlyPhysicalLimits"},
        scenario,
        previous_flow=595.0,
        previous_ice=2.0,
        choose_schedule=lambda _, problem, *_state: problem,
    )
    first, following = records[:2]
    assert first["status"] == "executed" and first["ontario_limit_regime"] == "I"
    assert first["ontario_announced_m3_s"] == 8500
    assert first["ontario_committed_m3_s"] == first["ontario_applied_m3_s"] == 7040
    assert plans[0]["problem"]["ontario_executable_release_m3_s"] == [7040, 8500, 8500, 8500, 8500]
    assert first["st_louis_flow_m3_s"] == pytest.approx(
        7040 + first["background_m3_s"] + first["ottawa_arrival_m3_s"]
    )
    assert following["ontario_previous_release_m3_s"] == 7040
    assert following["ottawa_start_storage_m3"] == first["ottawa_end_storage_m3"]
    assert following["ottawa_start_queue_m3"] == first["ottawa_end_queue_m3"]


def test_infeasible_follower_stops_before_either_action(inputs):
    trajectory, config, cases = inputs
    records, plans = replay(
        trajectory, config, cases["deliberately_infeasible"], previous_flow=595.0, previous_ice=2.0
    )
    (record,) = records
    assert record["status"] == "ottawa_solve_failed"
    assert plans[0]["status"] == "infeasible"
    assert "ontario_applied_m3_s" not in record
    assert "ottawa_executed_release_m3_s" not in record


def test_valid_fixed_schedule_executes_and_preserves_terminal_transit(inputs):
    trajectory, config, cases = inputs
    trajectory["ontFlow"] = [623, 622, 580, 611, 592, 662, 653, 667, 737, 763, 792, 821]
    records, _ = replay(
        trajectory,
        config,
        cases["one_period_delay_feasible"],
        previous_flow=595.0,
        previous_ice=2.0,
    )
    assert len(records) == 12
    assert all(row["status"] == "executed" for row in records)
    assert [row["lookahead"] for row in records] == [5] * 8 + [4, 3, 2, 1]
    assert all(row["ontario_applied_m3_s"] == row["ontario_committed_m3_s"] for row in records)
    assert all(row["st_louis_flow_m3_s"] <= row["capacity_m3_s"] + 1e-5 for row in records)
    assert records[-1]["ottawa_end_transit_m3"] > 0


def test_ottawa_recession_forecast_preserves_lead_one_and_uses_prior_observations():
    observed = np.array([900.0, 1050.0, 2350.0, 1650.0, 1050.0, 900.0, 900.0, 900.0])
    origin = forecast_bank(observed, "noisy", 119, 900.0, 700.0)
    revised = recession_bank(observed, origin)
    np.testing.assert_array_equal(revised[:, 0], origin[:, 0])
    np.testing.assert_array_equal(np.isnan(revised), np.isnan(origin))
    np.testing.assert_allclose(
        origin[3, :5] - revised[3, :5], 1375.0 * (1.0 - np.exp2(-np.arange(5)))
    )

    changed = observed.copy()
    changed[3:] += 9000.0
    changed_origin = forecast_bank(changed, "noisy", 119, 900.0, 700.0)
    np.testing.assert_array_equal(recession_bank(changed, changed_origin)[:4], revised[:4])


def test_isolated_recession_cannot_distinguish_a_future_plateau_after_the_jump():
    pulse = np.array([900.0, 1050.0, 2350.0, 1650.0, 1050.0, 900.0, 900.0])
    plateau = np.array([900.0, 1050.0, 2350.0, 2350.0, 2350.0, 2150.0, 1800.0])
    pulse_origin = forecast_bank(pulse, "noisy", 129, 900.0, 700.0)
    plateau_origin = forecast_bank(plateau, "noisy", 129, 900.0, 700.0)
    pulse_forecast = recession_bank(pulse, pulse_origin, jump_minimum_m3_s=700.0)
    plateau_forecast = recession_bank(plateau, plateau_origin, jump_minimum_m3_s=700.0)

    np.testing.assert_array_equal(pulse_forecast[:4], plateau_forecast[:4])
    np.testing.assert_array_equal(plateau_forecast[:, 0], plateau_origin[:, 0])
    assert plateau_forecast[3, 1] < plateau_origin[3, 1]
    np.testing.assert_array_equal(plateau_forecast[4:], plateau_origin[4:])
    np.testing.assert_array_equal(pulse_forecast[4:], pulse_origin[4:])


def test_forecast_f_ceiling_brackets_native_limit(inputs):
    trajectory, _, _ = inputs
    rows = trajectory.iloc[2:].to_dict("records")
    state = (74.444, 612.0, 1.0)
    commitment = 5800.0
    ceiling = forecast_f_ceiling(state[0], rows[0]["ptclaireR"], commitment)
    limits = AdjustFlow(acts_on=("ont", "flow"), action_space=Box(0.0, 1200.0, (1,)))
    for delta in (0.0, 1.0):
        forcing = forecast_forcing(rows, 0, ceiling + delta - commitment)
        _, allowed, regime = native_step(forcing, forcing["ontNTS_QM1"], 580.0, state, limits)
        if delta == 0.0:
            assert allowed == 580.0
        else:
            assert regime == "F" and allowed < 580.0


def test_hard_shoreline_checks_every_ontario_lead(inputs):
    trajectory, _, _ = inputs
    rows = trajectory.iloc[:2].to_dict("records")
    rows[0].update(ontNTS_QM1=5800.0, ontNTS_QM2=5830.0)
    limits = SimpleNamespace(constrain=lambda forcing, start, end, flow, *args, **kw: (flow, "RF"))
    args = (
        rows,
        [5800.0, 5800.0],
        np.zeros(2),
        [2000.0, 2000.0],
        [15000.0, 15000.0],
        (75.50, 580.0, 1.0),
        limits,
        FollowerTolerances(),
    )
    assert forecast_trajectory(*args)[1] == "admissible"
    frame, reason, detail = forecast_trajectory(*args, shoreline_cap_m=75.50)
    assert frame is None
    assert reason == "ontario_shoreline_lead_2"
    assert detail["forecast_end_m"] > 75.50


def test_strict_pointe_claire_stage_limits_routed_flow_and_follower(inputs):
    trajectory, config, _ = inputs
    rows = trajectory.iloc[:1].to_dict("records")
    state = (74.444, 580.0, 1.0)
    schedule = [5800.0]
    roughness = rows[0]["ptclaireR"]
    boundary = stage_flow_boundary(f_limit_target(state[0]), roughness)
    problem = make_problem(
        config, {"downstream_capacity_m3_s": [15000.0]}, 0, 3e9, 900.0, TransitState(()), [900.0]
    )
    capped = capped_follower(problem, rows, schedule, state[0], hard_stage=True)
    assert capped.downstream_capacity_m3_s[0] == pytest.approx(boundary, abs=0.001)
    limits = SimpleNamespace(constrain=lambda forcing, start, end, flow, *args, **kw: (flow, "RF"))
    for change, expected in ((-1.0, "admissible"), (1.0, "pointe_claire_stage_lead_1")):
        _, reason, _ = forecast_trajectory(
            rows,
            schedule,
            np.array([0.0]),
            [boundary + change - schedule[0]],
            problem.downstream_capacity_m3_s,
            state,
            limits,
            FollowerTolerances(),
            hard_stage=True,
        )
        assert reason == expected


@pytest.mark.parametrize(
    ("arm", "expected"),
    [("forecast_mpc", 5100), ("stackelberg_mpc", 5100), ("rule_curve", 6000), ("ppo", 6000)],
)
def test_first_release_grid_depends_on_policy(inputs, arm, expected):
    """Both MPCs can select a cost-free 2,900 m³/s cut while tracking policies use their original grid."""
    trajectory, config, _ = inputs
    row = trajectory.iloc[0].to_dict()
    row["ontNTS_QM1"] = 5100.0
    config = {**config, "lake_ontario_limit_mode": "onlyPhysicalLimits"}
    scenario = {"downstream_capacity_m3_s": [np.inf]}
    problem = make_problem(config, scenario, 0, 3e9, 900.0, TransitState(()), [900.0])
    case = {"rows": [row], "config": config, "scenario": scenario}
    limits = SimpleNamespace(
        constrain=lambda forcing, start, end, flow, *args, **kwargs: (flow, "RF")
    )
    context = (0, problem, 74.8, 510.0, 0.0, limits)
    planner = CoupledPlanner(case, load_protocol(), FollowerTolerances(), "original")
    chosen, _, stage, _ = planner.plan(context, arm, 5100.0, 8000.0, guard_next=False)
    assert stage == "ordinary"
    assert chosen.ontario_executable_release_m3_s[0] == expected


@pytest.mark.parametrize("arm", MPC_ARMS)
def test_wider_search_changes_later_release_to_stay_below_shoreline(inputs, arm):
    trajectory, config, _ = inputs
    rows = trajectory.iloc[:2].to_dict("records")
    rows[0].update(ontNTS_QM1=6000.0, ontNTS_QM2=7000.0)
    scenario = {"downstream_capacity_m3_s": [12000.0, 12000.0]}
    problem = make_problem(config, scenario, 0, 3e9, 900.0, TransitState(()), [900.0, 900.0])

    def constrain(forcing, start, end, flow, *args, **kwargs):
        return (min(flow, 600.0) if forcing["QM"] == rows[0]["QM"] else flow), "RF"

    context = (0, problem, 75.49, 600.0, 1.0, SimpleNamespace(constrain=constrain))
    case = {"rows": rows, "config": config, "scenario": scenario | {"realized_net_inflow_m3_s": []}}
    settings = (case, load_protocol(), FollowerTolerances(), "original")
    compact = CoupledPlanner(*settings, hard_flood_checks=True)
    wider = CoupledPlanner(*settings, hard_flood_checks=True, wider_search=True)
    assert compact.plan(context, arm, 6000.0, 6000.0, guard_next=False)[0] is None
    choice, retried, stage, probes = wider.plan(context, arm, 6000.0, 6000.0, guard_next=False)
    assert retried and probes == {"wider_independent_leads": True}
    assert stage == "wider_independent_leads"
    assert choice.ontario_executable_release_m3_s[0] == 6000.0
    assert choice.ontario_executable_release_m3_s[1] >= 6703.0


@pytest.mark.parametrize("arm", MPC_ARMS)
def test_early_release_reorders_feasible_schedules_only_inside_buffer(inputs, arm):
    trajectory, config, _ = inputs
    rows = trajectory.to_dict("records")
    rows[0].update(ontNTS_QM1=6000.0, ontNTS_QM2=6000.0)
    scenario = {"downstream_capacity_m3_s": [12000.0, 12000.0]}
    problem = make_problem(config, scenario, 0, 3e9, 900.0, TransitState(()), [900.0, 900.0])
    limits = SimpleNamespace(constrain=lambda forcing, start, end, flow, *args, **kw: (flow, "RF"))
    case = {"rows": rows, "config": config, "scenario": scenario}
    settings = (case, load_protocol(), FollowerTolerances(), "original")
    baseline = CoupledPlanner(*settings, hard_flood_checks=True)
    early = CoupledPlanner(*settings, hard_flood_checks=True, early_release_buffer_m=0.15)
    for level in (75.34, 75.36):
        context = (0, problem, level, 600.0, 1.0, limits)
        ordinary = baseline.plan(context, arm, 6000.0, 6000.0, guard_next=False)[0]
        choice, _, stage, _ = early.plan(context, arm, 6000.0, 6000.0, guard_next=False)
        if level < 75.35:
            assert stage == "ordinary"
            assert (
                choice.ontario_executable_release_m3_s == ordinary.ontario_executable_release_m3_s
            )
        else:
            assert stage == "early_release"
            assert (
                choice.ontario_executable_release_m3_s[0]
                > ordinary.ontario_executable_release_m3_s[0]
            )
