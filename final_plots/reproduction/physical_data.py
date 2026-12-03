"""Read physical-only policy replays and score observed operations on the same calendar."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from reservoir_control.systems.loslr.coupled import f_limit_target, load_protocol, operating_cost
from reservoir_control.utils import digest

YEARS = tuple(range(2001, 2021))
FLOODS = (2017, 2019)
COHORTS = {
    "2017 and 2019": FLOODS,
    "Other 18 years": tuple(y for y in YEARS if y not in FLOODS),
    "All 20 years": YEARS,
}
ARMS = ("rule_curve", "forecast_mpc", "stackelberg_mpc", "ppo")
HISTORY = "observed"
KEY = ["year", "arm", "seed"]
METRICS = {
    "cost": ("Operating cost", "Score", 1),
    "upstream_coastal": ("Lake Ontario coastal impacts", "Thousand building-periods", 1_000),
    "downstream_coastal": ("Downstream coastal impacts", "Thousand building-periods", 1_000),
    "hydropower_value": ("Hydropower value", "USD millions", 1_000_000),
    "recreational_boating": ("Recreational boating cost", "USD millions", 1_000_000),
}
PARTS = {
    "lake_flood_cost": "Lake Ontario high water",
    "pc_flood_cost": "Pointe-Claire high water",
    "low_water_cost": "Lake Ontario low water",
    "release_change_cost": "Change in release",
    "terminal_cost": "Year-end lake level",
}
RELEASES = ["ontario_applied_m3_s", "ottawa_executed_release_m3_s"]
LEVELS = ["ontario_end_m", "pointe_claire_m"]
MARGINS = ["lake_margin_m", "pc_margin_m"]


def score(frame, config):
    """Check the published objective term by term, including the final quarter-month."""
    observed_parts = []
    for row in frame.itertuples(index=False):
        total, terms = operating_cost(
            row.ontario_start_m,
            row.ontario_end_m,
            row.pointe_claire_m,
            row.ontario_applied_m3_s,
            row.ontario_previous_release_m3_s,
            config,
            terminal=(row.period == 48),
        )
        observed_parts.append({"cost": total, **terms})
    expected = pd.DataFrame(observed_parts, index=frame.index)
    np.testing.assert_allclose(frame[expected.columns], expected, rtol=1e-9, atol=1e-10)
    targets = frame.ontario_start_m.map(f_limit_target)
    np.testing.assert_allclose(frame.downstream_target_m, targets, rtol=0, atol=1e-9)
    frame["lake_margin_m"] = config["ontario_flood_cap_m"] - frame.ontario_end_m
    frame["pc_margin_m"] = targets - frame.pointe_claire_m
    frame["lake_flood_cost"] = config["flood_weight"] * frame.lake_margin_m.clip(upper=0) ** 2
    pc_weight = config.get("pointe_claire_flood_weight", config["flood_weight"])
    frame["pc_flood_cost"] = pc_weight * frame.pc_margin_m.clip(upper=0) ** 2
    return frame


def read_historical(path, config):
    """Read the verified gauge and discharge series, retaining each period's coverage."""
    frame = pd.read_csv(path).rename(
        columns={
            "quarter_month": "period",
            "lake_ontario_start_m": "ontario_start_m",
            "lake_ontario_end_m": "ontario_end_m",
            "pointe_claire_target_m": "downstream_target_m",
            "lake_ontario_release_m3_s": RELEASES[0],
            "previous_release_m3_s": "ontario_previous_release_m3_s",
        }
    )
    calendar = pd.MultiIndex.from_product([YEARS, range(1, 49)], names=["year", "period"])
    if not frame.set_index(["year", "period"]).sort_index().index.equals(calendar):
        raise ValueError("Historical data require 48 unique quarter-months in each benchmark year")
    if not frame.pointe_claire_days.between(1, frame.days).all():
        raise ValueError("Missing historical Pointe-Claire gauge coverage")
    return score(frame.assign(arm=HISTORY, seed=-1), config)


def published_baseline(hashes):
    """Recover the finite-cap Plan 2014 reference series from Vincent's archived runs."""
    root = Path(__file__).resolve().parents[1] / "plot_inputs"
    paths = [
        root / f"final_four_controller_{suffix}_v1/runs.csv"
        for suffix in ("flood_cases", "verification")
    ]
    for path in paths:
        hashes[f"published/{path.parent.name}/runs.csv"] = digest(path)
    rows = (
        pd.concat([pd.read_csv(path) for path in paths])
        .query("arm == 'rule_curve'")
        .set_index("year")
        .sort_index()
    )
    if (
        list(rows.index) != list(YEARS)
        or not rows.status.eq("completed").all()
        or not rows.executed_periods.eq(48).all()
        or not np.isfinite(rows.full_cost).all()
    ):
        raise ValueError("Incomplete original Plan 2014 reference")
    return rows.full_cost


def read_replays(root, config):
    """Verify inputs, expected seeds, executed releases, balances and realized annual scores."""
    summaries, traces, hashes = [], [], {}
    cohort_settings = []
    for group in ("events", "reserved"):
        folder = root / group
        plan = json.loads((folder / "plan.json").read_bytes())
        design = plan["design"]
        if (
            design["annual_downstream_capacity_m3_s"] is not None
            or design["lake_ontario_limit_mode"] != "onlyPhysicalLimits"
            or plan["hard_flood_checks"]
            or plan["recovery"] != "peak_protected"
            or plan["costs"] != {**config, "incomplete_penalty": design["incomplete_penalty"]}
            or set(plan["controllers"]) != set(ARMS)
            or plan["seeds"] != config["seeds"]
        ):
            raise ValueError(f"Wrong experimental protocol in {folder}")
        for name in ("runs.csv", "trajectories.csv", "plan.json"):
            hashes[f"{group}/{name}"] = digest(folder / name)
        summaries.append(pd.read_csv(folder / "runs.csv"))
        frame = pd.read_csv(folder / "trajectories.csv")
        offsets = plan["candidate_offsets_m3_s"]
        cohort_settings.append(
            (
                design,
                plan.get("ottawa_reference"),
                offsets,
                plan.get("mpc_first_release_offsets_m3_s", offsets),
            )
        )
        if "background_inflow_share" in design:
            applied = frame.dropna(subset=RELEASES[:1])
            share = design["background_inflow_share"]
            np.testing.assert_allclose(
                applied.background_m3_s, share * applied.historical_non_ontario_m3_s
            )
            np.testing.assert_allclose(
                applied.forecast_background_m3_s, share * applied.issued_non_ontario_m3_s
            )
            np.testing.assert_allclose(
                applied.ottawa_lake_arrival_m3_s,
                design["ottawa_lake_share"] * applied.ottawa_arrival_m3_s,
            )
        elif prior := plan.get("ottawa_reference"):
            applied = frame.dropna(subset=RELEASES[:1])
            np.testing.assert_allclose(
                applied.background_m3_s
                + prior["lake_share"] * applied.reference_ottawa_arrival_m3_s,
                applied.historical_non_ontario_m3_s,
                atol=1e-7,
                rtol=0,
            )
        traces.append(frame)
    if cohort_settings[0] != cohort_settings[1]:
        raise ValueError("Both benchmark cohorts must use the same inflow model and release grids")
    runs = pd.concat(summaries, ignore_index=True).set_index(KEY).sort_index()
    expected = {
        (y, a, s) for y in YEARS for a in ARMS for s in (config["seeds"] if a == "ppo" else [-1])
    }
    if (
        not runs.index.is_unique
        or set(runs.index) != expected
        or not runs.planned_periods.eq(48).all()
    ):
        raise ValueError("Missing or duplicate policy, year or seed")
    trace = pd.concat(traces, ignore_index=True).dropna(subset=RELEASES[:1]).copy()
    groups = trace.groupby(KEY)
    counts = groups.size().reindex(runs.index, fill_value=0)
    if (
        not counts.eq(runs.executed_periods).all()
        or not (trace.period == groups.cumcount() + 1).all()
    ):
        raise ValueError("Incomplete execution log or duplicate decision")
    if not (
        np.isposinf(trace[["capacity_m3_s", "follower_capacity_m3_s"]]).all().all()
        and trace.ontario_limit_regime.isin(["RF", "I", "MH"]).all()
    ):
        raise ValueError("A policy or downstream flow limit was applied")
    for column in ("ontario_committed_m3_s", "ontario_allowed_m3_s"):
        np.testing.assert_allclose(trace.ontario_applied_m3_s, trace[column], rtol=0, atol=1e-5)
    np.testing.assert_allclose(
        trace.st_louis_flow_m3_s,
        trace.ontario_applied_m3_s
        + trace.get("ottawa_lake_arrival_m3_s", trace.ottawa_arrival_m3_s)
        + trace.background_m3_s,
        rtol=0,
        atol=1e-5,
    )
    if (
        trace.ontario_level_balance_residual_m.abs().max() > 0.500001e-6
        or trace.ottawa_system_balance_residual_m3.abs().max() > 0.01
    ):
        raise ValueError("Water balance failed")
    trace["hydropower_value"] = -trace.negative_energy_value
    if not np.isfinite(trace[[*METRICS, *RELEASES, *LEVELS]]).all().all():
        raise ValueError("Missing measurement in an executed policy transition")
    score(trace, config)
    complete = runs.status.eq("completed")
    if not complete.equals(counts.eq(48)):
        raise ValueError("Inconsistent run status")
    np.testing.assert_allclose(
        groups.cost.sum().reindex(runs.index)[complete], runs.full_cost[complete]
    )
    return runs.reset_index(), trace, hashes


def prepare(root, historical):
    """Produce matched annual totals, period means and worst margins before averaging seeds."""
    config = load_protocol()
    runs, replays, hashes = read_replays(root, config)
    obs = read_historical(historical, config)
    hashes["historical_quarter_months"] = digest(historical)
    frame = pd.concat([replays, obs], ignore_index=True)
    values = [*METRICS, *PARTS]
    curves = [*values, *RELEASES, *LEVELS, "downstream_target_m", *MARGINS]
    groups = frame.groupby(KEY)
    summed = groups[values].sum(min_count=1).join(groups[MARGINS].min())
    summed.loc[groups.size() != 48, :] = np.nan

    def seed_mean(data, keys, columns):
        """Only show a seed mean when all five PPO trajectories contribute."""
        grouped = data.groupby(keys)[columns]
        expected = np.where(
            grouped.size().index.get_level_values("arm") == "ppo", len(config["seeds"]), 1
        )
        return grouped.mean().where(grouped.count().eq(expected, axis=0))

    annual = seed_mean(summed.reset_index(), ["year", "arm"], [*values, *MARGINS])
    period = seed_mean(frame, ["year", "arm", "period"], curves)
    return runs, annual, period, hashes
