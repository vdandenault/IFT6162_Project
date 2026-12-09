"""Replay both flood years across four independent Lake Ontario stage weights."""

import argparse
import json
import logging
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from reservoir_control.controllers.mpc import forecast_and_stackelberg
from reservoir_control.experiments import fixed_schedule_replay
from reservoir_control.experiments.coupled_cases import annual_cases
from reservoir_control.experiments.final_coupled_env import HardCoupledEnv
from reservoir_control.systems.loslr.coupled import f_limit_target, load_protocol, start_states
from reservoir_control.systems.loslr.data import load_inputs
from reservoir_control.systems.loslr.model import OntarioModel
from reservoir_control.systems.loslr.native import NativeReference
from reservoir_control.systems.ottawa.hard_follower import solve_hard_follower
from reservoir_control.utils import (
    COUPLED_CONFIG,
    load_follower_config,
    load_settings,
)

ARMS = forecast_and_stackelberg.MPC_ARMS
YEARS = (2017, 2019)
KEYS = ("flood_weight", "pointe_claire_flood_weight", "low_water_weight", "release_change_weight")
MULTIPLIERS = (0, 0.25, 1, 4, 16)
FIELDS = ("ontario_applied_m3_s", "ontario_end_m", "pointe_claire_m", "downstream_target_m")
FLOOD_PERIODS = range(13, 25)
LOG = logging.getLogger(__name__)


def cache_follower_solves():
    """Reuse the pinned pure solver's result for byte-identical inputs within one worker."""

    @lru_cache(maxsize=8192)
    def solve_serialized(key):
        """Run the original feasibility and optimality checks on a new problem."""
        return solve_hard_follower(*pickle.loads(key))

    def solve(problem, tolerance):
        """Key all solver inputs, including tolerances, without rounding any values."""
        return solve_serialized(pickle.dumps((problem, tolerance), protocol=5))

    # These are the two simulator call sites. Both only read the returned decision.
    forecast_and_stackelberg.solve_hard_follower = solve
    fixed_schedule_replay.solve_hard_follower = solve


@lru_cache(maxsize=1)
def simulation_model():
    """Load the pinned simulator once per process."""
    return OntarioModel(NativeReference())


def stage_terms(frame, costs):
    """Sum each unweighted stage-cost term over the supplied quarter-months."""
    return [
        sum((frame.ontario_end_m - costs["ontario_flood_cap_m"]).clip(lower=0) ** 2),
        sum((frame.pointe_claire_m - frame.downstream_target_m).clip(lower=0) ** 2),
        sum((costs["ontario_low_water_m"] - frame.ontario_end_m).clip(lower=0) ** 2),
        sum(((frame.ontario_applied_m3_s - frame.ontario_previous_release_m3_s) / 1000) ** 2),
    ]


def make_trace(rows, costs):
    """Verify the score and water balances, then retain trajectories and unweighted terms."""
    if len(rows) != 48 or any(r["status"] != "executed" for r in rows):
        raise ValueError("An incomplete run cannot be exported as an annual trajectory")
    frame = pd.DataFrame(rows)
    if (
        max(abs(frame.ontario_level_balance_residual_m)) > 1e-5
        or max(abs(frame.ottawa_system_balance_residual_m3)) > 0.01
    ):
        raise ArithmeticError("The executed water balance does not close")
    terms = stage_terms(frame, costs)
    terminal = (
        costs["terminal_weight"] * (frame.ontario_end_m.iloc[-1] - costs["terminal_target_m"]) ** 2
    )
    np.testing.assert_allclose(
        np.dot(terms, [costs[k] for k in KEYS]) + terminal, frame.cost.sum(), rtol=0, atol=1e-9
    )
    return {**{k: frame[k].tolist() for k in FIELDS}, "terms": terms, "terminal": terminal}


def spring_bank(annual, costs):
    """Export April–June from verified annual runs, keeping the March release in April's cost."""

    def spring(trace):
        """Retain the twelve displayed steps and their four unweighted stage-cost contributions."""
        frame = pd.DataFrame({key: trace[key] for key in FIELDS}, index=range(1, 49))
        frame["ontario_previous_release_m3_s"] = frame.ontario_applied_m3_s.shift()
        window = frame.loc[FLOOD_PERIODS]
        return {
            **{key: window[key].tolist() for key in FIELDS},
            "stage_terms": stage_terms(window, costs),
        }

    return {
        **annual,
        "quarter_months": list(FLOOD_PERIODS),
        "baseline": spring(annual["baseline"]),
        "traces": [spring(trace) for trace in annual["traces"]],
    }


def run_group(case, protocol, grid, arm, high, change):
    """Replay all downstream and low-water weights for one upstream and release-change pair."""
    traces = {}
    choices = {}
    direct = 0
    original = forecast_and_stackelberg.operating_cost
    for pc, low in product(range(len(grid[1])), range(len(grid[2]))):
        if (pc, low) in choices:
            continue
        indices = (high, pc, low, change)
        costs = {
            **protocol,
            **{key: axis[i] for key, axis, i in zip(KEYS, grid, indices, strict=True)},
        }
        active_pc = active_low = False

        def observe(
            start_level, end_level, downstream, release, previous_release, c, terminal=False
        ):
            """Record whether either hinge is active in any candidate evaluated along this path."""
            nonlocal active_pc, active_low
            active_pc |= downstream > f_limit_target(start_level)
            active_low |= end_level < c["ontario_low_water_m"]
            return original(
                start_level, end_level, downstream, release, previous_release, c, terminal
            )

        env = HardCoupledEnv(
            simulation_model(), [case], costs, native_costs=True, recovery_mode="peak_protected"
        )
        env.reset(options={"case": 0})
        with patch.object(forecast_and_stackelberg, "operating_cost", observe):
            done = False
            while not done:
                _, _, done, _, _ = env.apply(arm)
        trace = make_trace(env.records, costs)
        key = sha256(json.dumps(trace, allow_nan=False).encode()).hexdigest()
        traces[key] = trace
        direct += 1
        # A zero hinge on every scored candidate leaves every ranking and tie unchanged.
        # Apply the same argument at each successive decision along the executed path.
        for j, k in product(
            [pc] if active_pc else range(len(grid[1])), [low] if active_low else range(len(grid[2]))
        ):
            if choices.setdefault((j, k), key) != key:
                raise ArithmeticError(
                    "Equivalent settings produced different executed trajectories"
                )
    return case["year"], arm, high, change, choices, traces, direct


def main():
    """Build the weight grid, check the defaults against the four-policy study and export."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path, help="The verified evaluation/events directory")
    parser.add_argument("output", type=Path, help="Directory for the exported JSON")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    model = simulation_model()
    design = load_settings(COUPLED_CONFIG, "annual")
    plan = json.loads((args.events / "plan.json").read_bytes())
    if (
        plan["design"] != design
        or plan["hard_flood_checks"]
        or plan["recovery"] != "peak_protected"
    ):
        raise ValueError("Provide the matching physical-only soft-target study")
    model.reference.limit_module(design["lake_ontario_limit_mode"])
    frame = load_inputs(model.reference)
    cases = annual_cases(
        frame, start_states(model, frame, YEARS), YEARS, load_follower_config(), design
    )
    protocol = {**load_protocol(), "incomplete_penalty": design["incomplete_penalty"]}
    if protocol != plan["costs"]:
        raise ValueError("The run and current stage-cost configurations differ")
    protocol.setdefault("pointe_claire_flood_weight", protocol["flood_weight"])
    grid = [[protocol[key] * m for m in MULTIPLIERS] for key in KEYS]
    published = pd.read_csv(args.events / "trajectories.csv")
    output = {
        year: {"policies": {arm: {} for arm in ARMS}, "traces": {}, "direct": 0} for year in YEARS
    }
    with ProcessPoolExecutor(max_workers=args.workers, initializer=cache_follower_solves) as pool:
        jobs = [
            pool.submit(run_group, case, protocol, grid, arm, high, change)
            for case, arm, high, change in product(cases, ARMS, range(5), range(5))
        ]
        for n, future in enumerate(as_completed(jobs), 1):
            year, arm, high, change, choices, traces, direct = future.result()
            data = output[year]
            data["traces"].update(traces)
            data["direct"] += direct
            for (pc, low), key in choices.items():
                data["policies"][arm][f"{high},{pc},{low},{change}"] = key
            if n % 10 == 0:
                LOG.info("Verified %d/%d simulation groups", n, len(jobs))
    args.output.mkdir(parents=True, exist_ok=True)
    for year, data in output.items():
        data["weights"] = grid
        data["year"] = year
        data["lake_limit"] = protocol["ontario_flood_cap_m"]
        for arm in ("rule_curve", *ARMS):
            benchmark = published.loc[
                (published.year == year) & (published.arm == arm)
            ].sort_values("period")
            reference = make_trace(benchmark.to_dict("records"), protocol)
            if arm == "rule_curve":
                data["baseline"] = reference
            else:
                choices = data["policies"][arm]
                if len(choices) != 625:
                    raise ValueError("Incomplete stage-weight grid")
                actual = data["traces"][choices["2,2,2,2"]]
                for key in reference:
                    np.testing.assert_allclose(actual[key], reference[key], atol=1e-8, rtol=0)
        # Integer references keep the lookup small even when many settings share a path.
        ids = {key: i for i, key in enumerate(sorted(data["traces"]))}
        data["traces"] = [data["traces"][key] for key in ids]
        data["policies"] = {
            arm: [ids[choices[",".join(map(str, ix))]] for ix in product(range(5), repeat=4)]
            for arm, choices in data["policies"].items()
        }
        data["benchmark_sha256"] = sha256(
            (args.events / "trajectories.csv").read_bytes()
        ).hexdigest()
        path = args.output / f"stage-weights-{year}.json"
        path.write_text(
            json.dumps(spring_bank(data, protocol), separators=(",", ":"), allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        LOG.info(
            "%s: %d direct replays, %d distinct traces, %d bytes",
            year,
            data["direct"],
            len(ids),
            path.stat().st_size,
        )


if __name__ == "__main__":
    main()
