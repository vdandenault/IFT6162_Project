import json
import logging
import os
from argparse import ArgumentParser
from dataclasses import asdict
from math import isfinite
from pathlib import Path

import torch

import reservoir_control.systems.ottawa.forecasts as forecasts
from reservoir_control.controllers.mpc.forecast_and_stackelberg import (
    MPC_ARMS,
    MPC_FIRST_RELEASE_OFFSETS,
    OFFSETS,
    WIDER_OFFSETS,
)
from reservoir_control.controllers.ppo.agent import PPOAgent
from reservoir_control.experiments.coupled_cases import annual_cases, stress_cases
from reservoir_control.experiments.coupled_runs import ARMS, PPO, evaluate, train
from reservoir_control.experiments.final_coupled_env import HardCoupledEnv
from reservoir_control.systems.loslr.coupled import load_protocol, start_states
from reservoir_control.systems.loslr.data import load_inputs
from reservoir_control.systems.loslr.model import OntarioModel
from reservoir_control.systems.loslr.native import NativeReference
from reservoir_control.systems.ottawa.carillon import monthly_record
from reservoir_control.utils import COUPLED_CONFIG as CONFIG
from reservoir_control.utils import (
    digest,
    json_value,
    load_follower_config,
    load_settings,
)

LOG = logging.getLogger(__name__)


def main():
    logging.basicConfig(level=logging.INFO)
    parser = ArgumentParser(
        description="Train and evaluate four Ontario controllers under one hard Ottawa execution contract."
    )
    parser.add_argument(
        "--mode", choices=("smoke", "train", "development", "reserved", "stress"), required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training-root", type=Path)
    parser.add_argument(
        "--carillon-monthly",
        type=Path,
        default=os.environ.get("CARILLON_MONTHLY_HTML"),
        help="Local copy of the Board's monthly Carillon flow table",
    )
    parser.add_argument(
        "--controller",
        choices=ARMS,
        help="Evaluate one controller (default: all four)",
    )
    parser.add_argument(
        "--hard-flood-checks",
        action="store_true",
        help="Enforce forecasted Ontario and Pointe-Claire stage bounds (default arms: both MPC variants)",
    )
    parser.add_argument(
        "--wider-search",
        action="store_true",
        help="Search independent per-lead release offsets after hard-flood planning fails",
    )
    parser.add_argument(
        "--early-release-buffer-m",
        type=float,
        help="Prefer higher feasible first releases when the rule-curve forecast enters this shoreline buffer",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--recovery",
        choices=(
            "original",
            "audit",
            "reserve",
            "profiles",
            "proactive_profiles",
            "peak_protected",
        ),
        default="original",
    )
    parser.add_argument(
        "--event-only",
        action="store_true",
        help="Evaluate only the 2017 and 2019 development years",
    )
    parser.add_argument(
        "--stress-design", type=Path, help="Use the declared alternative synthetic stress inputs"
    )
    args = parser.parse_args()
    if args.wider_search and not args.hard_flood_checks:
        parser.error("--wider-search requires --hard-flood-checks")
    if args.early_release_buffer_m is not None and (
        not args.hard_flood_checks
        or not isfinite(args.early_release_buffer_m)
        or args.early_release_buffer_m <= 0
    ):
        parser.error(
            "--early-release-buffer-m requires --hard-flood-checks and a positive finite buffer"
        )
    protocol, design = load_protocol(), load_settings(CONFIG, "annual")
    costs = {**protocol, "incomplete_penalty": design["incomplete_penalty"]}
    base = load_follower_config()
    training = args.mode in ("smoke", "train")
    uses_carillon = "carillon" in design and args.mode != "stress"
    carillon = monthly_record(args.carillon_monthly) if uses_carillon else None
    default_controllers = MPC_ARMS if args.hard_flood_checks else ARMS
    controllers = (args.controller,) if args.controller else default_controllers
    if args.hard_flood_checks and (training or any(arm not in MPC_ARMS for arm in controllers)):
        parser.error("--hard-flood-checks applies only to MPC evaluation")
    if training and args.controller:
        parser.error("--controller applies only to evaluation")
    if training and args.recovery not in ("original", "profiles"):
        parser.error("PPO training supports the original or profiles execution contract")
    if args.event_only and args.mode != "development":
        parser.error("--event-only applies to development")
    if args.stress_design and args.mode != "stress":
        parser.error("--stress-design applies to stress")
    if training and args.mode == "train" and args.seed not in protocol["seeds"]:
        parser.error("Select one declared PPO seed with --seed")
    if not training and "ppo" in controllers and args.training_root is None:
        parser.error("PPO evaluation requires --training-root")
    if training:
        first, last = protocol["training_years"]
        if carillon is not None:
            first = max(
                first, int(carillon.index.min()) + design["carillon"]["minimum_prior_years"]
            )
        years = list(range(first, last + 1))
    elif args.event_only:
        years = protocol["development_events"]
    elif args.mode == "development":
        first, last = protocol["development_years"]
        years = sorted(set(range(first, last + 1)).union(protocol["development_events"]))
    elif args.mode == "reserved":
        years = protocol["reserved_test_years"]
    else:
        years = [1961, 2017, 2019]
    reference = NativeReference()
    # Keep Vincent's annual starting states paired across experiments. The selected
    # limiter takes over at the first decision and is included in the run manifest.
    if args.mode != "stress":
        reference.limit_module(design.get("lake_ontario_limit_mode", "Bv7"))
    frame = load_inputs(reference)
    model = OntarioModel(reference)
    states = start_states(model, frame, years)
    cases = (
        stress_cases(Path("results/loslr"), frame, states, base, args.stress_design)
        if args.mode == "stress"
        else annual_cases(frame, states, years, base, design, carillon)
    )
    budget = 256 if args.mode == "smoke" else design["training_decisions_per_seed"]
    args.output.mkdir(parents=True, exist_ok=False)
    sources = [
        CONFIG,
        Path(__file__),
        Path(__file__).with_name("coupled_cases.py"),
        Path(__file__).with_name("coupled_forecast.py"),
        Path(__file__).parents[1] / "controllers/mpc/forecast_and_stackelberg.py",
        Path(__file__).with_name("coupled_runs.py"),
        Path(__file__).with_name("coupled_transition.py"),
        Path(__file__).with_name("final_coupled_env.py"),
        Path(__file__).with_name("fixed_schedule_replay.py"),
        Path(__file__).parents[1] / "systems/ottawa/hard_follower.py",
        Path(__file__).parents[1] / "systems/loslr/native.py",
        Path(forecasts.__file__),
    ]
    if args.stress_design and args.stress_design.resolve() != CONFIG:
        sources.append(args.stress_design)
    if uses_carillon:
        sources.extend(
            [Path(args.carillon_monthly), Path(__file__).parents[1] / "systems/ottawa/carillon.py"]
        )
    plan = {
        "mode": args.mode,
        "recovery": args.recovery,
        "hard_flood_checks": args.hard_flood_checks,
        "wider_candidate_offsets_m3_s": WIDER_OFFSETS if args.wider_search else None,
        "early_release_buffer_m": args.early_release_buffer_m,
        "years": years,
        "case_names": [case["name"] for case in cases],
        "controllers": ("ppo",) if training else controllers,
        "design": design,
        "training_budget": budget,
        "ppo": asdict(PPO),
        "seeds": protocol["seeds"],
        "candidate_offsets_m3_s": OFFSETS,
        "mpc_first_release_offsets_m3_s": MPC_FIRST_RELEASE_OFFSETS,
        "costs": costs,
        "upstream": reference.provenance(),
        "sources_sha256": {str(path): digest(path) for path in sources},
    }
    (args.output / "plan.json").write_text(json.dumps(plan, default=json_value, indent=2) + "\n")
    if training:
        train(
            HardCoupledEnv(model, cases, costs, recovery_mode=args.recovery),
            args.seed or protocol["seeds"][0],
            budget,
            args.output / "agent",
        )
    else:
        agents = []
        if "ppo" in controllers:
            torch.set_num_threads(1)
            agents = [
                PPOAgent.load(args.training_root / f"seed_{seed}/agent/final.pt")
                for seed in protocol["seeds"]
            ]
            if any(agent.steps != budget for agent in agents):
                raise ValueError("The saved PPO endpoint does not match the frozen budget")
        evaluate(
            model,
            cases,
            costs,
            agents,
            args.output,
            recovery_mode=args.recovery,
            controllers=controllers,
            hard_flood_checks=args.hard_flood_checks,
            wider_search=args.wider_search,
            early_release_buffer_m=args.early_release_buffer_m,
        )


if __name__ == "__main__":
    main()
