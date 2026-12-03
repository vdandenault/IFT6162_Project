"""Export the reviewed physical-only benchmark and its historical reference."""

import argparse
import hashlib
import json
import shutil
import struct
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

FIELDS = {
    "lake_ontario_release_m3_s": "ontario_applied_m3_s",
    "lake_ontario_level_m": "ontario_end_m",
    "lake_st_louis_level_m": "pointe_claire_m",
    "lake_st_louis_limit_m": "downstream_target_m",
    "ottawa_release_m3_s": "ottawa_executed_release_m3_s",
    "ottawa_storage_m3": "ottawa_end_storage_m3",
}
METRICS = [
    "cost",
    "upstream_coastal",
    "downstream_coastal",
    "hydropower_value",
    "recreational_boating",
]
FIGURES = {
    "cost",
    "upstream_coastal",
    "downstream_coastal",
    "hydropower_value",
    "recreational_boating",
    "macro_operating_reward",
    "macro_upstream_coastal",
    "macro_downstream_coastal",
    "macro_hydropower_value",
    "macro_recreational_boating",
    "spring_flood_replay_2017",
    "spring_flood_replay_2019",
    "benchmark_aggregate",
    "ontario_stackelberg_aggregate_performance",
    "hard_limit_completion",
    "flood_case_headroom",
    "lake_ontario_release_comparison",
}


def sha(path):
    """Identify an input or figure by its original bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matches_text_digest(path, expected):
    """Accept Git's LF and CRLF representations of the same reviewed text."""
    lf = path.read_bytes().replace(b"\r\n", b"\n")
    return any(
        hashlib.sha256(data).hexdigest() == expected for data in (lf, lf.replace(b"\n", b"\r\n"))
    )


def flood_year(traces, annual, year, threshold, policy_ids):
    """Compute the shown trajectory means and the means of seed-specific spring outcomes."""
    policies, spring = {}, {}
    for key, arm in policy_ids.items():
        rows = traces[(traces.year == year) & (traces.arm == arm)]
        curve = rows.groupby("period")[list(FIELDS.values())].mean()
        policies[key] = {
            name: curve[source].tolist()
            for name, source in FIELDS.items()
            if arm != "observed" or not name.startswith("ottawa_")
        }
        policies[key]["annual_cost"] = float(annual.loc[(year, arm), "cost"])
        window = rows[rows.period.between(13, 24)].copy()
        window["lake_excess"] = (window.ontario_end_m - threshold).clip(lower=0)
        window["pc_excess"] = (window.pointe_claire_m - window.downstream_target_m).clip(lower=0)
        per_seed = window.groupby("seed").agg(
            lake_peak=("ontario_end_m", "max"),
            pc_peak=("pointe_claire_m", "max"),
            lake_exposure=("lake_excess", "sum"),
            pc_exposure=("pc_excess", "sum"),
        )
        spring[key] = per_seed.mean().to_dict()
    forecast = np.array(policies["ordinary"]["lake_ontario_release_m3_s"])
    changed = forecast != policies["anticipating"]["lake_ontario_release_m3_s"]
    return {
        "policies": policies,
        "spring": spring,
        "different_releases": int(changed.sum()),
        "different_spring_releases": int(changed[12:24].sum()),
    }


def scorecard(annual, policy_ids):
    """Compare each policy’s cohort mean with the rule-curve baseline under the same settings."""
    years = set(annual.index.get_level_values("year"))
    result = []
    for label, selected in (
        ("2017 and 2019", {2017, 2019}),
        ("Other 18 years", years - {2017, 2019}),
        ("All 20 years", years),
    ):
        means = annual.loc[sorted(selected)].groupby("arm").mean()
        change = (means.div(means.loc["rule_curve"].replace(0, np.nan)) - 1) * 100
        result.append(
            {
                "label": label,
                "years": len(selected),
                "metrics": {
                    metric: {
                        key: float(change.loc[arm, metric])
                        if pd.notna(change.loc[arm, metric])
                        else None
                        for key, arm in policy_ids.items()
                        if key != "plan2014"
                    }
                    for metric in METRICS
                },
            }
        )
    return result


def export_figures(folder, digests, destination, website_cost):
    """Copy verified study figures and record the checksum of the website cost figure."""
    if set(digests) != {f"{stem}.png" for stem in FIGURES}:
        raise ValueError("Expected the 17 figures in the investigation gallery")
    metadata = {}
    for filename, digest in digests.items():
        path = folder / filename
        if sha(path) != digest:
            raise ValueError(f"Figure differs from the manifest: {filename}")
        if filename == "cost.png":
            path = website_cost
            digest = sha(path)
        width, height = struct.unpack(">II", path.read_bytes()[16:24])
        metadata[path.stem] = {"sha256": digest, "width": width, "height": height}
    destination.mkdir(parents=True, exist_ok=True)
    for filename in digests:
        source = website_cost if filename == "cost.png" else folder / filename
        shutil.copyfile(source, destination / filename)
    return metadata


def check_components(annual, path):
    """Match every annual cost component to the independently saved contribution table."""
    saved = pd.read_csv(path).replace({"arm": {"historical": "observed"}})
    saved = saved.set_index(["year", "arm"]).sort_index()
    actual = annual.rename(columns={"lake_flood_cost": "lake_flood", "pc_flood_cost": "pc_flood"})
    pd.testing.assert_index_equal(actual.index, saved.index)
    np.testing.assert_allclose(actual[saved.columns], saved, rtol=1e-9, atol=1e-10)


def main():
    """Build the public replay, benchmark comparisons and figure gallery."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="Project repository containing final_plots/")
    parser.add_argument("settled", type=Path, help="Verified run directory containing evaluation/")
    parser.add_argument("historical", type=Path, help="Scored observed_quarter_months.csv")
    parser.add_argument("destination", type=Path, help="Website static directory")
    args = parser.parse_args()
    figures = args.study.resolve() / "final_plots"
    manifest_path = figures / "physical_limits_manifest.json"
    checks = json.loads((args.settled / "verification.json").read_bytes())
    if not matches_text_digest(manifest_path, checks["figure_manifest_sha256"]):
        raise ValueError("The study manifest differs from the independently verified run")
    manifest = json.loads(manifest_path.read_bytes())
    # Read archived IDs from the verified manifest to validate the saved runs.
    (forecast_arm,) = set(manifest["plotted_simulated_policies"]) - {"rule_curve", "stackelberg_mpc"}
    policy_ids = {
        "plan2014": "rule_curve",
        "ordinary": forecast_arm,
        "anticipating": "stackelberg_mpc",
        "ppo": "ppo",
        "observed": "observed",
    }
    published_ids = {forecast_arm: "forecast_mpc"}
    for name, checksum in manifest["renderer_sha256"].items():
        if not matches_text_digest(figures / "reproduction" / name, checksum):
            raise ValueError(f"Figure source differs from the manifest: {name}")
    sys.path[:0] = [str(args.study.resolve() / "src"), str(figures / "reproduction")]
    from annual_cost import website_cost_figure  # noqa: PLC0415
    from physical_data import prepare  # noqa: PLC0415

    root = args.settled / "evaluation"
    runs, annual, periods, hashes = prepare(root, args.historical)
    board_input = "published/board_weekly_outflows.csv"
    hashes[board_input] = sha(figures / "plot_inputs/board_weekly_outflows.csv")
    expected_inputs = {
        key: value
        for key, value in manifest["inputs_sha256"].items()
        if not key.startswith("published/") or key == board_input
    }
    if hashes.keys() != expected_inputs.keys():
        raise ValueError("Run inputs differ from the reviewed gallery")
    for name, expected in expected_inputs.items():
        if hashes[name] == expected:
            continue
        if not name.startswith("published/") or not matches_text_digest(
            figures / "plot_inputs" / name.removeprefix("published/"), expected
        ):
            raise ValueError(f"Run input differs from the manifest: {name}")
        hashes[name] = expected
    if (
        not runs.status.eq("completed").all()
        or len(runs) != manifest["complete_runs"]
        or len(runs) != checks["completed_runs"]
    ):
        raise ValueError("Run inputs or completion differ from the reviewed gallery")
    check_components(annual, args.settled / "annual_cost_components.csv")
    event_dir = root / "events"
    plan = json.loads((event_dir / "plan.json").read_bytes())
    threshold = plan["costs"]["ontario_flood_cap_m"]
    simulated = pd.read_csv(event_dir / "trajectories.csv")
    observed = periods.xs("observed", level="arm").reset_index().assign(arm="observed", seed=-1)
    traces = pd.concat([simulated, observed], ignore_index=True)
    years = {}
    for year in (2017, 2019):
        event = flood_year(traces, annual, year, threshold, policy_ids)
        if event["different_releases"] != checks["flood_year_mpc_different_steps"][str(year)]:
            raise ValueError(f"MPC release count differs from verification for {year}")
        for key, arm in policy_ids.items():
            np.testing.assert_allclose(
                event["policies"][key]["annual_cost"], manifest["flood_year_costs"][str(year)][arm]
            )
        years[year] = event
    ottawa_releases = periods.ottawa_executed_release_m3_s.unstack("arm")
    matched_ottawa = ottawa_releases[forecast_arm] == ottawa_releases.stackelberg_mpc
    with TemporaryDirectory() as plot_dir:
        cost_figure = website_cost_figure(annual, Path(plot_dir))
        gallery = export_figures(
            figures, manifest["figures_sha256"], args.destination / "physical-figures", cost_figure
        )
    data = {
        "observed_release_check": checks["observed_release_check"],
        "hard_flood_replays": [
            {**run, "arm": published_ids.get(run["arm"], run["arm"])}
            for run in checks["separate_hard_runs"]["hard/events"]
        ],
        "background_share": manifest["design"]["background_inflow_share"],
        "ottawa_lake_share": manifest["design"]["ottawa_lake_share"],
        "ottawa_storage": manifest["design"].get("ottawa_storage"),
        "carillon": manifest["design"].get("carillon"),
        "years": years,
        "cohorts": scorecard(annual, policy_ids),
        "seeds": manifest["ppo_seeds"],
        "native_revision": manifest["native_commit"],
        "vincent_base": checks["vincent_commit"],
        "lake_ontario_limit_m": threshold,
        "training_steps": manifest["design"]["training_decisions_per_seed"],
        "mean_costs": annual.groupby("arm").cost.mean().rename(index=published_ids).to_dict(),
        "inputs_sha256": hashes,
        "manifest_sha256": checks["figure_manifest_sha256"],
        "checks": {
            key: checks[key]
            for key in (
                "completed_runs",
                "executed",
                "historical_quarter_months",
                "historical_missing_pc_days",
                "physical_reductions",
                "max_reduction_m3_s",
                "mpc_different_release_steps",
                "ottawa_spill_steps",
                "ottawa_withheld_steps",
            )
            if key in checks
        },
        "figures": gallery,
    }
    data["checks"]["mpc_compared_dates"] = len(matched_ottawa)
    data["checks"]["mpc_matching_ottawa_releases"] = int(matched_ottawa.sum())
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    (args.destination / "physical-replay.json").write_bytes(payload.encode())


if __name__ == "__main__":
    main()
