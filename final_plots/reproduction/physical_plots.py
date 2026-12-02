"""Regenerate the physical-only benchmark figures and the comparison with Board releases."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.dates import DateFormatter, MonthLocator
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import StrMethodFormatter
from physical_data import (
    COHORTS,
    FLOODS,
    HISTORY,
    LEVELS,
    MARGINS,
    METRICS,
    PARTS,
    RELEASES,
    YEARS,
    prepare,
    published_baseline,
)
from plot_style import BG, GRID, INK, MUTED, style

from reservoir_control.evaluation.provenance import digest

POLICIES = {
    "rule_curve": ("Plan 2014 baseline", "#3a5c85", "-"),
    "external_mpc": ("Forecast-based MPC", "#b85828", "-"),
    "stackelberg_mpc": ("Stackelberg MPC", "#047f76", "--"),
    HISTORY: ("Real operations", "#262d35", ":"),
}
SIMULATED = tuple(arm for arm in POLICIES if arm != HISTORY)
SHORT = ["Baseline", "Forecast MPC", "Stackelberg", "Real operations"]
PART_COLORS = ["#4781a3", "#cf734d", "#77a59a", "#8c75a5", "#d9b852"]
SCOPE = "Ice and minimum dam head constrain simulated Lake Ontario releases."


def canvas(title, subtitle, size=(12, 6.2)):
    """Create a consistent figure heading with space for the plotted data."""
    fig = Figure(figsize=size, facecolor=BG)
    fig.text(0.07, 0.945, title, color=INK, weight="bold", fontsize=21)
    fig.text(0.07, 0.891, subtitle, color=MUTED, fontsize=11)
    return fig


def policy_legend(fig, arms=POLICIES, *, real_label=None):
    """Draw a shared legend, keeping both MPCs identifiable when they coincide."""
    handles = [
        Line2D(
            [],
            [],
            color=POLICIES[a][1],
            ls=POLICIES[a][2],
            lw=2.6,
            label=real_label if a == HISTORY and real_label else POLICIES[a][0],
        )
        for a in arms
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.062, 0.858),
        frameon=False,
        ncols=len(handles),
        columnspacing=1.4,
        fontsize=10,
    )


def axes_style(ax, label):
    """Set panel labels and a faint grid in data units."""
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(length=0, pad=4)
    ax.set_ylabel(label, fontsize=9)


def draw(ax, x, y, arm, markers=False):
    """Use one stable visual identity for each policy and the observational record."""
    _, color, line = POLICIES[arm]
    ax.plot(
        x,
        y,
        color=color,
        ls=line,
        lw=2.4 if arm == "external_mpc" else 1.65,
        marker="o" if markers else None,
        markersize=3,
        alpha=0.96,
    )


def year_axis(ax, macro=False):
    """Indicate annual resets and shade just the two flood years."""
    for year in FLOODS:
        ax.axvspan(
            year if macro else year - 0.45, year + (1 if macro else 0.45), color="#e7eff3", zorder=0
        )
    ticks = [*YEARS[::2], YEARS[-1]]
    ax.set_xticks([y + 0.5 if macro else y for y in ticks], ticks)
    ax.set_xlim((2001, 2021) if macro else (2000.5, 2020.5))


def save(fig, output, name, note):
    """Write the annotated chart and return its path for the figure manifest."""
    fig.text(0.07, 0.038, note, color=MUTED, fontsize=9.4)
    path = output / (name + ".png")
    fig.savefig(path, dpi=150, facecolor=BG)
    return path


def annual_plot(annual, metric, output, original_baseline):
    """Plot complete-year totals and reveal individual cost terms in the two flood years."""
    title, units, scale = METRICS[metric]
    cost = metric == "cost"
    subtitle = (
        "The baseline and two MPCs alongside real operations and Vincent’s earlier baseline."
        if cost
        else "Annual totals from 2001 through 2020.  " + SCOPE
    )
    fig = canvas(title, subtitle, (12, 8.3) if cost else (12, 7))
    grid = fig.add_gridspec(
        2,
        2,
        left=0.1,
        right=0.97,
        top=0.76,
        bottom=0.17 if cost else 0.16,
        hspace=0.53,
        wspace=0.16,
    )
    ax = fig.add_subplot(grid[0, :])
    arms = POLICIES if cost else SIMULATED
    policy_legend(fig, arms)
    for arm in arms:
        totals = annual.xs(arm, level="arm")[metric].reindex(YEARS)
        draw(ax, YEARS, totals / scale, arm, markers=True)
    axes_style(ax, units)
    year_axis(ax)
    if cost:
        ax.plot(
            YEARS,
            original_baseline,
            color="#8c7860",
            ls=(0, (6, 2, 1, 2)),
            lw=1.45,
            label="Earlier Plan 2014 baseline",
        )
        ax.legend(loc="upper left", frameon=False, fontsize=9)
        for i, year in enumerate(FLOODS):
            panel = fig.add_subplot(grid[1, i])
            costs = annual.xs(year).reindex(POLICIES)
            left = np.zeros(len(costs))
            for key, color in zip(PARTS, PART_COLORS, strict=True):
                panel.barh(SHORT, costs[key], left=left, color=color, height=0.58)
                left += costs[key].to_numpy()
            panel.invert_yaxis()
            panel.set_title(
                f"{year}   ·   Annual cost by term", loc="left", weight="bold", fontsize=11
            )
            panel.set_xlabel("Cost units")
            for index, total in enumerate(left):
                if np.isfinite(total):
                    panel.annotate(
                        f"{total:.2f}",
                        (total, index),
                        xytext=(4, 0),
                        textcoords="offset points",
                        va="center",
                        fontsize=9,
                    )
            panel.set_xlim(
                0, 1.16 * annual.cost.unstack("arm").loc[list(FLOODS), list(POLICIES)].max().max()
            )
            axes_style(panel, "")
        fig.legend(
            handles=[
                Patch(facecolor=color, label=label)
                for color, label in zip(PART_COLORS, PARTS.values(), strict=True)
            ],
            loc="lower center",
            bbox_to_anchor=(0.52, 0.077),
            ncols=5,
            frameon=False,
            fontsize=9,
        )
        note = "We score real operations using the real release and water levels with the same weights as the simulations. Lower scores are better."
    else:
        change = fig.add_subplot(grid[1, :])
        base = annual.xs("rule_curve", level="arm")[metric].reindex(YEARS).replace(0, np.nan)
        for arm in SIMULATED[1:]:
            values = annual.xs(arm, level="arm")[metric].reindex(YEARS)
            draw(change, YEARS, (values / base - 1) * 100, arm, markers=True)
        change.axhline(0, lw=0.8, color=MUTED)
        axes_style(change, "Change from baseline (%)")
        year_axis(change)
        note = "Annual totals cover 48 quarter-months. Shading marks 2017 and 2019. Coastal totals count a building again in each period it is affected."
        if "coastal" not in metric:
            note = "Annual totals cover 48 quarter-months. Shading marks 2017 and 2019. Dollar values come from the simulator’s impact model."
    return save(fig, output, metric, note)


def macro_plot(periods, metric, output):
    """Show the within-year indicator, Lake Ontario outflow and synthetic Ottawa release."""
    label, units, scale = METRICS[metric]
    reward = metric == "cost"
    name = "Operating reward" if reward else label
    fig = canvas(
        f"{name} and reservoir releases", "Each line restarts in January.  " + SCOPE, (13, 7.7)
    )
    axes = fig.subplots(3, 1, sharex=True)
    fig.subplots_adjust(left=0.105, right=0.98, top=0.735, bottom=0.115, hspace=0.48)
    policy_legend(fig, real_label="Real operations" if reward else "Real release")
    for ax, column, unit, divisor in zip(
        axes,
        [metric, *RELEASES],
        [units.replace("Thousand building-periods", "Buildings\n(thousands)"), "m³/s", "m³/s"],
        [-scale if reward else scale, 1, 1],
        strict=True,
    ):
        axes_style(ax, unit)
        titles = {
            metric: name,
            RELEASES[0]: "Lake Ontario release",
            RELEASES[1]: "Ottawa reservoir release",
        }
        ax.set_title(titles[column], loc="left", fontsize=10, weight="bold", pad=3)
        year_axis(ax, macro=True)
        for arm in POLICIES:
            trace = periods.xs(arm, level="arm")[column]
            for year, group in trace.groupby(level="year"):
                if group.notna().any():
                    draw(
                        ax,
                        year + (group.index.get_level_values("period") - 0.5) / 48,
                        group / divisor,
                        arm,
                    )
    note = (
        "Real operations show the real Lake Ontario release and its operating reward."
        if reward
        else "The real release is the Lake Ontario dam outflow."
    ) + " Ottawa releases are simulated. Shading marks the flood years."
    return save(fig, output, "macro_" + ("operating_reward" if reward else metric), note)


def spring_plot(periods, year, output, shoreline_target, *, carillon=False):
    """Compare spring releases, observed levels and each path's soft flood targets."""
    fig = canvas(f"{year} spring flood replay", "March through June.  " + SCOPE, (12, 7.6))
    axes = fig.subplots(2, 2, sharex=True)
    fig.subplots_adjust(left=0.095, right=0.97, top=0.745, bottom=0.125, wspace=0.24, hspace=0.42)
    policy_legend(fig)
    data = periods.xs(year, level="year")
    targets = data.downstream_target_m.unstack("arm").reindex(
        index=range(9, 25), columns=list(POLICIES)
    )
    ax = axes[1, 1]
    ax.fill_between(
        targets.index,
        targets.min(axis=1),
        targets.max(axis=1),
        step="mid",
        color="#ebd8bc",
        alpha=0.8,
        label="Plan 2014 target range across runs",
    )
    for target in (targets.min(axis=1), targets.max(axis=1)):
        ax.step(target.index, target, where="mid", color="#9b7446", lw=1)
    axes[1, 0].axhline(
        shoreline_target,
        color="#9b7446",
        ls="--",
        lw=1.3,
        label=f"{shoreline_target:.2f} m flood threshold",
    )
    for ax, col, name, unit in zip(
        axes.flat,
        [*RELEASES, *LEVELS],
        [
            "Lake Ontario release",
            "Ottawa reservoir release",
            "Lake Ontario end level",
            "Lake St. Louis at Pointe-Claire",
        ],
        ["m³/s", "m³/s", "m IGLD 1985", "m IGLD 1985"],
        strict=True,
    ):
        for arm in POLICIES:
            trace = data.xs(arm)[col].reindex(range(9, 25))
            if trace.notna().any():
                draw(ax, trace.index, trace, arm, markers=True)
        axes_style(ax, unit)
        ax.set_title(name, loc="left", fontsize=11, weight="bold")
        ax.set_xticks([10.5, 14.5, 18.5, 22.5], ["Mar", "Apr", "May", "Jun"])
        ax.set_xlim(8.5, 24.5)
    for level_axis in axes[1]:
        level_axis.legend(
            loc="upper left",
            bbox_to_anchor=(0, -0.17),
            borderaxespad=0,
            borderpad=0,
            frameon=False,
            fontsize=10,
        )
    return save(
        fig,
        output,
        f"spring_flood_replay_{year}",
        "Ottawa releases are simulated with measured Carillon monthly flow as input."
        if carillon
        else "Ottawa releases come from the modeled reservoir.",
    )


def release_comparison(periods, historical, board_csv, output):
    """Compare official weekly flows and simulated quarter-monthly releases with observations."""
    board = (
        pd.read_csv(board_csv, parse_dates=["week_ending"]).set_index("week_ending").sort_index()
    )
    calendar = pd.read_csv(
        historical, usecols=["year", "quarter_month", "start"], parse_dates=["start"]
    )
    rows = ["Official Plan 2014", *(POLICIES[arm][0] for arm in SIMULATED)]
    fig = Figure(figsize=(12, 8.7), facecolor=BG)
    fig.text(
        0.04,
        0.951,
        "Lake Ontario releases in the two flood years",
        size=21,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.04,
        0.919,
        "Each panel compares the real Lake Ontario release with a prescribed or simulated release.",
        color=MUTED,
    )
    axes = fig.subplots(len(rows), 2, sharex="col", sharey=True)
    fig.subplots_adjust(left=0.209, right=0.978, bottom=0.108, top=0.823, wspace=0.12, hspace=0.46)
    handles = [
        Line2D([], [], color=INK, lw=2.6, label="Real release"),
        Line2D([], [], color="#5b688b", ls="--", lw=1.8, label="Prescribed or simulated release"),
        Line2D(
            [],
            [],
            color="#b65c22",
            marker="o",
            ls="",
            label="Example of an authorized flood deviation",
        ),
    ]
    fig.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.032, 0.909), ncols=3, frameon=False
    )
    for col, year in enumerate(FLOODS):
        weekly = board.loc[str(year)]
        first_week = "2017-01-13" if year == 2017 else "2019-01-04"
        if not weekly.index.equals(pd.date_range(first_week, f"{year}-12-31", freq="W-FRI")):
            raise ValueError(f"Incomplete Board weekly observations in {year}")
        daily = pd.Timedelta(days=1)
        week_edges = (weekly.index - 6 * daily).append(weekly.index[-1:] + daily)
        by_period = periods.xs(year, level="year")[RELEASES[0]].unstack("arm").reindex(range(1, 49))
        starts = pd.DatetimeIndex(
            calendar[calendar.year == year].sort_values("quarter_month").start
        )
        end = pd.Timestamp(year + 1, 1, 1)
        period_edges = starts.append(pd.DatetimeIndex([end]))
        comparisons = [(week_edges, weekly.actual_m3_s, weekly.plan_m3_s, "#5b688b")]
        comparisons.extend(
            (period_edges, by_period[HISTORY], by_period[arm], POLICIES[arm][1])
            for arm in SIMULATED
        )
        for row, (edges, actual, policy, color) in enumerate(comparisons):
            ax = axes[row, col]
            if actual.isna().any() or policy.isna().any():
                raise ValueError(f"Missing {rows[row]} release in {year}")
            ax.stairs(actual, edges, baseline=None, color=INK, lw=2.4)
            ax.stairs(policy, edges, baseline=None, color=color, lw=1.8, ls="--")
            ax.set_title(
                f"Mean absolute gap   {(actual - policy).abs().mean():,.0f} m³/s",
                loc="right",
                size=8.5,
                color=MUTED,
                pad=3,
            )
            axes_style(ax, "")
            if col == 0:
                ax.text(
                    -0.44,
                    0.60,
                    rows[row],
                    transform=ax.transAxes,
                    color=INK,
                    size=10,
                    weight="bold",
                )
                if row < 2:
                    detail = ("Board prescription", "Rule-curve tracking")[row]
                    ax.text(-0.44, 0.38, detail, transform=ax.transAxes, color=MUTED, size=9)
        ax = axes[0, col]
        ax.set_title(str(year), loc="left", size=14, weight="bold")
        example = pd.Timestamp(f"{year}-06-23" if year == 2017 else f"{year}-08-16")
        ax.plot(example - 3 * daily, weekly.at[example, "actual_m3_s"], "o", color="#b65c22", ms=6)
        ax.set_xlim(pd.Timestamp(year, 1, 1), end - daily)
        ax.xaxis.set_major_locator(MonthLocator(bymonth=range(1, 13, 2)))
        ax.xaxis.set_major_formatter(DateFormatter("%b"))
    axes[0, 0].set_yticks([6000, 8000, 10000])
    axes[0, 0].yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    fig.text(
        0.04,
        0.073,
        "All flows in m³/s. The Board row uses weekly means. The other rows compare real and simulated releases over 48 quarter-months per year.",
        color=MUTED,
        size=9.4,
    )
    return save(
        fig,
        output,
        "lake_ontario_release_comparison",
        "The Board recorded major deviations of +600 m³/s in the week ending 23 June 2017 and +490 m³/s in the week ending 16 August 2019.",
    )


def percentage(table, years, arms):
    """Compare means on the exact same complete years, excluding zero baseline totals."""
    costs = table.cost.unstack("arm").reindex(years)
    matched = costs[list(arms)].dropna().index
    means = (
        table.loc[table.index.get_level_values("year").isin(matched), list(METRICS)]
        .groupby("arm")
        .mean()
    )
    return (means.divide(means.loc["rule_curve"].replace(0, np.nan)) - 1) * 100, len(matched)


def aggregate(annual, output):
    """Show signed cohort changes for all policies and a detailed Stackelberg scorecard."""
    fig = canvas(
        "Performance versus the Plan 2014 baseline",
        "Percentage change in mean annual score or impact under physical-only operation.",
        (14, 5.8),
    )
    axes = fig.subplots(1, 3, sharey=True)
    fig.subplots_adjust(left=0.18, right=0.985, top=0.73, bottom=0.22, wspace=0.10)
    cmap = LinearSegmentedColormap.from_list("impact", ["#7db6b1", "#f7f8f5", "#e4ac88"])
    cmap.set_bad("#e8eceb")
    for ax, (name, years) in zip(axes, COHORTS.items(), strict=True):
        changes, count = percentage(annual, years, POLICIES)
        matrix = changes.loc[[*SIMULATED[1:], HISTORY]].T
        adverse = matrix.copy()
        adverse.loc["hydropower_value"] *= -1
        ax.imshow(
            adverse, cmap=cmap, norm=TwoSlopeNorm(vmin=-25, vcenter=0, vmax=25), aspect="auto"
        )
        for (row, col), value in np.ndenumerate(matrix.to_numpy()):
            label = "—" if pd.isna(value) else f"{value:+.1f}%"
            ax.text(col, row, label, ha="center", va="center", fontsize=10, color=INK)
        ax.set_title(f"{name}  ·  {count} matched", fontsize=11, weight="bold")
        ax.set_xticks(
            range(len(matrix.columns)),
            ["Forecast-based\nMPC", "Stackelberg\nMPC", "Real\noperations"],
            fontsize=9,
        )
        ax.set_yticks(range(len(METRICS)), [x[0] for x in METRICS.values()])
        ax.tick_params(length=0, pad=5)
    benchmark = save(
        fig,
        output,
        "benchmark_aggregate",
        "Teal means improvement. Colors saturate at ±25%. Dashes mark unavailable impacts. Real operations use the same cost function as the simulations.",
    )
    fig = canvas(
        "Stackelberg MPC versus the Plan 2014 baseline",
        "Change in mean annual score or impact. Both policies use the same physical simulator.",
        (12, 6.5),
    )
    ax, values = fig.subplots(1, 2, sharey=True, gridspec_kw={"width_ratios": [1.05, 1]})
    fig.subplots_adjust(left=0.22, right=0.96, top=0.73, bottom=0.17, wspace=0.1)
    y = np.arange(len(METRICS))
    for j, ((name, years), color, marker) in enumerate(
        zip(COHORTS.items(), ["#ae5c38", "#526b8b", "#047f76"], ["D", "s", "o"], strict=True)
    ):
        changes, count = percentage(annual, years, ["rule_curve", "stackelberg_mpc"])
        series = changes.loc["stackelberg_mpc"]
        yj = y + (j - 1) * 0.2
        ax.hlines(yj, 0, series, color=color, lw=1.2)
        ax.scatter(series, yj, color=color, marker=marker, s=30)
        values.text(
            j, -0.65, f"{name}\n{count} years", ha="center", color=color, size=9, weight="bold"
        )
        for i, value in enumerate(series):
            values.text(j, i, f"{value:+.2f}%", ha="center", va="center", color=color)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(y, [x[0] for x in METRICS.values()])
    ax.set_ylim(len(y) - 0.45, -0.85)
    ax.set_xlabel("Change from baseline (%)")
    ax.grid(axis="x", color=GRID)
    values.set_xlim(-0.5, 2.5)
    values.axis("off")
    stackelberg = save(
        fig,
        output,
        "ontario_stackelberg_aggregate_performance",
        "Higher hydropower value is favorable. Lower values are favorable for the operating score, coastal impacts and boating cost.",
    )
    return benchmark, stackelberg


def flood_diagnostics(runs, annual, output):
    """Report actual completion and the worst realized threshold margin in each flood year."""
    fig = canvas(
        "How many policy runs finished the year?",
        "Each full replay executes 48 quarter-months. Flood targets enter the cost.",
        (11.5, 5.5),
    )
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.19, right=0.94, top=0.73, bottom=0.20, wspace=0.18)
    for ax, years in zip(axes, [FLOODS, YEARS], strict=True):
        subset = runs[runs.year.isin(years)]
        for i, arm in enumerate(SIMULATED):
            group = subset[subset.arm == arm]
            n = int(group.status.eq("completed").sum())
            ax.barh(i, n / len(group), height=0.55, color=POLICIES[arm][1], alpha=0.86)
            ax.text(n / len(group) + 0.02, i, f"{n}/{len(group)}", va="center", fontsize=10)
        ax.set_yticks(range(len(SIMULATED)), [POLICIES[a][0] for a in SIMULATED])
        ax.set_xlim(0, 1.24)
        ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.set_title(
            "2017 and 2019" if len(years) == 2 else "All 20 years",
            loc="left",
            weight="bold",
            fontsize=12,
        )
    axes[0].invert_yaxis()
    completion = save(
        fig,
        output,
        "hard_limit_completion",
        "Each policy runs once per year on the same historical water supplies.",
    )
    fig = canvas(
        "How close did each lake come to its flood target?",
        "Greatest annual exceedance of the quarter-month target. Positive values mean water rose above target.",
        (12, 6),
    )
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.73, bottom=0.19, wspace=0.16)
    for ax, year in zip(axes, FLOODS, strict=True):
        y = np.arange(len(POLICIES))
        worst = -100 * annual.xs(year).reindex(POLICIES)[MARGINS]
        for offset, column, label, color in zip(
            [-0.18, 0.18],
            MARGINS,
            ["Lake Ontario", "Pointe-Claire"],
            ["#377590", "#bf7246"],
            strict=True,
        ):
            ax.barh(y + offset, worst[column], height=0.32, color=color, label=label)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_yticks(y, [*SHORT[:-1], "Real water level"])
        ax.set_title(str(year), loc="left", weight="bold")
        ax.set_xlabel("Water level above target (cm)")
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    flood_years = annual.loc[list(FLOODS), MARGINS]
    all_worst = -100 * flood_years.loc[flood_years.index.get_level_values("arm").isin(POLICIES)]
    axes[0].set_xlim(min(0, all_worst.min().min()) - 2, max(0, all_worst.max().max()) * 1.08)
    axes[1].set_xlim(axes[0].get_xlim())
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper left", bbox_to_anchor=(0.062, 0.858), frameon=False, ncols=2
    )
    headroom = save(
        fig,
        output,
        "flood_case_headroom",
        "Lake Ontario uses its end-of-period level. The Pointe-Claire target follows the starting Lake Ontario level for each series.",
    )
    return completion, headroom


def main():
    """Validate the two evaluation cohorts, render every figure and record hashes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        required=True,
        help="Directory with events/ and reserved/ evaluations",
    )
    parser.add_argument(
        "--historical", type=Path, required=True, help="Verified historical quarter-month records"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs, annual, periods, hashes = prepare(args.results, args.historical)
    original_baseline = published_baseline(hashes)
    plan = json.loads((args.results / "events/plan.json").read_bytes())
    args.output.mkdir(parents=True, exist_ok=True)
    style()
    figures = [annual_plot(annual, metric, args.output, original_baseline) for metric in METRICS]
    figures.extend(macro_plot(periods, metric, args.output) for metric in METRICS)
    shoreline_target = plan["costs"]["ontario_flood_cap_m"]
    figures.extend(
        spring_plot(
            periods,
            year,
            args.output,
            shoreline_target,
            carillon=bool(plan["design"].get("carillon")),
        )
        for year in FLOODS
    )
    figures.extend(aggregate(annual, args.output))
    figures.extend(flood_diagnostics(runs, annual, args.output))
    board_csv = Path(__file__).resolve().parents[1] / "plot_inputs/board_weekly_outflows.csv"
    hashes["published/board_weekly_outflows.csv"] = digest(board_csv)
    figures.append(release_comparison(periods, args.historical, board_csv, args.output))
    manifest = {
        "native_commit": plan["upstream"]["commit"],
        "design": plan["design"],
        "hard_flood_checks": plan["hard_flood_checks"],
        "candidate_offsets_m3_s": plan["candidate_offsets_m3_s"],
        "mpc_first_release_offsets_m3_s": plan.get(
            "mpc_first_release_offsets_m3_s", plan["candidate_offsets_m3_s"]
        ),
        "ppo_seeds": plan["seeds"],
        "plotted_simulated_policies": list(SIMULATED),
        "inputs_sha256": hashes,
        "complete_runs": int(runs.status.eq("completed").sum()),
        "runs": len(runs),
        "mean_annual_costs": annual.cost.groupby("arm").mean().to_dict(),
        "original_baseline_flood_year_costs": original_baseline.loc[list(FLOODS)].to_dict(),
        "renderer_sha256": {
            name: digest(Path(__file__).with_name(name))
            for name in ("physical_plots.py", "physical_data.py", "plot_style.py")
        },
        "flood_year_costs": json.loads(
            annual.cost.unstack("arm")
            .loc[list(FLOODS)]
            .to_json(orient="index", double_precision=15)
        ),
        "figures_sha256": {path.name: digest(path) for path in figures},
    }
    (args.output / "physical_limits_manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
