"""Draw the website's annual cost comparison from the checked benchmark totals."""

import numpy as np
from matplotlib.patches import Patch
from physical_data import FLOODS, PARTS, YEARS
from physical_plots import (
    PART_COLORS,
    POLICIES,
    SHORT,
    axes_style,
    canvas,
    draw,
    policy_legend,
    save,
    year_axis,
)
from plot_style import style


def website_cost_figure(annual, output):
    """Plot annual scores and the five contributions for the two flood years."""
    style()
    figure = canvas(
        "Annual operating cost", "Plan 2014 baseline, both MPCs and real operations", (12, 8.3)
    )
    grid = figure.add_gridspec(
        2, 2, left=0.11, right=0.97, top=0.76, bottom=0.17, hspace=0.55, wspace=0.38
    )
    trend = figure.add_subplot(grid[0, :])
    policy_legend(figure)
    for arm in POLICIES:
        scores = annual.xs(arm, level="arm").loc[list(YEARS), "cost"]
        draw(trend, YEARS, scores, arm, markers=True)
    axes_style(trend, "Objective points")
    year_axis(trend)

    flood_costs = annual.loc[(list(FLOODS), list(POLICIES)), :]
    max_cost = flood_costs.cost.max()
    for column, year in enumerate(FLOODS):
        panel = figure.add_subplot(grid[1, column])
        costs = flood_costs.xs(year).loc[list(POLICIES)]
        left = np.zeros(len(costs))
        for term, color in zip(PARTS, PART_COLORS, strict=True):
            panel.barh(SHORT, costs[term], left=left, color=color, height=0.58)
            left += costs[term].to_numpy()
        np.testing.assert_allclose(left, costs.cost, atol=1e-10)
        panel.invert_yaxis()
        panel.set_xlim(0, max_cost * 1.05)
        panel.set_title(f"{year} annual cost by term", loc="left", weight="bold", fontsize=11)
        panel.set_xlabel("Objective points")
        axes_style(panel, "")
    figure.legend(
        handles=[
            Patch(color=c, label=label)
            for c, label in zip(PART_COLORS, PARTS.values(), strict=True)
        ],
        loc="lower center",
        bbox_to_anchor=(0.52, 0.075),
        ncols=5,
        frameon=False,
        fontsize=9,
    )
    return save(
        figure,
        output,
        "cost",
        "Lower scores are better. Real operations use recorded releases and water levels.",
    )
