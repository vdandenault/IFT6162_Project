# Lake Ontario–Ottawa website

One Hugo Story page for the 2001–2020 physical-only evaluation, the 2017 and 2019 flood replays and the interactive Lake Ontario stage-weight experiment. Python exports the checked results, Hugo builds the page, and the browser draws the river figures with Chart.js.

## Preview

Use Node.js 24 LTS. After cloning the repository or pulling a changed `package-lock.json`, open macOS Terminal or Windows Command Prompt in the project repository and run

```sh
cd website
npm ci
```

In VS Code, open the project repository, select **04 - Website: preview Hugo Story** in Run and Debug, and press **F5**. Open the same address in every browser. Edits reload automatically. [Local website](http://127.0.0.1:1313/)

Profile 04 runs the package’s `dev` script on port 1313. If the preview is already running, reuse it. The red Stop button in VS Code ends the server. If another application owns port 1313, the Debug Console reports the conflict.

If your browser requests reduced motion, select **Animate section transitions** below the opening arrows to see the fades. The choice applies to that browser tab.

## Edit

| To change | Edit |
| --- | --- |
| Banner, spotlight introductions and next-section links | [data/story.yaml](data/story.yaml) |
| Opening finding and basin map | [banner.html](themes/hugo-story/layouts/_partials/banner.html) and [river-map.html](layouts/_partials/river-map.html) |
| Arrow scrolling and section fades | [story-motion.js](assets/js/story-motion.js) and [site.css](assets/css/site.css) |
| Flood context, Plan 2014, simulator links and study constraints | [overview.html](layouts/_partials/overview.html) |
| River and MPC equations, symbol lists and code links | [data/equations.yaml](data/equations.yaml) |
| Common river dynamics, release schedules and operating limits | [river-dynamics.html](layouts/_partials/river-dynamics.html) |
| Release policies and the benchmark’s shared Ottawa optimization | [planning-section.html](layouts/_partials/planning-section.html) and [controller-math.html](layouts/_partials/controller-math.html) |
| Physical dam limits, flood targets and measured exposure | [flood-limits.html](layouts/_partials/flood-limits.html) and [export_physical.py](tools/export_physical.py) |
| May 2017 figure data and captions | [river-figure.html](layouts/_partials/river-figure.html) |
| Historical four-policy figures, coastal impacts, hydropower and boating | [study-figures.html](layouts/_partials/study-figures.html) and the [physical-only figure manifest](../final_plots/physical_limits_manifest.json) |
| Diagram of the two flows entering Lake St. Louis | [confluence-figure.html](layouts/_partials/confluence-figure.html) |
| River charts and their pointer and keyboard controls | [river-figures.js](assets/js/river-figures.js) |
| All page, map and chart colors | [assets/css/theme.css](assets/css/theme.css) |
| River chart placement and shared controls | [river-replay.html](layouts/_partials/river-replay.html) and [replay-controls.html](layouts/_partials/replay-controls.html) |
| Performance versus Plan 2014, tradeoffs and verification | [physical-replay.json](static/physical-replay.json), [study-scorecard.html](layouts/_partials/study-scorecard.html) and [replay.html](layouts/_partials/replay.html) |
| Full-year replay charts and interactions | [charts.js](assets/js/charts.js) and [replay.js](assets/js/replay.js) |
| Stage-cost controls, closed-loop charts and data table | [stage-weights.html](layouts/_partials/stage-weights.html) and [stage-weights.js](assets/js/stage-weights.js) |
| Five choices for each weight, two MPCs, both flood years | [stage_weights.py](tools/stage_weights.py) |
| Simulation and website technologies | [technology.html](layouts/_partials/technology.html) |

Hugo typesets the LaTeX at build time using its built-in KaTeX renderer. Edit an equation as you would in Overleaf, without the surrounding display delimiters. Each topic takes its heading, equation and symbol list from one entry in `equations.yaml`. Each river’s stage and terminal costs appear with its model. All four benchmark policies are evaluated with the same Lake Ontario operating costs. The Plan 2014 baseline selects the feasible schedule whose first release is closest to the official rule request. Forecast-based and Stackelberg MPC minimize predicted operating costs. PPO learns from realized costs. The Release policies section opens with the Ottawa optimization shared by the four benchmark policies. Plan 2014, forecast-based MPC, Stackelberg MPC and PPO appear first. The two supplementary value-approximation policies follow. The two cost-based methods display the same stage and terminal objective with their respective Ottawa arrival forecasts. Their common symbol key is defined once in the YAML. The two adapted Story templates are under [themes/hugo-story](themes/hugo-story/LICENSE.md). The map and photographs credit their sources in their captions. The Technology section groups the theme attribution with the font and chart licenses.

The baseline graphs show Lake Ontario release and level, then Ottawa release and end storage. Forecast-based MPC, Stackelberg MPC and PPO each have a five-chart replay against that same baseline. They use the same fields, axes, year and quarter-month cursor. The Ottawa reservoir model reports stored volume in billion m³. The May 2017 water-balance examples appear under **How we checked the numbers**. Play draws one quarter-month every 150 ms, starting in January.

**Physical limits and flood targets** compares measured levels at both shorelines with the physical-only Plan 2014 simulation, forecast-based MPC, Stackelberg MPC and the five-seed PPO mean. **Model outcomes** gives the annual operating scores and lets readers change the four stage-cost weights for the two flood springs.

Beside the confluence equation, arrows show Lake Ontario’s current release and the arriving Ottawa release entering Lake St. Louis. The caption accounts for the remaining inflow. In the verification details, the two May 2017 figures compare Lake Ontario rise and Ottawa storage side by side. They stack on narrow screens.

Each equation header groups its source links on the right. **View code** opens the calculation. **Parameters** opens the configuration lines for the displayed weights or bounds. Team code links open `main`. If a calculation moves, update its path and line range. The rule curve and Pointe-Claire gauge equation cite the original simulator. Each replay records the revisions used for its numbers.

## Check and build

```sh
node --run lint
node --test
node --run build
```

Lint runs ESLint and Stylelint. Hugo writes the static page and assets to `public/`.

## GitHub Pages

### Deploy from a branch

Keep the Hugo source on `main`. To prepare a release, run the following from the `website/` directory of a clean checkout with the locked dependencies installed.

```sh
node --run lint
node --run build -- --panicOnWarning --baseURL https://vdandenault.github.io/IFT6162_Project/
```

Compare the build in `public/` with the files on `website_pages`. Publish the contents of a fresh build at the root of `website_pages` alongside an empty `.nojekyll`. Omit the archived `replay.json` and pilot inflow banks. The repository’s **Settings → Pages** source is **Deploy from a branch → website_pages → /(root)**. After pushing, check a section link on the [published site](https://vdandenault.github.io/IFT6162_Project/#stage-weights).

## Reproduce the website data

The checked JSON and figures ship with the repository. To rebuild them, use the study's Python environment and run these commands from the repository root. The November 30 run was verified against the figure gallery at `a04da81`. A later revision changed the legends on the two spring plots. The first command checks out the matching gallery alongside your repository. Replace `RUN` with the verified run folder containing `evaluation/`, `verification.json` and `annual_cost_components.csv`. Replace `HISTORY.csv` with the scored historical quarter-month record. [Benchmark reproduction](../final_plots/README.md#reproduce-the-physical-only-figures)

```sh
git worktree add --detach ../IFT6162_Project-benchmark a04da81a55d81d4d4c999bada037d9110be7e756
python website/tools/export_physical.py ../IFT6162_Project-benchmark RUN HISTORY.csv website/static
```

The exporter checks the saved trajectories and annual costs. It copies 16 figures from the study gallery and draws the website's annual cost figure from the same verified totals. The figure compares the simulated baseline, forecast-based MPC, Stackelberg MPC and real operations. The scorecard and interactive river replays also show the five-seed PPO mean. Figure checksums are in [physical-replay.json](static/physical-replay.json).

To rebuild the weight explorer, use the Python environment with the project's `reservoir_control` package installed. Set `CARILLON_MONTHLY_HTML` to your local copy of the Board's monthly Carillon table and run this command from the repository root. [Carillon monthly discharge](https://www.ottawariver.ca/information/historical-data-summaries-water-levels-and-flows/ottawa-river-at-carillon/)

```sh
python website/tools/stage_weights.py RUN/evaluation/events website/static/experiments
```

Each controller and year has 625 weight combinations. The exporter checks the study-weight trajectories against the benchmark. Each score uses the same selected weights for all three spring paths and includes the March release when calculating the first release change in April. At Pointe-Claire the chart subtracts each path's own target from its water level.

The [original cost figure](../final_plots/cost.png) is in the figure gallery. For the pilot inflow experiment, see “Earlier experiments” in `git show d61fb105c25e6dffe446fc9c880104d847d5b0e1:website/README.md`.

## Seasonal H4 experiment

Both MPCs used monthly Lake Ontario ceilings and quarter-monthly Pointe-Claire targets. With Ottawa storage targets of 1.5 billion m³ on April 1 and 3.5 billion m³ on May 1, both completed 2017 and 2019. In 2020 both stopped on February 1. The archived report and manifest give the settings and results for all 20 years.

```sh
git fetch origin hard-constraints-test
git show b38e22356616a082a9678ebe30a4a1de4dfe0cc4:final_plots/README.md
git show b38e22356616a082a9678ebe30a4a1de4dfe0cc4:final_plots/physical_limits_manifest.json
```
