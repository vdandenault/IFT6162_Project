# Lake Ontario–Ottawa reservoir control

How should Lake Ontario release water when the Ottawa River rises? This IFT-6162 project compares Plan 2014 with forecast-based and Stackelberg model predictive control (MPC) over 2001–2020, with a closer look at the 2017 and 2019 floods. The interactive website also shows a five-seed PPO comparison and lets readers vary the MPC stage-cost weights.

Vincent Dandenault, Nadine Mohamed and Daniel Martineau · Université de Montréal · Fall 2026

[Final poster](final_poster.pdf) · [Interactive website](https://vdandenault.github.io/IFT6162_Project/) · [Final results](RESULTS.md)

## Build the website

Use Node.js 24. The site builds from checked-in data and figures.

```sh
cd website
npm ci
node --run dev
```

[Local preview](http://127.0.0.1:1313/) · [Website build and export instructions](website/README.md)

## Reproduce the benchmark

The [coupled study](src/reservoir_control/experiments/final_coupled_study.py) uses the [study settings](configs/coupled.json) and the pinned LOSLR simulator and MetaMARL submodules. With Python 3.12 and uv, run the setup and tests from the repository root.

```sh
git submodule update --init
uv sync --locked --group ontario
uv run --locked --group ontario pytest
```

### Train and evaluate

Set `CARILLON_MONTHLY_HTML` to a local copy of the Board’s monthly discharge table. The five PPO seeds each train for 16,384 decisions using the 1969–1980 Carillon years. Use a fresh output directory for each run. [Board’s Carillon discharge table](https://www.ottawariver.ca/information/historical-data-summaries-water-levels-and-flows/ottawa-river-at-carillon/)

```sh
export CARILLON_MONTHLY_HTML="/path/to/carillon-monthly.html"
run_dir="results/physical-benchmark"

for seed in 123 124 125 126 127; do
  uv run --locked --group ontario python -m reservoir_control.experiments.final_coupled_study \
    --mode train --seed "$seed" --output "$run_dir/training/seed_$seed"
done

uv run --locked --group ontario python -m reservoir_control.experiments.final_coupled_study \
  --mode development --event-only --recovery peak_protected \
  --training-root "$run_dir/training" --output "$run_dir/evaluation/events"

uv run --locked --group ontario python -m reservoir_control.experiments.final_coupled_study \
  --mode reserved --recovery peak_protected \
  --training-root "$run_dir/training" --output "$run_dir/evaluation/reserved"
```

The two evaluation commands cover 2017 and 2019 and the other 18 benchmark years, respectively. To run a single policy, add `--controller rule_curve`, `--controller forecast_mpc`, `--controller stackelberg_mpc`, or `--controller ppo`. Only PPO needs the training checkpoints. [Forecast-based and Stackelberg MPC implementation](src/reservoir_control/controllers/mpc/forecast_and_stackelberg.py)

### Regenerate the figures

Use the verified `observed_quarter_months.csv` as the historical reference. This prepared gauge and discharge dataset is stored separately from the repository. The renderer checks both water balances and the operating costs, then writes the figures and their checksums to the run directory.

```sh
uv run --locked --group ontario python final_plots/reproduction/physical_plots.py \
  --results "$run_dir/evaluation" \
  --historical "/path/to/observed_quarter_months.csv" \
  --output "$run_dir/figures"
```

[Published figure manifest](final_plots/physical_limits_manifest.json) · [Website data export](website/README.md#reproduce-the-website-data)
