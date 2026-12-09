# Final results

Stackelberg MPC reduced mean annual operating cost by **74.1%** relative to simulated Plan 2014 over 2001–2020. Forecast-based MPC reduced it by **73.4%**. The comparison uses the same annual starts for the simulated policies, quarter-month decisions, native ice and dam-head limits, and both shoreline flood targets as cost penalties. The site shows real operations scored from measured releases and levels, and PPO averaged across five seeds. [Final poster](final_poster.pdf) · [Website scorecard](https://vdandenault.github.io/IFT6162_Project/#replay) · [Verified replay data](website/static/physical-replay.json)

| Policy or reference | 20-year annual mean | 2017 annual cost | 2019 annual cost |
| ------------------- | ------------------: | ---------------: | ---------------: |
| Plan 2014 baseline  |               0.155 |            0.148 |            1.683 |
| Forecast-based MPC  |               0.041 |            0.167 |            0.136 |
| Stackelberg MPC     |               0.040 |            0.167 |            0.122 |
| PPO, five-seed mean |               0.502 |            2.489 |            0.401 |
| Real operations     |               0.168 |            1.089 |            1.441 |

The two MPCs released the same flow on all 48 dates in 2017. In 2019, their Lake Ontario releases differed on 30 of 48 dates and Ottawa's releases matched. Real operations scored 38.2% above simulated Plan 2014 across the two flood years and 8.1% above it across all 20 years. The benchmark verified 160 completed runs across the four simulated policies, including 100 PPO runs. [Spring 2017 figure](website/static/physical-figures/spring_flood_replay_2017.png) · [Spring 2019 figure](website/static/physical-figures/spring_flood_replay_2019.png) · [Annual costs](website/static/physical-figures/cost.png)

The flood-year release comparison puts the Board’s weekly Plan 2014 prescription and recorded releases alongside the three simulated policies’ quarter-month releases. The difference between releases measures agreement with operators’ decisions. The operating score measures water levels and release changes. [Release comparison](website/static/physical-figures/lake_ontario_release_comparison.png) · [Board weekly data](final_plots/plot_inputs/board_weekly_outflows.csv)

## Hard flood constraints

With the 75.50 m Lake Ontario ceiling checked each quarter-month, both MPCs completed 13 of 48 periods in 2017 and 17 of 48 in 2019 before running out of feasible candidate schedules. Using the seasonal H4 ceiling on monthly mean Lake Ontario levels and lowering the Ottawa storage targets to 1.5 billion m³ on April 1 and 3.5 billion m³ on May 1, both completed both flood years and 19 of 20 years overall. Both stopped on February 1 in 2020. The spring targets were chosen using the two flood years. [H4 settings and evidence](website/README.md#seasonal-h4-experiment)

## Scope of the findings

Each MPC tests 81 adjustments in 100 m³/s steps around the current Plan 2014 request, from −4,000 to +4,000 m³/s. The physical-only benchmark uses the native ice limits and 22.5 m minimum dam head. The Plan 2014 F-limit and the 12,000 m³/s combined-flow ceiling are disabled in this benchmark. [Execution code](src/reservoir_control/experiments/fixed_schedule_replay.py)

Monthly Carillon discharge serves as a proxy for inflow into a model that pools 13 Ottawa reservoirs, with 12.515 billion m³ of capacity and a 9,217 m³/s outlet cap. The model sends 45% of the previous quarter-month's Ottawa outlet flow to Lake St. Louis and adds 4.5% of the archived non-Ontario inflow as background flow. With measured Lake Ontario releases, the model placed the spring Pointe-Claire peak 13 cm above the gauge in 2017 and 14 cm above it in 2019. Coastal impacts, boating costs and hydropower value are simulator estimates. [Benchmark settings](configs/coupled.json) · [Figure manifest](final_plots/physical_limits_manifest.json)

The poster also reports a supplementary value-approximation comparison using performance-indicator costs. Stackelberg had the lowest such cost with smooth Galerkin approximation in both flood cases. The value-approximation comparisons use different inflows, initial conditions, capacities and forecast rules across the reported curves. [Final poster](final_poster.pdf) · [Website formulation](https://vdandenault.github.io/IFT6162_Project/#bva-mpc-formulation)
