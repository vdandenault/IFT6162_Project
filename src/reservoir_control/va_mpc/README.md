# Value-Approximated Model Predictive Control (VA-MPC)

An implementation of value-approximated model predictive control for the Lake Ontario–St. Lawrence River system, with a bilevel extension for coordinated regulation with the Ottawa River.

## Method

VA-MPC optimizes a four-quarter-month release trajectory by minimizing weighted performance indicators and a learned terminal value:

$$
\min_{\mathbf{u}}
\sum_{k=0}^{H-1} \ell(x_k,u_k)
+ \hat V_\theta(x_H)
$$

subject to reservoir dynamics and analytical Bv7 regulatory constraints.

The terminal value is estimated using regularized least-squares temporal difference (LSTD) learning with five seasonal features.

The continuous optimization uses JAX automatic differentiation and SciPy's SLSQP solver. Optimized releases are evaluated using the native Bv7 implementation.

### Bilevel extension (BVA-MPC)

Ontario acts as the leader and anticipates Ottawa's optimal release response. Ottawa solves a constrained quadratic optimization problem, while Ontario accounts for the follower's response through implicit KKT differentiation.

Both controllers operate in a receding-horizon fashion.

## Code structure

| Module | Description |
|---|---|
| `loslr_controller.py` | Standalone VA-MPC |
| `bilevel_loslr_controller.py` | Bilevel VA-MPC |
| `ottawa_controller.py` | Ottawa follower optimization |
| `utils.py` | Shared utilities and forecast preparation |
| `loslr/` | Ontario dynamics, constraints, routing, performance indicators and terminal value |
| `ottawa/` | Ottawa dynamics, constraints and objectives |
| `run.py` | Historical evaluation and controller comparison |

## Usage

Run standalone VA-MPC:

```bash
uv run python -m reservoir_control.va_mpc.run \
    --years 2010 2011 2014 2017 2018 2019 2020 \
    --output results/va_mpc
```

Run bilevel VA-MPC:

```bash
uv run python -m reservoir_control.va_mpc.run \
    --bilevel \
    --years 2010 2011 2014 2017 2018 2019 2020 \
    --output results/bva_mpc
```

Run the complete historical VA-MPC evaluation:

```bash
uv run python -m reservoir_control.va_mpc.run \
    --years $(seq 1902 2020) \
    --output results/va_mpc_historical
```

## Evaluation

Controllers are evaluated against Plan 2014 using cumulative realized performance indicator costs. Annual experiments are initialized independently from historical Plan 2014 states, with causal terminal-value learning.

Standalone VA-MPC comparisons use matched historical forcing. BVA-MPC additionally modifies downstream inflows through Ottawa's controlled releases.

## Reference

Native regulation, routing and performance indicator calculations are based on the [Lake Ontario–St. Lawrence River regulation optimization framework](https://github.com/ksemmendinger/loslr_regulation_optimization).