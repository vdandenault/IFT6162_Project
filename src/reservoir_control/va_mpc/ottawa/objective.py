"""Ottawa quadratic objective and exact differentiable QP condensation.

JAX adaptation of reservoir_control.systems.ottawa.
"""

from collections import namedtuple

import jax
import jax.numpy as jnp

from reservoir_control.systems.ottawa.hard_follower import validate_problem
from reservoir_control.va_mpc.ottawa.constraints import margins
from reservoir_control.va_mpc.ottawa.dynamics import trajectory

Data = namedtuple(
    "Data",
    "initial previous inflow ontario background routing transit capacity "
    "smin smax rmin rmax starget rtarget dt ss fs weights",
)


def prepare(p):
    """Validate native inputs and convert them to JAX arrays."""
    d = validate_problem(p)

    return Data(
        *map(
            lambda x: jnp.asarray(x, dtype=jnp.float64),
            (
                p.initial_storage_m3,
                p.previous_release_m3_s,
                d["net_inflow_m3_s"],
                d["ontario_executable_release_m3_s"],
                d["other_downstream_m3_s"],
                d["routing_matrix"],
                d["in_transit_contribution_m3_s"],
                d["downstream_capacity_m3_s"],
                d["storage_minimum_m3"],
                d["storage_maximum_m3"],
                d["release_minimum_m3_s"],
                d["release_maximum_m3_s"],
                d["storage_target_m3"],
                d["release_target_m3_s"],
                d["duration_seconds"],
                p.storage_scale_m3,
                p.flow_scale_m3_s,
                (p.weights.storage, p.weights.release, p.weights.change, p.weights.terminal),
            ),
        )
    )


def objective(x, d):
    """Storage tracking, release tracking and release smoothing."""
    storage, _, _, _ = trajectory(x, d)
    s = (storage[1:] - d.starget[1:]) / d.ss
    r = x - d.rtarget / d.fs
    dr = jnp.diff(jnp.concatenate((jnp.atleast_1d(d.previous / d.fs), x)))
    ws, wr, wd, wt = d.weights
    return ws * (s @ s) + wr * (r @ r) + wd * (dr @ dr) + wt * s[-1] ** 2


objective_value_and_grad = jax.jit(jax.value_and_grad(objective))


@jax.jit
def qp_arrays(d):
    """Exact QP: min 0.5*x'Hx + g'x, subject to Ax <= b."""
    x = jnp.zeros_like(d.inflow)
    H = jax.hessian(objective)(x, d)
    g = jax.grad(objective)(x, d)
    A = -jax.jacfwd(margins)(x, d)
    b = margins(x, d)
    return H, g, A, b
