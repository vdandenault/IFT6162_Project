"""Ottawa quadratic objective and exact QP condensation.

JAX adaptation of reservoir_control.systems.ottawa.
"""

import jax.numpy as jnp


def trajectory(x, d):
    """Storage, routed arrivals, SLON and total downstream flow."""
    release = x * d.fs
    end = d.initial + jnp.cumsum(d.dt * (d.inflow - release))
    storage = jnp.concatenate((jnp.atleast_1d(d.initial), end))
    arrivals = d.routing @ release + d.transit
    slon = arrivals + d.background
    return storage, arrivals, slon, d.ontario + slon
