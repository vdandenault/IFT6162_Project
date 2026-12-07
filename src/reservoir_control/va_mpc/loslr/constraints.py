"""Explicit operational constraints for VA-MPC.

Operational limit equations (I, L, M, J, F) are adapted from the
original Plan 2014 Bv7 implementation and expressed as inequalities.

Reference:
https://github.com/ksemmendinger/loslr_regulation_optimization
Source: functions/limits/Bv7.py
"""

import jax
import jax.numpy as jnp

from reservoir_control.systems.loslr.physics import DATUM, FLOW_SCALE, PREPROJECT_SLOPE
from reservoir_control.va_mpc.loslr.dynamics import rollout

CONSTRAINT_NAMES = ("I", "L", "M", "J-", "J+", "F", "Q")
N_CONSTRAINTS = len(CONSTRAINT_NAMES)


def i_limit(h, ice, ice_prev, qm, r):
    """Ice stability: maximum discharge."""
    k = h - 0.03
    q = 22.9896 * (k - 62.40) ** 2.2381 * ((k - 71.80) / r) ** 0.387 * 0.10

    q = jnp.where(ice == 1, jnp.minimum(q, 943.0), q)
    q = jnp.where((ice == 0) & (ice_prev == 1), jnp.minimum(q, 991.0), q)

    unstable = (ice == 2) | (ice_prev == 2)
    active = unstable | (ice == 1) | (qm < 13) | (qm > 47)

    q = jnp.where(unstable, 623.0, q)
    q = jnp.where(active, q, 0.0)

    return q, q != 0.0


def l_limit(h, qm, r):
    """Navigation and channel capacity: maximum discharge."""
    navigation = jnp.select(
        [
            h <= 74.22,
            h <= 74.34,
            h <= 74.54,
            h <= 74.70,
            h <= 75.13,
            h <= 75.44,
            h <= 75.70,
            h <= 76.00,
        ],
        [
            595.0,
            595.0 + 133.3 * (h - 74.22),
            611.0 + 910.0 * (h - 74.34),
            793.0 + 262.5 * (h - 74.54),
            835.0 + 100.0 * (h - 74.70),
            878.0 + 364.5 * (h - 75.13),
            991.0,
            1020.0,
        ],
        default=1070.0,
    )

    k = h - 0.03
    minimum = 72.60 - jnp.maximum(74.20 - h, 0.0)

    longsault = 2.29896 * (k - 62.40) ** 2.2381 * ((k - minimum) / r) ** 0.387
    capacity = 747.2 * (h - 69.10) ** 1.47 / FLOW_SCALE

    seasonal = jnp.where((qm >= 13) & (qm <= 47), jnp.minimum(navigation, longsault), 1150.0)

    return jnp.minimum(seasonal, capacity)


def m_limit(h, slon):
    """Downstream low-water protection: minimum discharge."""
    s = slon * 0.1

    return jnp.select(
        [h > 74.20, h > 74.10, h > 74.00, h > 73.60],
        [680.0 - s, 650.0 - s, 620.0 - s, 610.0 - s],
        default=PREPROJECT_SLOPE * jnp.maximum(h - DATUM, 0.0) ** 1.5,
    )


def j_limit(h, qp, ice, ip):
    """Discharge stability: maximum increase and decrease."""
    delta = jnp.where((h > 75.20) & (ice == 0) & (ip < 2), 142.0, 70.0)
    return qp - 70.0, qp + delta


def f_limit(h, slon, r):
    """Downstream flood protection: maximum discharge."""
    c = jnp.select(
        [h < 75.30, h < 75.37, h < 75.50, h < 75.60],
        [11523.848, 11885.486, 12362.610, 12622.784],
        default=12922.906,
    )
    return (c / r - slon) / FLOW_SCALE


def constraint_margins(h, hn, q, qp, slon, ice, ip, qm, lr, pr):
    """One quarter-month of margins, in CONSTRAINT_NAMES order.

    h and hn are start/end levels; q and qp are current/previous releases.
    """
    ice_max, active = i_limit(h, ice, ip, qm, lr)
    channel_max = l_limit(hn, qm, lr)
    downstream_min = m_limit(hn, slon)
    release_min, release_max = j_limit(hn, qp, ice, ip)
    flood_max = f_limit(h, slon, pr)

    return jnp.stack(
        [
            jnp.where(active, ice_max - q, 1.0),  # I (inactive: positive margin)
            channel_max - q,  # L
            q - downstream_min,  # M
            q - release_min,  # J-
            release_max - q,  # J+
            flood_max - q,  # F
            q,  # Q
        ]
    )


@jax.jit
def constraints(u, *physics):
    """Flatten all horizon margins in quarter-month order for SLSQP."""
    # September state is used by native execution, not these inequalities.
    h0, q0, ice0, nts, slon, ice, qm, lr, pr, _, _ = physics

    q = u / FLOW_SCALE
    h_end = rollout(u, h0, nts)
    h_start = jnp.concatenate([jnp.atleast_1d(h0), h_end[:-1]])
    q_prev = jnp.concatenate([jnp.atleast_1d(q0), q[:-1]])
    ice_prev = jnp.concatenate([jnp.atleast_1d(ice0), ice[:-1]])

    return jax.vmap(constraint_margins)(
        h_start, h_end, q, q_prev, slon, ice, ice_prev, qm, lr, pr
    ).ravel()


constraint_jacobian = jax.jit(jax.jacfwd(constraints))


@jax.jit
def kkt_residual(u, lam, grad_J, *physics):
    """Stationarity and Fischer–Burmeister complementarity for g(u) >= 0."""
    g = constraints(u, *physics)
    Dg = constraint_jacobian(u, *physics)

    stationarity = grad_J - Dg.T @ lam
    complementarity = jnp.hypot(lam, g) - lam - g

    return jnp.concatenate([stationarity, complementarity])
