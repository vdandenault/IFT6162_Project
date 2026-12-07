"""Ottawa quadratic objective and exact QP condensation.

JAX adaptation of reservoir_control.systems.ottawa.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from reservoir_control.va_mpc.ottawa.dynamics import trajectory


def margins(x, d):
    """Normalized hard constraint margins: g(x) >= 0."""
    storage, _, _, downstream = trajectory(x, d)
    storage = storage[1:]

    return jnp.concatenate(
        (
            (d.smax[1:] - storage) / d.ss,
            (storage - d.smin[1:]) / d.ss,
            d.rmax / d.fs - x,
            x - d.rmin / d.fs,
            (d.capacity - downstream) / d.fs,
        )
    )


constraint_jacobian = jax.jit(jax.jacfwd(margins))


@dataclass(frozen=True)
class Sensitivity:
    release_jacobian: np.ndarray | None
    slon_jacobian: np.ndarray | None
    active_rows: tuple[int, ...]
    reason: str

    @property
    def valid(self):
        return self.release_jacobian is not None


def response_sensitivity(p, H, A, b, x, multipliers, *, active_tol=2e-6, dual_tol=2e-6, condition_cap=1e10):
    """Differentiate the optimal Ottawa response to Ontario release."""
    n = len(x)
    slack = b - A @ x
    active = np.flatnonzero(slack <= active_tol)
    B = A[active]
    rows = tuple(int(i) for i in active)

    def unavailable(reason):
        return Sensitivity(None, None, rows, reason)

    if not np.isfinite(slack).all() or slack.min() < -active_tol:
        return unavailable("Primal infeasibility")

    if not np.isfinite(multipliers).all():
        return unavailable("Nonfinite multipliers")

    if np.any(multipliers[active] <= dual_tol):
        return unavailable("Weakly active constraint")

    if len(active) and np.linalg.matrix_rank(B) != len(active):
        return unavailable("Dependent active constraints")

    # Downstream RHS derivative with respect to Ontario release.
    db = np.vstack((np.zeros((4 * n, n)), -np.eye(n) / p.flow_scale_m3_s))

    # Differentiate the active KKT system.
    K = np.block([[H, B.T], [B, np.zeros((len(active), len(active)))]])

    if np.linalg.cond(K) > condition_cap:
        return unavailable("Ill-conditioned KKT system")

    rhs = np.vstack((np.zeros((n, n)), db[active]))

    dr = np.linalg.solve(K, rhs)[:n] * p.flow_scale_m3_s

    return Sensitivity(dr, np.asarray(p.routing_matrix) @ dr, rows, "Regular active set")
