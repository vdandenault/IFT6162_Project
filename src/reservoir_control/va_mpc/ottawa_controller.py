"""Ottawa MPC and implicit differentiation of its optimal response.

Source: reservoir_control.systems.ottawa and original BVAMPC.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from reservoir_control.systems.ottawa.hard_follower import (
    FollowerTolerances,
    HardFollowerResult,
    solve_hard_follower,
)
from reservoir_control.va_mpc.ottawa.constraints import Sensitivity, response_sensitivity
from reservoir_control.va_mpc.ottawa.objective import prepare, qp_arrays
from reservoir_control.va_mpc.utils import enable_x64


@dataclass(frozen=True)
class ShootingPlan:
    result: HardFollowerResult
    slon_m3_s: np.ndarray | None = None
    arrivals_m3_s: np.ndarray | None = None
    multipliers: np.ndarray | None = None
    sensitivity: Sensitivity | None = None

    @property
    def success(self):
        return self.result.success


class RecedingHorizonShooting:
    def __init__(self, tolerances=FollowerTolerances()):
        self.tolerances = tolerances

    def plan(self, p, *, differentiate=True):
        """Solve Ottawa's QP conditional on Ontario's releases."""
        result = solve_hard_follower(p, self.tolerances)

        if not result.success:
            return ShootingPlan(result)

        # Route optimal releases.
        r = np.asarray(result.release_m3_s)
        arrivals = p.routing_matrix @ r + p.in_transit_contribution_m3_s
        slon = arrivals + p.other_downstream_m3_s

        if not differentiate:
            return ShootingPlan(result, slon, arrivals)

        dual, sensitivity = self.differentiate(p, r)

        return ShootingPlan(result, slon, arrivals, dual, sensitivity)

    def differentiate(self, p, r):
        """Implicit differentiation of the active KKT system."""
        with enable_x64(True):
            H, g, A, b = map(np.asarray, qp_arrays(prepare(p)))

        x = r / p.flow_scale_m3_s
        slack = b - A @ x
        active = np.flatnonzero(slack <= 2e-6)
        dual = np.zeros(len(b))

        try:
            # Recover active Lagrange multipliers.
            if len(active):
                dual[active], _ = nnls(A[active].T, -(H @ x + g))

            # Verify stationarity and complementary slackness.
            residual = np.r_[H @ x + g + A.T @ dual, dual * slack]

            if (
                not np.isfinite(residual).all()
                or np.max(np.abs(residual)) > self.tolerances.normalized_kkt
            ):
                raise ValueError("Invalid KKT point")

            return dual, response_sensitivity(p, H, A, b, x, dual)

        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            return None, Sensitivity(None, None, tuple(map(int, active)), str(exc))
