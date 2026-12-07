"""Five-feature seasonal LSTD terminal value for Lake Ontario."""

from copy import deepcopy

import numpy as np


def features(h, qm, xp=np):
    x = h - 75.0
    angle = 2.0 * xp.pi * (qm - 1) / 48.0
    return xp.stack((xp.ones_like(x), x, x * x, x * xp.sin(angle), x * xp.cos(angle)))


def terminal_cost(h, qm, theta, weight=1.0, xp=np):
    """Value relative to 75 m (the intercept cancels)."""
    theta = xp.asarray(theta)
    x = h - 75.0
    angle = 2.0 * xp.pi * (qm - 1) / 48.0
    return weight * (
        theta[1] * x
        + theta[2] * x * x
        + theta[3] * x * xp.sin(angle)
        + theta[4] * x * xp.cos(angle)
    )


class TerminalCost:
    """LSTD sufficient statistics; copy before branching into MPC."""

    n = 5

    def __init__(self, gamma=0.98, ridge=1e-6, condition_cap=3000):
        if not np.isfinite(condition_cap) or condition_cap <= 1:
            raise ValueError("Invalid LSTD condition cap")
        self.gamma = gamma
        self.ridge = ridge
        self.condition_cap = condition_cap
        self.A = np.zeros((self.n, self.n))
        self.b = np.zeros(self.n)
        self.count = 0

    def update(self, h, qm, cost, h_next, qm_next):
        phi = features(h, qm)
        phi_next = features(h_next, qm_next)
        self.A += np.outer(phi, phi - self.gamma * phi_next)
        self.b += phi * cost
        self.count += 1

    def fit(self):
        if self.count < 13:
            raise ValueError("Learner not ready")
        M = self.A + self.count * self.ridge * np.eye(self.n)
        U, s, Vt = np.linalg.svd(M, full_matrices=False)
        if s[0] <= 0 or not np.isfinite(s).all():
            raise ValueError("Invalid LSTD spectrum")
        floor = s[0] / self.condition_cap
        if s[-1] >= floor:
            theta = np.linalg.solve(M, self.b)
        else:
            theta = Vt.T @ ((U.T @ self.b) / np.maximum(s, floor))
        if not np.isfinite(theta).all():
            raise ValueError("Nonfinite LSTD coefficients")
        return theta

    def copy(self):
        return deepcopy(self)
