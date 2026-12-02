"""Online joint-friction identification from contact-free motion.

The nominal model's friction is wrong on a real (or domain-randomised) robot, and that error is the largest
term in the residual of geared servos (VX300s elbow: ~0.9 N m). While a joint slides, the error is
    d_j = -Δf_c,j tanh(q̇_j/ε) - Δb_j q̇_j = φ_jᵀ θ_j,
so a per-joint recursive least-squares fit on steps without a detected contact recovers θ_j, and adding
φᵀθ̂ to τ_known removes it. Inside the stiction band (|q̇| ≲ ε) friction is anywhere in ±f_s and cannot be
identified; those steps are skipped here and covered by the larger stationary σ in the likelihood. Steps at a
joint limit are skipped too: the limit's constraint torque is not in the model and would be fitted as friction
(the VX300s gripper spends ~7% of its free motion against a travel stop).
"""

from __future__ import annotations

import numpy as np


class FrictionID:
    def __init__(self, n: int, vel_eps: float, observer_gain: float, dt: float, forget: float = 0.9995,
                 min_speed: float = 2.0, prior_std: tuple[float, float] = (1.0, 1.0),
                 ranges: np.ndarray | None = None, limit_margin: float = 0.005, mask: np.ndarray | None = None):
        self.n, self.eps, self.dt = n, vel_eps, dt
        self.mask = np.ones(n, bool) if mask is None else np.asarray(mask, bool)   # joints that are identified
        self.ranges, self.limit_margin = ranges, limit_margin
        self.K = observer_gain
        self.forget, self.min_speed = forget, min_speed
        self.P0 = np.diag(np.square(prior_std))
        self.reset()

    def reset(self) -> None:
        self.theta = np.zeros((self.n, 2))                 # (Δf_c, Δb) per joint
        self.P = np.repeat(self.P0[None], self.n, 0)
        self.phi_f = np.zeros((self.n, 2))
        self.n_updates = np.zeros(self.n, int)

    def regressor(self, qd: np.ndarray) -> np.ndarray:
        return np.stack([-np.tanh(qd / self.eps), -qd], -1)

    def correction(self, qd: np.ndarray) -> np.ndarray:
        """Identified friction error, to be added to τ_known."""
        return np.einsum("jk,jk->j", self.regressor(qd), self.theta)

    def update(self, qd: np.ndarray, r_raw: np.ndarray, free: bool, q: np.ndarray | None = None) -> None:
        """r_raw: residual of an observer WITHOUT the correction; it is a K-low-passed version of the
        disturbance, so the regressor gets the same low-pass before the fit."""
        phi = self.regressor(qd)
        self.phi_f += self.K * self.dt * (phi - self.phi_f)
        if not free:
            return
        ok = self.mask & (np.abs(qd) > self.min_speed * self.eps)
        if q is not None and self.ranges is not None:
            ok &= (q > self.ranges[:, 0] + self.limit_margin) & (q < self.ranges[:, 1] - self.limit_margin)
        for j in np.flatnonzero(ok):
            x, P = self.phi_f[j], self.P[j]
            Px = P @ x
            g = Px / (self.forget + x @ Px)
            self.theta[j] += g * (r_raw[j] - x @ self.theta[j])
            self.P[j] = (P - np.outer(g, Px)) / self.forget
            self.n_updates[j] += 1
