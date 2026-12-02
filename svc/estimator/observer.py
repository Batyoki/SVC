"""Generalized-momentum observer: a low-pass external-torque estimate without joint accelerations."""

from __future__ import annotations

import numpy as np


class MomentumObserver:
    """r(t) = K (p(t) - p(0) - ∫ (τ_known + Ṁq̇ - (Cq̇ + g) + r) ds),  ṙ = K(τ_ext - r).

    τ_known = k_t i + τ_passive - τ_friction. Uses Cᵀq̇ = Ṁq̇ - Cq̇, with Ṁ by finite difference,
    so only M(q) and the bias vector C q̇ + g from the simulator's dynamics routines are needed.

    r contains K·M·q̇ directly, so encoder velocity noise reaches it unfiltered (scaled by K·M: ~4 N m on a
    Panda base joint for 0.024 rad/s Dynamixel resolution). `filter_tau` > 0 adds a first-order low-pass on
    the output (`out`), which makes the observer second order; r itself stays the internal state.
    """

    def __init__(self, n: int, gain: float | np.ndarray, dt: float, filter_tau: float = 0.0):
        self.K = np.broadcast_to(np.asarray(gain, float), (n,)).copy()
        self.dt = dt
        self.n = n
        self.alpha = dt / (filter_tau + dt) if filter_tau > 0 else 1.0
        self.r = np.zeros(n)
        self.out = np.zeros(n)

    def reset(self, M: np.ndarray, qd: np.ndarray) -> None:
        self.p0 = M @ qd
        self.M_prev = M.copy()
        self.integral = np.zeros(self.n)
        self.r = np.zeros(self.n)
        self.out = np.zeros(self.n)

    def step(self, M: np.ndarray, qd: np.ndarray, tau_known: np.ndarray, bias: np.ndarray) -> np.ndarray:
        Mdot_qd = (M - self.M_prev) @ qd / self.dt
        self.integral += (tau_known + Mdot_qd - bias + self.r) * self.dt
        self.r = self.K * (M @ qd - self.p0 - self.integral)
        self.M_prev = M.copy()
        self.out = self.out + self.alpha * (self.r - self.out)
        return self.out
