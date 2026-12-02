"""Contact particle filter on a sampled end-effector surface (one filter per jaw / finger / palm)."""

from __future__ import annotations

import numpy as np

from svc.robots.surface import SurfaceSet


class SurfaceParticleFilter:
    def __init__(self, surface: SurfaceSet, n_particles: int, rng: np.random.Generator,
                 p_hop: float = 0.5, hops: int = 2, p_reinit: float = 0.02, resample_ess: float = 0.5):
        self.s, self.n, self.rng = surface, n_particles, rng
        self.p_hop, self.hops, self.p_reinit, self.resample_ess = p_hop, hops, p_reinit, resample_ess
        self.reset()

    def reset(self) -> None:
        self.idx = self.rng.integers(self.s.n, size=self.n)
        self.logw = np.full(self.n, -np.log(self.n))

    @property
    def w(self) -> np.ndarray:
        return np.exp(self.logw)

    def predict(self) -> None:
        """Random walk on the surface graph (re-projection is implicit) plus a few fresh particles,
        so the filter can follow a contact that jumps to another part of the surface."""
        for _ in range(self.hops):
            hop = self.rng.random(self.n) < self.p_hop
            k = self.rng.integers(self.s.neighbors.shape[1], size=hop.sum())
            self.idx[hop] = self.s.neighbors[self.idx[hop], k]
        fresh = self.rng.random(self.n) < self.p_reinit
        self.idx[fresh] = self.rng.integers(self.s.n, size=fresh.sum())

    def update(self, loglik: np.ndarray) -> None:
        lw = self.logw + loglik
        lw -= lw.max()
        self.logw = lw - np.log(np.exp(lw).sum())
        if 1.0 / np.sum(self.w ** 2) < self.resample_ess * self.n:
            self._resample()

    def _resample(self) -> None:
        c = np.cumsum(self.w)
        c[-1] = 1.0
        u = (self.rng.random() + np.arange(self.n)) / self.n
        self.idx = self.idx[np.searchsorted(c, u)]
        self.logw = np.full(self.n, -np.log(self.n))

    def moments(self, points_world: np.ndarray):
        """Weighted mean and covariance of particle positions (world frame), points (n,3) per particle."""
        w = self.w
        mu = w @ points_world
        d = points_world - mu
        return mu, (w[:, None] * d).T @ d
