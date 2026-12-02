"""Physics likelihood of a contact at a surface point: best friction-cone force explaining the residual.

e(x) = min_{f ∈ FC(n_x, μ)} || Σ_r^{-1/2} (r - J(x)ᵀ f) ||²,  L(x) ∝ exp(-e(x)/2).
The cone is linearised into m edges, f = D λ with λ ≥ 0, and the batched NNLS is solved with FISTA.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def tangent_basis(n: np.ndarray):
    """Two unit tangents per normal, (N,3) each, right-handed with n."""
    a = np.where(np.abs(n[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    t1 = np.cross(n, a)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    return t1, np.cross(n, t1)


def cone_edges(normals: np.ndarray, mu: float, m: int) -> np.ndarray:
    """Edges of the linearised friction cone of forces the environment can apply to the robot.

    `normals` point out of the robot surface, so admissible forces push inward: -n + μ t. Returns (N,3,m).
    """
    t1, t2 = tangent_basis(normals)
    th = 2 * np.pi * np.arange(m) / m
    D = (-normals[:, :, None] + mu * (t1[:, :, None] * np.cos(th) + t2[:, :, None] * np.sin(th)))
    return D / np.linalg.norm(D, axis=1, keepdims=True)


@dataclass
class ConeFit:
    err: np.ndarray       # (N,) weighted squared residual after the best admissible force
    force: np.ndarray     # (N,3) best force [N], world frame
    tau: np.ndarray       # (N,n) joint torque explained by that force


def fit_cone_forces(r: np.ndarray, Jp: np.ndarray, normals: np.ndarray, sigma: np.ndarray,
                    mu: float = 0.6, m: int = 6, ridge: float = 1e-6, iters: int = 80) -> ConeFit:
    """Batched over N candidate points. r: (n,), Jp: (N,3,n), normals: (N,3), sigma: (n,) residual std."""
    D = cone_edges(normals, mu, m)                        # (N,3,m)
    A = np.einsum("nkj,nkm->njm", Jp, D)                  # (N,n,m) torque per unit edge force
    w = 1.0 / sigma
    Aw, rw = A * w[None, :, None], r * w
    Q = np.einsum("njm,njl->nml", Aw, Aw) + ridge * np.eye(m)
    c = np.einsum("njm,j->nm", Aw, rw)
    L = np.linalg.eigvalsh(Q)[:, -1:] + 1e-12             # Lipschitz constant per problem

    lam = np.zeros_like(c)
    y, t = lam.copy(), 1.0
    for _ in range(iters):
        g = np.einsum("nml,nl->nm", Q, y) - c
        lam_new = np.maximum(0.0, y - g / L)
        t_new = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        y = lam_new + ((t - 1) / t_new) * (lam_new - lam)
        lam, t = lam_new, t_new

    tau = np.einsum("njm,nm->nj", A, lam)
    err = np.sum(((r[None] - tau) * w) ** 2, axis=1)
    return ConeFit(err, np.einsum("nkm,nm->nk", D, lam), tau)
