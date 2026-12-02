"""Identifiability of a point contact from joint residuals: sensitivity, Fisher information, CRLB.

θ = (u, f) with u ∈ R² local surface coordinates along tangents (t1, t2) and f ∈ R³ the contact force.
τ_ext = Jp(x)ᵀ f with Jp(x) = Jp(o) - [x - o]× Jr, so ∂τ_ext/∂u_i = Jrᵀ (t_i × f) and ∂τ_ext/∂f = Jpᵀ.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from svc.estimator.likelihood import tangent_basis


def sensitivity(Jp: np.ndarray, Jr: np.ndarray, t1: np.ndarray, t2: np.ndarray, f: np.ndarray) -> np.ndarray:
    """G = [Jrᵀ(t1×f), Jrᵀ(t2×f), Jpᵀ], batched: Jp,Jr (N,3,n), t1,t2,f (N,3) -> (N,n,5)."""
    g1 = np.einsum("nkj,nk->nj", Jr, np.cross(t1, f))
    g2 = np.einsum("nkj,nk->nj", Jr, np.cross(t2, f))
    return np.concatenate([g1[..., None], g2[..., None], np.swapaxes(Jp, 1, 2)], axis=2)


@dataclass
class CRLB:
    cov_u: np.ndarray       # (N,2,2) bound on tangent-coordinate covariance [m²]
    cov_pos: np.ndarray     # (N,3,3) the same, lifted to world coordinates
    sigma_pos: np.ndarray   # (N,) sqrt(trace cov_pos) [m]
    rank: np.ndarray        # (N,) numerical rank of the (prior-free) Fisher information
    min_sv: np.ndarray      # (N,) smallest singular value of the whitened sensitivity


def crlb(G_list: list[np.ndarray], normals: np.ndarray, sigma_r: np.ndarray,
         prior_u_std: float = 0.03, prior_f_std: float = 20.0, normal_force_only: bool = False,
         rank_tol: float = 1e-3, tangents: tuple | None = None) -> CRLB:
    """Cramér–Rao bound on contact location, stacking one sensitivity per time step (motion helps).

    `G_list`: sensitivities (N,n,5) at several configurations for the same surface points.
    `normal_force_only`: f = -f_n n (frictionless prior), θ = (u, f_n) ∈ R³.
    `tangents` must be the (t1, t2) the sensitivities were built with (default: tangent_basis(normals)).
    The weak Gaussian prior keeps the bound finite where θ is unidentifiable; `rank` reports that case.
    """
    t1, t2 = tangents if tangents is not None else tangent_basis(normals)
    W = 1.0 / sigma_r ** 2
    I_sum = 0.0
    for G in G_list:
        if normal_force_only:
            fn = np.einsum("njk,nk->nj", G[..., 2:], -normals)
            G = np.concatenate([G[..., :2], fn[..., None]], axis=2)
        I_sum = I_sum + np.einsum("nja,j,njb->nab", G, W, G)
    p = I_sum.shape[-1]
    sv = np.sqrt(np.clip(np.linalg.eigvalsh(I_sum), 0, None))  # singular values of whitened stacked G
    rank = (sv > rank_tol * np.maximum(sv[:, -1:], 1e-12)).sum(1)
    prior = np.diag([prior_u_std ** -2] * 2 + [prior_f_std ** -2] * (p - 2))
    cov = np.linalg.inv(I_sum + prior)
    cov_u = cov[:, :2, :2]
    T = np.stack([t1, t2], axis=2)                             # (N,3,2)
    cov_pos = T @ cov_u @ np.swapaxes(T, 1, 2)
    return CRLB(cov_u, cov_pos, np.sqrt(np.trace(cov_pos, axis1=1, axis2=2)), rank, sv[:, 0])
