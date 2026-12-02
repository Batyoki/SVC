"""Per-embodiment maps of the Cramér–Rao bound on contact location over the end-effector surface (C2)."""

from __future__ import annotations

import numpy as np

from svc.estimator.dynamics import NominalDynamics
from svc.estimator.likelihood import tangent_basis
from svc.observability.fisher import CRLB, crlb, sensitivity
from svc.robots.surface import SurfaceSet


def crlb_map(dyn: NominalDynamics, surface: SurfaceSet, qs: list[np.ndarray], sigma_r: np.ndarray,
             force_n: float = 5.0, tangential: float = 0.0, joint_mask: np.ndarray | None = None,
             normal_force_only: bool = False, prior_u: float = 0.03, prior_f: float = 20.0) -> CRLB:
    """Bound for a contact at every surface sample, pressing with `force_n` newtons along -n.

    `qs`: one configuration = a single instant; several = the robot moves while the contact persists
    (each configuration adds its Fisher information). `joint_mask` drops joints whose current is not used
    (e.g. finger joints only vs finger + arm), by giving them infinite noise.
    """
    sigma = np.asarray(sigma_r, float).copy()
    if joint_mask is not None:
        sigma[~joint_mask] = 1e12
    # tangents fixed in the body frame, so u means the same material direction in every configuration
    t1b, t2b = tangent_basis(surface.normals)
    bids = surface.body_ids(dyn.idx)
    Gs, first = [], None
    for q in qs:
        dyn.update(q, np.zeros(dyn.n))
        p, n = surface.to_world(dyn.data, dyn.idx)
        R = dyn.data.xmat[bids].reshape(-1, 3, 3)
        t1, t2 = np.einsum("nij,nj->ni", R, t1b), np.einsum("nij,nj->ni", R, t2b)
        Jp, Jr = dyn.point_jacobians(p, bids)
        Gs.append(sensitivity(Jp, Jr, t1, t2, -force_n * n + tangential * t1))
        first = first or (n, t1, t2)
    n, t1, t2 = first
    return crlb(Gs, n, sigma, prior_u, prior_f, normal_force_only, tangents=(t1, t2))


def summarize(res: CRLB, surface: SurfaceSet, resolvable_mm: float = 5.0) -> dict:
    s_mm = res.sigma_pos * 1e3
    return dict(group=surface.group, n=int(surface.n),
                median_sigma_mm=float(np.median(s_mm)), p90_sigma_mm=float(np.percentile(s_mm, 90)),
                frac_resolvable=float(np.mean(s_mm < resolvable_mm)),
                rank_hist={int(k): int(v) for k, v in zip(*np.unique(res.rank, return_counts=True))})
