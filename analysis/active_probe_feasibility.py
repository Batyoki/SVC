"""Is *where the robot moves while touching* worth choosing? A feasibility check for active proprioceptive probing.

The C2 maps showed that motion during a contact lowers the Cramér–Rao bound (CRLB) on contact location. Here the
question is whether *chosen* probing poses beat *random* ones of the same size, which is the premise of an
information-seeking probe policy (report/sections/novelty.tex). For each contact group:

* a pool of K candidate probing poses (home + `scale` x a random upstream-joint offset, as in the C2 maps);
* static:        home only;
* random:        home + B random pool poses (mean over draws);
* greedy-global: home + B pool poses chosen one by one to minimise the median CRLB over the whole group;
* greedy-local:  home + B pool poses chosen for a neighbourhood (30 mm) of the true contact, i.e. what a probe
                 policy that already holds a coarse posterior could do; reported at the true point and compared
                 with random poses at the same points.

python analysis/active_probe_feasibility.py vx300s leap_right     -> figures/active_probe_feasibility.json
"""

from __future__ import annotations

import json
import sys

import numpy as np
from omegaconf import OmegaConf

from svc.estimator.dynamics import NominalDynamics
from svc.estimator.likelihood import tangent_basis
from svc.observability.fisher import sensitivity
from svc.robots.spec import load_robot_spec
from svc.robots.surface import build_surfaces
from svc.sim.probe import _random_q, upstream_joints
from svc.utils.config import estimator_config
from svc.utils.paths import BTP_ROOT, CONFIG_DIR, DATA_DIR

K, B, SCALE, FORCE = 48, 4, 0.1, 5.0
PRIOR_U, PRIOR_F = 0.03, 20.0


def fisher_per_pose(dyn, s, qs, sigma):
    """Whitened Fisher information (N,5,5) of θ = (u, f) for each pose; tangents fixed in the body frame."""
    t1b, t2b = tangent_basis(s.normals)
    bids = s.body_ids(dyn.idx)
    W, out = 1.0 / sigma ** 2, []
    for q in qs:
        dyn.update(q, np.zeros(dyn.n))
        p, n = s.to_world(dyn.data, dyn.idx)
        R = dyn.data.xmat[bids].reshape(-1, 3, 3)
        t1, t2 = np.einsum("nij,nj->ni", R, t1b), np.einsum("nij,nj->ni", R, t2b)
        Jp, Jr = dyn.point_jacobians(p, bids)
        G = sensitivity(Jp, Jr, t1, t2, -FORCE * n)
        out.append(np.einsum("nja,j,njb->nab", G, W, G))
    return out


def sigma_mm(I):
    """sqrt(trace) of the location block of (I + prior)^-1, in mm (tangent coordinates are orthonormal)."""
    prior = np.diag([PRIOR_U ** -2] * 2 + [PRIOR_F ** -2] * 3)
    cov = np.linalg.inv(I + prior)
    return 1e3 * np.sqrt(cov[:, 0, 0] + cov[:, 1, 1])


def greedy(I0, pool, objective):
    I, chosen = I0.copy(), []
    for _ in range(B):
        best = min((k for k in range(len(pool)) if k not in chosen), key=lambda k: objective(I + pool[k]))
        chosen.append(best)
        I = I + pool[best]
    return I


def study(robot: str, seed: int = 0) -> dict:
    spec = load_robot_spec(robot)
    ecfg = estimator_config(OmegaConf.load(CONFIG_DIR / "estimator" / f"{robot}.yaml"), str(DATA_DIR / "calib" / f"{robot}.yaml"))
    dyn = NominalDynamics(spec)
    surfaces = build_surfaces(dyn.model, dyn.data, dyn.idx)
    sigma = np.broadcast_to(np.asarray(ecfg.sigma_r, float), (dyn.n,))
    rng = np.random.default_rng(seed)
    home = dyn.idx.home_q()
    res = {}
    for g, s in surfaces.items():
        dyn.update(home, np.zeros(dyn.n))
        up = upstream_joints(dyn, s)
        if not up.any():
            continue
        dyn.update(home, np.zeros(dyn.n))
        pts, _ = s.to_world(dyn.data, dyn.idx)
        poses = [home + SCALE * (_random_q(dyn.idx, rng, up) - home) for _ in range(K)]
        I0, *pool = fisher_per_pose(dyn, s, [home] + poses, sigma)
        static = sigma_mm(I0)
        rand = np.mean([sigma_mm(I0 + sum(pool[k] for k in rng.choice(K, B, replace=False))) for _ in range(20)], 0)
        glob = sigma_mm(greedy(I0, pool, lambda I: np.median(sigma_mm(I))))
        # posterior-aware: 25 true contact points, objective = mean σ over the 30 mm neighbourhood
        loc_g, loc_r = [], []
        for i in rng.choice(s.n, min(25, s.n), replace=False):
            nb = np.linalg.norm(pts - pts[i], axis=1) < 0.03
            Ig = greedy(I0[nb], [P[nb] for P in pool], lambda I: sigma_mm(I).mean())
            loc_g.append(sigma_mm(Ig)[np.flatnonzero(nb).tolist().index(i)])
            loc_r.append(rand[i])
        res[g] = dict(static=float(np.median(static)), random=float(np.median(rand)),
                      greedy_global=float(np.median(glob)), greedy_local=float(np.median(loc_g)),
                      random_at_same_points=float(np.median(loc_r)), n_points=int(s.n))
        print(robot, g, {k: round(v, 1) for k, v in res[g].items()}, flush=True)
    return res


if __name__ == "__main__":
    robots = sys.argv[1:] or ["vx300s", "leap_right"]
    out = {r: study(r) for r in robots}
    out["_settings"] = dict(pool=K, probes=B, scale=SCALE, force_n=FORCE, prior_u=PRIOR_U, prior_f=PRIOR_F)
    path = BTP_ROOT / "figures" / "active_probe_feasibility.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)
