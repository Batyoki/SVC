"""C2: Cramér–Rao maps of contact location over every contact group, for several estimator settings.

python scripts/observability_map.py robot=leap_right task=probe_leap
Writes <data_root>/observability/<robot>/{summary.json, <variant>.npz, <variant>_<group>.png}.
"""

import json
from pathlib import Path

import hydra
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from svc.estimator.dynamics import NominalDynamics
from svc.observability.maps import crlb_map, summarize
from svc.robots.spec import load_robot_spec
from svc.robots.surface import build_surfaces
from svc.sim.probe import _random_q, upstream_joints
from svc.utils.config import estimator_config


def plot_map(points, sigma_mm, title, path, vmax=30.0):
    fig = plt.figure(figsize=(5, 4.5))
    ax = fig.add_subplot(projection="3d")
    sc = ax.scatter(*points.T, c=np.minimum(sigma_mm, vmax), s=4, cmap="viridis_r", vmin=0, vmax=vmax)
    ax.set_title(title, fontsize=9)
    ax.set_box_aspect(np.ptp(points, axis=0) + 1e-6)
    ax.set_axis_off()
    fig.colorbar(sc, ax=ax, shrink=0.6, label="CRLB σ position [mm]")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg):
    spec = load_robot_spec(cfg.robot)
    ecfg = estimator_config(cfg.estimator, cfg.calib_file)
    dyn = NominalDynamics(spec)
    surfaces = build_surfaces(dyn.model, dyn.data, dyn.idx)
    sigma = np.broadcast_to(np.asarray(ecfg.sigma_r, float), (dyn.n,))
    rng = np.random.default_rng(cfg.seed)
    out = Path(cfg.data_root) / "observability" / spec.name
    out.mkdir(parents=True, exist_ok=True)
    home = dyn.idx.home_q()

    summary = {}
    for g, s in surfaces.items():
        dyn.update(home, np.zeros(dyn.n))
        up = upstream_joints(dyn, s)
        if not up.any():
            summary[g] = {"note": "no sensed joint moves this group: contacts unobservable"}
            continue
        motion = [home] + [home + 0.1 * (_random_q(dyn.idx, rng, up) - home) for _ in range(4)]
        variants = {
            "static": dict(qs=[home]),
            "static_normal_prior": dict(qs=[home], normal_force_only=True),
            "motion5": dict(qs=motion),
            "motion5_normal_prior": dict(qs=motion, normal_force_only=True),
        }
        summary[g] = {}
        for name, kw in variants.items():
            res = crlb_map(dyn, s, sigma_r=sigma, prior_u=ecfg.crlb_prior_u, prior_f=ecfg.crlb_prior_f, **kw)
            summary[g][name] = summarize(res, s)
            np.savez_compressed(out / f"{name}_{g}.npz", points=s.points, body=s.body_local,
                                sigma_pos=res.sigma_pos, rank=res.rank, min_sv=res.min_sv)
            dyn.update(home, np.zeros(dyn.n))
            pw, _ = s.to_world(dyn.data, dyn.idx)
            plot_map(pw, res.sigma_pos * 1e3, f"{spec.name} / {g} / {name}", out / f"{name}_{g}.png")
        print(g, json.dumps({k: (v["median_sigma_mm"], v["frac_resolvable"], v["rank_hist"])
                             for k, v in summary[g].items()}), flush=True)
    summary["_sigma_r"] = dict(zip(spec.reduced_joints, sigma.tolist()))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
