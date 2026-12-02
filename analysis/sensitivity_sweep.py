"""Sensitivity of the estimator to its hand-picked constants (audit 2026-11-16, F17), on held-out probe episodes.

    python analysis/sensitivity_sweep.py --robots vx300s leap_right --episodes 100 108 --workers 3
        -> report/review/sensitivity_sweep.json

One constant moved at a time from the shipped setting: observer gain K (20, 80 /s), output filter (0, 50 ms), cone
friction mu (0.4, 0.8), particles (150, 600), cone edges (4, 8), P(contact) smoothing (0.0, 0.8). Same machinery and
metrics as analysis/audit_estimator_v2.py (F1, false alarms, location error, latency per group).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from svc.utils.paths import BTP_ROOT, CONFIG_DIR, DATA_DIR

VARIANTS = {
    "base": {},
    "K20": dict(observer_gain=20.0), "K80": dict(observer_gain=80.0),
    "tau0": dict(filter_tau=0.0), "tau50": dict(filter_tau=0.05),
    "mu0.4": dict(mu=0.4), "mu0.8": dict(mu=0.8),
    "p150": dict(n_particles=150), "p600": dict(n_particles=600),
    "edges4": dict(cone_edges=4), "edges8": dict(cone_edges=8),
    "smooth0": dict(p_smoothing=0.0), "smooth0.8": dict(p_smoothing=0.8),
}
KEYS = ("f1", "false_alarm_rate", "err_map_mm", "ttd_ms", "onset_detect_rate")


def _one(args):
    robot, ep, variant = args
    from omegaconf import OmegaConf

    from svc.data.episode_store import read_episode
    from svc.estimator.offline import run_estimator, score
    from svc.estimator.svc_estimator import EstimatorConfig, SVCEstimator
    from svc.robots.spec import load_robot_spec
    from svc.utils.config import estimator_config

    spec = load_robot_spec(robot)
    base = estimator_config(OmegaConf.load(CONFIG_DIR / "estimator" / f"{robot}.yaml"), str(DATA_DIR / "calib" / f"{robot}.yaml"))
    d = vars(base).copy()
    d.update(VARIANTS[variant])
    cfg = EstimatorConfig(**d)
    arrays, attrs = read_episode(DATA_DIR / "probe" / robot / f"ep_{ep:05d}.h5", keys=["q", "qd", "current", "tau_ext", "gt"])
    est = SVCEstimator(spec, cfg, attrs["dt"])
    m = score(run_estimator(spec, arrays, attrs, cfg, est), arrays, est.surfaces, dt=attrs["dt"])
    return robot, ep, variant, {g: v for g, v in m.items() if g != "residual_rmse"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", nargs="+", default=["vx300s", "leap_right"])
    ap.add_argument("--episodes", type=int, nargs=2, default=[100, 108])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default=str(BTP_ROOT / "report" / "review" / "sensitivity_sweep.json"))
    a = ap.parse_args()
    res = {}
    jobs = [(r, e, v) for r in a.robots for v in a.variants for e in range(*a.episodes)]
    with mp.get_context("fork").Pool(a.workers) as pool:
        for robot, ep, variant, m in pool.imap_unordered(_one, jobs):
            res.setdefault(robot, {}).setdefault(variant, {})[ep] = m
            print(f"done {robot} ep{ep} {variant}", flush=True)
    table = {}
    for robot, vs in res.items():
        groups = sorted({g for v in vs.values() for m in v.values() for g in m})
        table[robot] = {}
        for variant, eps in vs.items():
            row = {}
            for g in groups:
                ms = [m[g] for m in eps.values() if g in m and m[g].get("n_contact_steps", 0) > 0]
                row[g] = {k: (float(np.mean([x[k] for x in ms if x.get(k) is not None])) if any(x.get(k) is not None for x in ms) else None) for k in KEYS}
                row[g]["false_alarm_rate"] = float(np.mean([m[g]["false_alarm_rate"] for m in eps.values() if g in m]))
                row[g]["n_eps"] = len(ms)
            table[robot][variant] = row
    Path(a.out).write_text(json.dumps(dict(episodes=a.episodes, variants=VARIANTS, table=table,
                                           per_episode={r: {v: {str(e): m for e, m in eps.items()} for v, eps in vs.items()} for r, vs in res.items()}), indent=1))
    for robot, vs in table.items():
        print(f"\n=== {robot} (episodes {a.episodes[0]}-{a.episodes[1] - 1}): mean over groups of F1 / FA% / err_mm / ttd_ms")
        for variant, row in vs.items():
            gs = [g for g in row]
            f = lambda k, s=1: np.nanmean([row[g][k] * s if row[g][k] is not None else np.nan for g in gs])
            print(f"{variant:10s} F1 {f('f1'):.3f}  FA {f('false_alarm_rate', 100):5.2f} %  err {f('err_map_mm'):5.1f} mm  ttd {f('ttd_ms'):5.1f} ms")
    print("\nwrote", a.out)


if __name__ == "__main__":
    main()
