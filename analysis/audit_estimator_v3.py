"""v3 audit (2026-11-28): copy of audit_estimator_v2.py with v3 (current-bias column) and --src for Wave B data.\nOriginal docstring:\n\nAudit experiment (2026-11-16): does either v2 guard (svc/estimator/svc_estimator_v2.py) change the held-out
estimator results? v1 vs v2 variants on the same probe episodes, same calibration, same tuned thresholds.

    python analysis/audit_estimator_v2.py --robots vx300s leap_right --episodes 100 120 --workers 6
        -> report/review/audit_estimator_v3.json and a table on stdout

Variants: v1 (the shipped estimator), gate3 / gate4 (friction innovation gate at 3 / 4 sigma), hold3 / hold10
(particles survive 3 / 10 evidence-free localisation steps), gate4_hold5 (both). Episodes are the held-out test
split (100+), never used for calibration (0-49) or tuning (50-99). CPU only; one process per (variant, episode).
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
    "v1": {},
    "v2": dict(friction_gate=4.0, pf_hold_steps=5),
    "v3": dict(friction_gate=4.0, pf_hold_steps=5, bias_id=True),
    "v3_nogate": dict(bias_id=True),
    "gate3": dict(friction_gate=3.0),
    "gate4": dict(friction_gate=4.0),
    "hold3": dict(pf_hold_steps=3),
    "hold10": dict(pf_hold_steps=10),
    "gate4_hold5": dict(friction_gate=4.0, pf_hold_steps=5),
}
KEYS = ("f1", "false_alarm_rate", "err_map_mm", "ttd_ms", "onset_detect_rate", "coverage_90", "force_angle_deg")


def _one(args):
    robot, ep, variant, src = args
    from omegaconf import OmegaConf

    from svc.data.episode_store import read_episode
    from svc.estimator.offline import run_estimator, score
    from svc.estimator.svc_estimator_v3 import EstimatorConfigV3 as EstimatorConfigV2, SVCEstimatorV3 as SVCEstimatorV2
    from svc.robots.spec import load_robot_spec
    from svc.utils.config import estimator_config

    spec = load_robot_spec(robot)
    base = estimator_config(OmegaConf.load(CONFIG_DIR / "estimator" / f"{robot}.yaml"),
                            str(DATA_DIR / "calib" / f"{robot}.yaml"))
    cfg = EstimatorConfigV2(**vars(base), **VARIANTS[variant])
    arrays, attrs = read_episode((Path(src) if src else DATA_DIR / "probe" / robot) / f"ep_{ep:05d}.h5",
                                 keys=["q", "qd", "current", "tau_ext", "gt"])
    est = SVCEstimatorV2(spec, cfg, attrs["dt"])
    out = run_estimator(spec, arrays, attrs, cfg, est)
    m = score(out, arrays, est.surfaces, dt=attrs["dt"])
    m["_gated"] = int(est.n_gated)
    return robot, ep, variant, {g: v for g, v in m.items() if g != "residual_rmse"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", nargs="+", default=["vx300s", "leap_right"])
    ap.add_argument("--episodes", type=int, nargs=2, default=[100, 120])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--src", default="", help="episode folder, e.g. data/wave_b/vx_bias20/probe (default: clean)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(BTP_ROOT / "report" / "review" / "audit_estimator_v3.json"))
    a = ap.parse_args()
    jobs = [(r, e, v) for r in a.robots for v in a.variants for e in range(*a.episodes)]
    jobs = [(r, e, v, a.src) for r, e, v in jobs]
    res = {}
    with mp.get_context("fork").Pool(a.workers) as pool:
        for robot, ep, variant, m in pool.imap_unordered(_one, jobs):
            res.setdefault(robot, {}).setdefault(variant, {})[ep] = m
            print(f"done {robot} ep{ep} {variant}", flush=True)
    # aggregate: mean over episodes where the group was touched (n_contact_steps > 0), per metric
    table = {}
    for robot, vs in res.items():
        groups = sorted({g for v in vs.values() for m in v.values() for g in m if not g.startswith("_")})
        table[robot] = {}
        for variant, eps in vs.items():
            row = {}
            for g in groups:
                ms = [m[g] for m in eps.values() if g in m and m[g].get("n_contact_steps", 0) > 0]
                row[g] = {k: (float(np.mean([x[k] for x in ms if x.get(k) is not None])) if any(x.get(k) is not None for x in ms) else None)
                          for k in KEYS}
                row[g]["n_eps"] = len(ms)
                # false alarms are defined on every episode (also untouched groups)
                row[g]["false_alarm_rate"] = float(np.mean([m[g]["false_alarm_rate"] for m in eps.values() if g in m]))
            row["_gated_per_ep"] = float(np.mean([m["_gated"] for m in eps.values()]))
            table[robot][variant] = row
    Path(a.out).write_text(json.dumps(dict(episodes=a.episodes, per_episode={r: {v: {str(e): m for e, m in eps.items()}
                                                                                for v, eps in vs.items()} for r, vs in res.items()},
                                           table=table), indent=1))
    for robot, vs in table.items():
        print(f"\n=== {robot}  (episodes {a.episodes[0]}-{a.episodes[1] - 1})")
        groups = [g for g in next(iter(vs.values())) if not g.startswith("_")]
        print(f"{'variant':12s} " + " ".join(f"{g:>26s}" for g in groups) + "   gated/ep")
        print(f"{'':12s} " + " ".join(f"{'F1   FA%  err_mm ttd_ms':>26s}" for g in groups))
        for variant, row in vs.items():
            cells = []
            for g in groups:
                m = row[g]
                f = lambda k, s=1: "   -  " if m.get(k) is None else f"{m[k] * s:6.1f}" if k != "f1" else f"{m[k]:.3f}"
                cells.append(f"{f('f1'):>6s} {f('false_alarm_rate', 100):>5s} {f('err_map_mm'):>6s} {f('ttd_ms'):>6s}")
            print(f"{variant:12s} " + " ".join(f"{c:>26s}" for c in cells) + f"   {row['_gated_per_ep']:.0f}")
    print("\nwrote", a.out)


if __name__ == "__main__":
    main()
