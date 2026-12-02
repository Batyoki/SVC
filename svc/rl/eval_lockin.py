"""Payload-mass accuracy of three current-based estimators on scripted weight-sort episodes (ViperX, CPU, eval only):

  passive   the svc channel's m̂ = -F_z / g during the lifted carry (svc/rl/svc_channel.py), no dither
  lockin    the inertial mass from the two-tone dither and synchronous demodulation (svc/rl/lockin.py), and its
            fusion with the passive estimate recorded in the same (dithered) episode
  learned   a Current-as-Touch-style map: raw motor current + joint positions over the last 10 control steps ->
            mass, fitted *with mass labels* on clean training-range episodes (a generous version of the baseline:
            CaT gets no force labels at all). Fitted by analysis in `--fit-learned`.

Under the sensor-realism ladder of slurm/wave_a.py (lag, stale packets, Hall bias + drift, k_t drift, load-dependent
friction, all stacked) and the mass ranges of svc/rl/eval_ood_mass.py (train, lighter, heavier, narrow gap).

    python -m svc.rl.eval_lockin run --est lockin --realism clean --range train --n 100 --seed0 20000
    python -m svc.rl.eval_lockin fit-learned            # after the runs; writes the summary table

Outputs: data/lockin/<est>_<realism>_<range>_<seed0>.npz (per episode: true mass, estimates, outcome, the lifted-hold
(i, q) windows at the control rate for the learned map).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):   # one core per process (login node)
    os.environ.setdefault(_v, "1")

import argparse
import json

import numpy as np

from svc.utils.paths import BTP_ROOT

OUT = BTP_ROOT / "data" / "lockin"
LADDER = {
    "clean": {},
    "lag_stale": dict(current_lag_tau=0.005, stale_prob=0.02),
    "bias": dict(current_bias_std=0.005, current_bias_walk=0.001),
    "bias_x3": dict(current_bias_std=0.015, current_bias_walk=0.003),
    "kt_drift": dict(kt_drift_per_min=0.2),
    "load_friction": dict(load_friction=0.1),
    "q_offset": dict(q_offset_std=0.0087),                          # probe breakdown (svc/rl/probe_cat.py)
    "all_no_qoff": dict(current_lag_tau=0.005, stale_prob=0.02, current_bias_std=0.005, current_bias_walk=0.001,
                        kt_drift_per_min=0.2, load_friction=0.1),
    "all": dict(current_lag_tau=0.005, stale_prob=0.02, current_bias_std=0.005, current_bias_walk=0.001,
                kt_drift_per_min=0.2, load_friction=0.1, q_offset_std=0.0087),
}
H = 10   # learned map's history (Current as Touch: 10 frames)


def make_env(est: str, realism: str, rng_name: str, seed: int = 0):
    from svc.rl import lockin, tasks
    from svc.rl.eval_ood_mass import RANGES
    from svc.sim.current import RealismConfig
    Env, Cfg = tasks.classes("weight_sort")
    kw = dict(residual_gripper=True, demo_reuse=0.0, realism=RealismConfig(**LADDER[realism]), **(RANGES[rng_name] or {}))
    lk = {"passive": lockin.LockinConfig(dither=False, use="grav"),
          "lockin": lockin.LockinConfig(),
          "lockin1": lockin.LockinConfig(freqs=(6.0,), amps=(0.015,), fit_k=False)}[est]
    return lockin.make(Env, Cfg, "vx300s", seed, lk=lk, **kw)


def run(est: str, realism: str, rng_name: str, n: int, seed0: int) -> dict:
    env = make_env(est, realism, rng_name)
    rows, wins = [], []
    for k in range(seed0, seed0 + n):
        env.reset(seed=k, options=dict(demo=False))
        hist, held_steps, info = [], [], {}
        for kk in range(int(env.plan_k) + 1, len(env.plan_q)):     # the scripted plan from the handover on
            _, _, te, tr, info = env.step(None, q_des=env.plan_q[kk])
            q, _, i = env.meas
            hist.append(np.concatenate([i, q]).astype(np.float32))
            if env.lk_on_prev and len(hist) >= H:
                held_steps.append(np.stack(hist[-H:]))
            if te or tr:
                break
        sp = env.svcp
        rows.append(dict(seed=k, mass=float(env.mass), heavy=bool(env.heavy), outcome=info.get("outcome", "timeout"),
                         lifted=bool(len(held_steps) > 0),
                         m_grav=float(sp.m_hat) if sp.m_n > 0 else np.nan,
                         m_in=np.nan if env.lk_m_in is None else env.lk_m_in,
                         sig_in=np.nan if env.lk_sig_in is None else env.lk_sig_in,
                         k=np.nan if env.lk_k is None else env.lk_k,
                         m_fused=np.nan if env.lk_m is None else env.lk_m,
                         zamp=[float(x) for x in env.lk_zamp]))
        # the learned map sees the last window of the hold (same moment the other two report)
        wins.append(held_steps[-1] if held_steps else np.full((H, 2 * env.idx.n), np.nan, np.float32))
        r = rows[-1]
        print(est, realism, rng_name, k, f"m={r['mass']:.3f} grav={r['m_grav']:.3f} in={r['m_in']:.3f} "
              f"fused={r['m_fused']:.3f} sig={r['sig_in']:.3f} {r['outcome']}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{est}_{realism}_{rng_name}_{seed0}.npz"
    np.savez(f, rows=json.dumps(rows), win=np.stack(wins))
    return dict(file=str(f))


def load(est, realism, rng_name, seed0):
    z = np.load(OUT / f"{est}_{realism}_{rng_name}_{seed0}.npz")
    return json.loads(str(z["rows"])), z["win"]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--est", default="lockin", choices=["passive", "lockin", "lockin1"])
    r.add_argument("--realism", default="clean", choices=list(LADDER))
    r.add_argument("--range", default="train")
    r.add_argument("--n", type=int, default=100)
    r.add_argument("--seed0", type=int, default=20000)
    a = ap.parse_args()
    if a.cmd == "run":
        print(run(a.est, a.realism, a.range, a.n, a.seed0))


if __name__ == "__main__":
    main()
