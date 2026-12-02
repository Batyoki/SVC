"""Finished RL policies under real-servo effects at test time (2026-11-28), a copy of svc/rl/eval_v2.py's episode loop
with a RealismConfig and, optionally, estimator v3's current-bias column (svc/estimator/svc_estimator_v3.py) swapped
into the env's estimator. The policies were trained without these effects; this asks how far their success falls.

    python -m svc.rl.eval_realism <run> --cond backlash30 [--n 150] [--workers 6]
        -> <run>/eval_realism/<cond>.json (+ .jsonl, resumable)

Only sensor-side effects exist in the RL env (svc/sim/current.py ServoSensors); the physics-side ones (load friction,
gearbox warm-up) are probe-only. Same seeds (10000..) as eval_v2, so <run>/eval_v2.json is the clean reference.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import multiprocessing as mp
from collections import Counter
from pathlib import Path

import numpy as np

WA = dict(current_lag_tau=0.005, stale_prob=0.02, current_bias_std=0.005, current_bias_walk=0.001,
          kt_drift_per_min=0.2, q_offset_std=0.0087)                     # Wave A "all", sensor-side part
CONDS = {
    "backlash30": dict(fx=dict(backlash_ms=30)),
    "hunt15": dict(fx=dict(pid_hunt_amp=0.015)),
    "bias20": dict(fx=dict(current_bias_std=0.020, current_bias_walk=0.004)),
    "bias20_v3": dict(fx=dict(current_bias_std=0.020, current_bias_walk=0.004), bias_id=True),
    "stack": dict(fx=dict(WA, backlash_ms=10, pid_hunt_amp=0.005)),
    "stack_v3": dict(fx=dict(WA, backlash_ms=10, pid_hunt_amp=0.005), bias_id=True),
    "clean_v3": dict(fx={}, bias_id=True),                                  # does v3 cost anything when clean?
}


def _chunk(args) -> list[dict]:
    run, seeds, cond = args
    import torch
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from svc.rl import tasks_v2
    from svc.rl.train_ppo import env_kw
    from svc.sim.current import RealismConfig
    torch.set_num_threads(1)
    c = CONDS[cond]
    a = json.loads((run / "args.json").read_text())
    env = tasks_v2.make(a["task"], a["robot"], a["obs"], 0, a.get("reward", "shaped"),
                        **{**env_kw(a.get("env")), "demo_reuse": 0.0, "realism": RealismConfig(**c["fx"])})
    u = env.unwrapped
    if c.get("bias_id") and hasattr(u, "est"):
        from svc.estimator.svc_estimator_v3 import FrictionBiasID
        u.est.friction = FrictionBiasID(u.est.friction, 0.5)
    vn = VecNormalize.load(str(run / "vecnorm.pkl"), DummyVecEnv([lambda: env]))
    vn.training, vn.norm_reward = False, False
    model = (SAC if a.get("algo", "ppo") == "sac" else PPO).load(run / "ppo", device="cpu")
    rows = []
    for k in seeds:
        o, _ = env.reset(seed=int(k), options=dict(demo=False, replay=True))
        done = False
        while not done:
            act, _ = model.predict(vn.normalize_obs(o[None]), deterministic=True)
            o, r, term, trunc, info = env.step(act[0])
            done = term or trunc
        rows.append(dict(seed=int(k), outcome=info.get("outcome", "timeout"), obj=info.get("obj", "-"),
                         mass=float(info.get("mass", 0.0))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--cond", required=True, choices=list(CONDS))
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--chunk", type=int, default=25)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    from svc.rl import tasks
    out = a.run / "eval_realism"
    out.mkdir(exist_ok=True)
    jl = out / f"{a.cond}.jsonl"
    rows = [json.loads(x) for x in jl.read_text().splitlines()] if jl.exists() else []
    have = {r["seed"] for r in rows}
    todo = [s for s in range(10000, 10000 + a.n) if s not in have]
    chunks = [(a.run, todo[i:i + a.chunk], a.cond) for i in range(0, len(todo), a.chunk)]
    if chunks:
        with mp.get_context("fork").Pool(min(a.workers, len(chunks))) as pool:
            for part in pool.imap_unordered(_chunk, chunks):
                with open(jl, "a") as f:
                    for r in part:
                        f.write(json.dumps(r) + "\n")
                rows += part
    task = json.loads((a.run / "args.json").read_text())["task"]
    outcomes = tasks.outcomes(task)
    c = Counter(r["outcome"] for r in rows)
    res = dict(run=str(a.run), cond=a.cond, n=len(rows), **{o: c[o] / max(1, len(rows)) for o in outcomes},
               **({"tray_acc": c["placed"] / max(1, c["placed"] + c["wrong_bin"])} if "wrong_bin" in outcomes else {}))
    (out / f"{a.cond}.json").write_text(json.dumps(res, indent=1))
    print(a.run.name, a.cond, {o: round(res[o], 3) for o in outcomes})


if __name__ == "__main__":
    main()
