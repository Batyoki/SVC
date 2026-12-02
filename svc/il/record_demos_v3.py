"""Hand weight-sorting demos from a hybrid privileged teacher (2026-11-23; v1/v2 untouched).

No PPO policy learned hand weight sorting (every set placed 0), so there was no teacher. Here the teacher is the
hand's best grasp policy (trained on the grasp task) run in the weight-sort env, plus a scripted shift of its
residual offset toward tray B once the object is lifted, if the object is heavy (the teacher knows the true
class). Students (svc/il/bc_v2.py) still have to infer the class from what they sense.

    python -m svc.il.record_demos_v3 --teacher data/rl/vx300s_leap/oracle_s2 --check 10
    python -m svc.il.record_demos_v3 --teacher data/rl/vx300s_leap/oracle_s2 --out data/il/weight_sort_vx300s_leap \
        --seeds 0 1500 --workers 6
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import multiprocessing as mp
import pickle
from pathlib import Path

import numpy as np

from svc.il.record_demos import Recorder
from svc.il.record_demos_v2 import make_env, teacher_obs


def _episodes(args) -> list[dict]:
    seeds, teacher, robot, env_args, tobs, gain = args
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    env = make_env("weight_sort", robot, env_args)
    rec = Recorder(env)
    with open(teacher / "vecnorm.pkl", "rb") as fh:
        vn = pickle.load(fh)
    vn.training, vn.norm_reward = False, False
    model = PPO.load(teacher / "ppo", device="cpu")
    out = []
    for k in seeds:
        rec.reset()
        o, _ = env.reset(seed=int(k), options=dict(demo=False, replay=True))
        frames, acts = [rec.frame(o)], []
        gap = env.cfg.bin_gap * np.array([*env._dir(), 0.0])
        extra = np.zeros(3)
        done = False
        while not done:
            a, _ = model.predict(vn.normalize_obs(teacher_obs(frames[-1], tobs)[None]), deterministic=True)
            a = np.clip(a[0], -1, 1).copy()
            if env.heavy and getattr(env, "lifted", False):          # privileged: carry heavy ones to tray B
                want = np.clip(gain * (gap - extra)[:2] / env.cfg.step_offset, -1, 1)
                a_xy = np.clip(a[:2] + want, -1, 1)
                extra[:2] += env.cfg.step_offset * (a_xy - a[:2])
                a[:2] = a_xy
            o, r, term, trunc, info = env.step(a)
            acts.append(a)
            done = term or trunc
            if not done:
                frames.append(rec.frame(o))
        ep = {key: np.stack([fr[key] for fr in frames]).astype(np.float32) for key in frames[0]}
        ep["act"] = np.stack(acts).astype(np.float32)
        ep.update(seed=int(k), outcome=info.get("outcome", "timeout"), heavy=bool(env.heavy),
                  mass=float(info.get("mass", 0.0)))
        out.append(ep)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="")
    p.add_argument("--teacher", required=True)
    p.add_argument("--seeds", type=int, nargs=2, default=[0, 1500])
    p.add_argument("--chunk", type=int, default=10)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--gain", type=float, default=0.5)
    p.add_argument("--check", type=int, default=0)
    a = p.parse_args()
    teacher = Path(a.teacher)
    t = json.loads((teacher / "args.json").read_text())
    robot, env_args, tobs = t["robot"], t.get("env") or [], t["obs"]
    if a.check:
        eps = _episodes((list(range(10000, 10000 + a.check)), teacher, robot, env_args, tobs, a.gain))
        for e in eps:
            print(e["seed"], "heavy" if e["heavy"] else "light", f"{e['mass']:.2f}", e["outcome"], len(e["act"]))
        print("placed", sum(e["outcome"] == "placed" for e in eps), "/", len(eps))
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps(dict(teacher=str(teacher), teacher_obs=tobs, task="weight_sort",
                                                   robot=robot, env=env_args, seeds=a.seeds, gain=a.gain,
                                                   hybrid="grasp policy + scripted tray-B shift"), indent=1))
    jobs = [(list(range(s, min(s + a.chunk, a.seeds[1]))), teacher, robot, env_args, tobs, a.gain)
            for s in range(a.seeds[0], a.seeds[1], a.chunk) if not (out / f"demos_{s:06d}.npz").exists()]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for eps in pool.imap_unordered(_episodes, jobs):
            s = eps[0]["seed"]
            np.savez_compressed(out / f"demos_{s:06d}.npz",
                                **{f"{j}/{k}": np.asarray(v) for j, e in enumerate(eps) for k, v in e.items()})
            print(f"seeds {s}..: {sum(e['outcome'] == 'placed' for e in eps)}/{len(eps)} placed", flush=True)


if __name__ == "__main__":
    main()
