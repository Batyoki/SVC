"""record_demos with any teacher observation set and task-config overrides (2026-11-22; v1 untouched).

Teacher obs built from the logged frames: oracle_plus [base|true|plus], oracle [base|true], current [base|cur],
svc [base|svc], blind [base]. Everything else as svc/il/record_demos.py.

    python -m svc.il.record_demos_v2 --teacher data/rl/vx300s_leap/oracle_s2 --out data/il/grasp_vx300s_leap \
        --seeds 0 1500 --workers 8
    python -m svc.il.record_demos_v2 --teacher data/rl/vx300s_leap/oracle_s2 --check 6
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from svc.il.record_demos import Recorder

TEACHER_PARTS = {"oracle_plus": ("base", "true", "plus"), "oracle": ("base", "true"), "current": ("base", "cur"),
                 "svc": ("base", "svc"), "blind": ("base",)}


def make_env(task: str, robot: str, env_args: list[str], over: dict | None = None):
    from svc.rl import tasks_v2
    from svc.rl.train_ppo import env_kw
    return tasks_v2.make(task, robot, "svc", 0, "shaped", **{**env_kw(env_args), "demo_reuse": 0.0, **(over or {})})


def teacher_obs(fr: dict, obs: str) -> np.ndarray:
    return np.concatenate([fr[k] for k in TEACHER_PARTS[obs]]).astype(np.float32)


def _episodes(args) -> list[dict]:
    seeds, teacher, task, robot, env_args, tobs = args
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    env = make_env(task, robot, env_args)
    rec = Recorder(env)
    import pickle
    with open(teacher / "vecnorm.pkl", "rb") as fh:          # no venv: the teacher's obs shape differs from env's
        vn = pickle.load(fh)
    vn.training, vn.norm_reward = False, False
    model = PPO.load(teacher / "ppo", device="cpu")
    out = []
    for k in seeds:
        rec.reset()
        o, _ = env.reset(seed=int(k), options=dict(demo=False, replay=True))
        frames, acts = [rec.frame(o)], []
        done = False
        while not done:
            a, _ = model.predict(vn.normalize_obs(teacher_obs(frames[-1], tobs)[None]), deterministic=True)
            a = np.clip(a[0], -1, 1)
            o, r, term, trunc, info = env.step(a)
            acts.append(a)
            done = term or trunc
            if not done:
                frames.append(rec.frame(o))
        ep = {key: np.stack([fr[key] for fr in frames]).astype(np.float32) for key in frames[0]}
        ep["act"] = np.stack(acts).astype(np.float32)
        ep.update(seed=int(k), outcome=info.get("outcome", "timeout"), heavy=bool(getattr(env, "heavy", False)),
                  mass=float(info.get("mass", 0.0)))
        out.append(ep)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="")
    p.add_argument("--teacher", required=True)
    p.add_argument("--seeds", type=int, nargs=2, default=[0, 1500])
    p.add_argument("--chunk", type=int, default=10)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--check", type=int, default=0)
    a = p.parse_args()
    teacher = Path(a.teacher)
    targs = json.loads((teacher / "args.json").read_text())
    task, robot, env_args, tobs = targs.get("task", "grasp"), targs["robot"], targs.get("env") or [], targs["obs"]
    if a.check:
        eps = _episodes((list(range(10000, 10000 + a.check)), teacher, task, robot, env_args, tobs))
        ref = {r["seed"]: r["outcome"] for r in map(json.loads, (teacher / "eval_v2.jsonl").read_text().splitlines())}
        for e in eps:
            print(e["seed"], e["outcome"], "eval_v2:", ref.get(e["seed"]), "steps", len(e["act"]), flush=True)
        print(f"match {sum(ref.get(e['seed']) == e['outcome'] for e in eps)}/{len(eps)}")
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps(dict(teacher=str(teacher), teacher_obs=tobs, task=task, robot=robot,
                                                   env=env_args, seeds=a.seeds), indent=1))
    jobs = [(list(range(s, min(s + a.chunk, a.seeds[1]))), teacher, task, robot, env_args, tobs)
            for s in range(a.seeds[0], a.seeds[1], a.chunk) if not (out / f"demos_{s:06d}.npz").exists()]
    print(f"{len(jobs)} chunks to record", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for eps in pool.imap_unordered(_episodes, jobs):
            s = eps[0]["seed"]
            flat = {f"{j}/{k}": np.asarray(v) for j, e in enumerate(eps) for k, v in e.items()}
            np.savez_compressed(out / f"demos_{s:06d}.npz", **flat)
            print(f"seeds {s}..: {sum(e['outcome'] == 'placed' for e in eps)}/{len(eps)} placed", flush=True)


if __name__ == "__main__":
    main()
