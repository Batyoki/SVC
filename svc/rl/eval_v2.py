"""Re-evaluate a finished RL run with the deterministic-reset env (svc/rl/grasp_env_v2.py), resumably, on CPU.

    python -m svc.rl.eval_v2 data/rl_tasks/weight_sort/vx300s/svc-residualgripperTrue_s0 [--n 150] [--chunk 25]
        [--offset 0] [--scratch] [--workers 6]

Writes <run>/eval_v2[_scratch].jsonl (one episode per line; a killed job keeps what it finished and the next call
continues) and, once all n episodes are there, <run>/eval_v2[_scratch].json with the same summary as eval.json.
Episode seeds 10 000.. as eval.json's "full" case; the scene now depends on the seed only, so every observation set
sees exactly the same episodes whatever the chunking.
--scratch: no scripted prefix at all (options replay=False): the policy starts at the ready pose above the object
with no tare; the audit's "the full task starts after a scripted approach" caveat, measured.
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


def _chunk(args) -> list[dict]:
    run, seeds, scratch = args
    import torch
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from svc.rl import tasks_v2
    from svc.rl.train_ppo import env_kw
    torch.set_num_threads(1)
    a = json.loads((run / "args.json").read_text())
    env = tasks_v2.make(a["task"], a["robot"], a["obs"], 0, a.get("reward", "shaped"), **{**env_kw(a.get("env")), "demo_reuse": 0.0})
    vn = VecNormalize.load(str(run / "vecnorm.pkl"), DummyVecEnv([lambda: env]))
    vn.training, vn.norm_reward = False, False
    model = (SAC if a.get("algo", "ppo") == "sac" else PPO).load(run / "ppo", device="cpu")
    rows = []
    for k in seeds:
        opts = dict(demo=False, replay=not scratch)
        o, _ = env.reset(seed=int(k), options=opts)
        done = False
        while not done:
            act, _ = model.predict(vn.normalize_obs(o[None]), deterministic=True)
            o, r, term, trunc, info = env.step(act[0])
            done = term or trunc
        row = {k2: float(v) for k2, v in (info.get("metrics") or {}).items()}   # metrics may repeat a key below
        row.update(seed=int(k), outcome=info.get("outcome", "timeout"), obj=info.get("obj", "-"),
                   mass=float(info.get("mass", 0.0)), max_grip=float(info.get("max_grip", 0.0)),
                   f_break=float(info.get("f_break", np.inf)), heavy=bool(getattr(env, "heavy", False)))
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--chunk", type=int, default=25, help="episodes per worker call")
    ap.add_argument("--offset", type=int, default=0, help="first episode index (cpu_pack shards)")
    ap.add_argument("--count", type=int, default=None, help="episodes to do in this call (default: all missing)")
    ap.add_argument("--scratch", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    tag = "eval_v2_scratch" if a.scratch else "eval_v2"
    jl = a.run / f"{tag}.jsonl"
    done = {}
    if jl.exists():
        for line in jl.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["seed"]] = r
    want = list(range(10_000 + a.offset, 10_000 + (a.offset + a.count if a.count else a.n)))
    todo = [s for s in want if s not in done]
    if todo:
        chunks = [todo[i:i + a.chunk] for i in range(0, len(todo), a.chunk)]
        with mp.get_context("fork").Pool(min(a.workers, len(chunks))) as pool:
            for rows in pool.imap_unordered(_chunk, [(a.run, c, a.scratch) for c in chunks]):
                with jl.open("a") as f:
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
                        done[r["seed"]] = r
                print(f"{a.run.name}: {len(done)}/{a.n}", flush=True)
    rows = [done[s] for s in range(10_000, 10_000 + a.n) if s in done]
    if len(rows) < a.n:
        print(f"{len(rows)}/{a.n} episodes so far; rerun to continue")
        return
    from collections import Counter
    from svc.rl import tasks
    task = json.loads((a.run / "args.json").read_text())["task"]
    outcomes = tasks.outcomes(task)
    c = Counter(r["outcome"] for r in rows)
    res = dict(run=str(a.run), scratch=a.scratch, n=a.n, **{o: c[o] / a.n for o in outcomes},
               tray_acc=c["placed"] / max(1, c["placed"] + c["wrong_bin"]) if "wrong_bin" in outcomes else None,
               episodes=rows)
    (a.run / f"{tag}.json").write_text(json.dumps(res, indent=1))
    print(a.run.name, tag, {o: round(res[o], 3) for o in outcomes}, "tray_acc", res["tray_acc"])


if __name__ == "__main__":
    main()
