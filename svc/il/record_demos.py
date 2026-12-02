"""Record imitation demos on an RL task with every sensor's reading logged from the same episodes (new, 2026-11-20).

A privileged teacher (a trained PPO policy, default the oracle_plus weight-sort policy: true wrench + true mass) acts.
At every control step we log what each candidate sensor would have reported, so all students learn from identical
episodes and identical teacher actions and differ only in what they observe:

  base    camera + proprioception common to every set (svc/rl/grasp_env.py: GraspEnv._obs without its force tail)
  svc     our sensorless channel (current + robot model -> wrench, grip, m̂, onset, P(contact), σ_F)
  true    simulator wrench + grip force (a real F/T + tactile sensor)
  plus    ground-truth m, force jump, contact flag (oracle_plus extras; the teacher's privileged input)
  cur     raw motor current, scaled as the `current` set
  q       joint positions (Current-as-Touch history input)

    python -m svc.il.record_demos --out data/il/weight_sort_vx300s --seeds 0 3000 --workers 8
    python -m svc.il.record_demos --check 10      # teacher on eval seeds 10000.., compare with its eval_v2.jsonl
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

BTP = Path(__file__).resolve().parents[2]
TEACHER = BTP / "data/rl_tasks/weight_sort/vx300s/oracle_plus-residualgripperTrue_s0"
PLUS_SCALE = np.array([2.0, 0.2, 1.0, 0.2])


def make_env(task: str, robot: str, env_args: list[str]):
    from svc.rl import tasks_v2
    from svc.rl.train_ppo import env_kw
    return tasks_v2.make(task, robot, "svc", 0, "shaped", **{**env_kw(env_args), "demo_reuse": 0.0})


class Recorder:
    """Splits the svc env's observation and rebuilds every other sensor's reading from the env state."""

    def __init__(self, env):
        from svc.rl.grasp_env import N_EXTRA
        self.env = env
        self.ng = 4 if env.hand else 1
        self.n_svc = 6 + self.ng + N_EXTRA
        self.kt = np.asarray(env.spec.current.kt)
        self.reset()

    def reset(self):
        self.mass, self.fz = 0.0, None

    def frame(self, o: np.ndarray) -> dict:
        e, ng = self.env, self.ng
        f = e.f_true
        true = np.concatenate([f[:3] / 5.0, f[3:6] / 0.5, f[6:6 + ng] / 5.0])
        grip = float(f[6:6 + ng].sum() if e.hand else f[6])
        if grip > e.cfg.svc_plus.grip_hold and getattr(e, "lifted", False):
            self.mass = float(e.mass)
        fz = float(f[2])
        jump = 0.0 if self.fz is None else max(0.0, fz - self.fz)
        self.fz = fz
        contact = float(np.linalg.norm(f[:3]) > 0.5 or grip > 0.5)
        q, _, i = e.meas
        return dict(base=o[:-self.n_svc], svc=o[-self.n_svc:], true=true,
                    plus=np.array([self.mass, jump, contact, 0.0]) * PLUS_SCALE,
                    cur=i * self.kt / e.tau_scale, q=np.asarray(q, float))


def teacher_obs(fr: dict) -> np.ndarray:
    """oracle_plus layout: [base | true force tail | plus extras]."""
    return np.concatenate([fr["base"], fr["true"], fr["plus"]]).astype(np.float32)


def _episodes(args) -> list[dict]:
    seeds, teacher, task, robot, env_args = args
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    torch.set_num_threads(1)
    env = make_env(task, robot, env_args)
    rec = Recorder(env)
    vn = VecNormalize.load(str(teacher / "vecnorm.pkl"), DummyVecEnv([lambda: env]))
    vn.training, vn.norm_reward = False, False
    model = PPO.load(teacher / "ppo", device="cpu")
    out = []
    for k in seeds:
        rec.reset()
        o, _ = env.reset(seed=int(k), options=dict(demo=False, replay=True))
        frames, acts = [rec.frame(o)], []
        done = False
        while not done:
            a, _ = model.predict(vn.normalize_obs(teacher_obs(frames[-1])[None]), deterministic=True)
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
    p.add_argument("--out", default=str(BTP / "data/il/weight_sort_vx300s"))
    p.add_argument("--teacher", default=str(TEACHER))
    p.add_argument("--seeds", type=int, nargs=2, default=[0, 3000])
    p.add_argument("--chunk", type=int, default=25)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--check", type=int, default=0, help="run the teacher on eval seeds 10000.. and compare")
    a = p.parse_args()
    teacher = Path(a.teacher)
    targs = json.loads((teacher / "args.json").read_text())
    task, robot, env_args = targs["task"], targs["robot"], targs.get("env") or []
    if a.check:
        eps = _episodes((list(range(10000, 10000 + a.check)), teacher, task, robot, env_args))
        ref = {r["seed"]: r["outcome"] for r in map(json.loads, (teacher / "eval_v2.jsonl").read_text().splitlines())}
        same = sum(ref.get(e["seed"]) == e["outcome"] for e in eps)
        for e in eps:
            print(e["seed"], e["outcome"], "eval_v2:", ref.get(e["seed"]), "steps", len(e["act"]))
        print(f"match {same}/{len(eps)}")
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps(dict(teacher=str(teacher), task=task, robot=robot, env=env_args,
                                                   seeds=a.seeds), indent=1))
    jobs = []
    for s in range(a.seeds[0], a.seeds[1], a.chunk):
        f = out / f"demos_{s:06d}.npz"
        if not f.exists():
            jobs.append((list(range(s, min(s + a.chunk, a.seeds[1]))), teacher, task, robot, env_args))
    print(f"{len(jobs)} chunks to record", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for eps in pool.imap_unordered(_episodes, jobs):
            s = eps[0]["seed"]
            flat = {}
            for j, e in enumerate(eps):
                for key, v in e.items():
                    flat[f"{j}/{key}"] = np.asarray(v)
            np.savez_compressed(out / f"demos_{s:06d}.npz", **flat)
            n_ok = sum(e["outcome"] == "placed" for e in eps)
            print(f"seeds {s}..: {n_ok}/{len(eps)} placed", flush=True)


if __name__ == "__main__":
    main()
