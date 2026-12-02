"""Weight sorting with object masses outside the training ranges: does the policy's mass cue extrapolate?

Current as Touch (arXiv:2607.03529) generalises only partly past its training load (350 g, OOD: 41.7 % stable).
The svc payload estimate m̂ is a measurement (svc/rl/svc_channel.py), so a policy that sorts by it should keep
sorting when light objects get lighter and heavy ones heavier; a policy that learned a map from raw current
history (obs=cat) need not. Eval-only, CPU, deterministic, fixed seeds (the same episodes for every run).

    python -m svc.rl.eval_ood_mass data/rl_tasks/weight_sort/vx300s/svc-residualgripperTrue_s0 [--n 100]

Writes <run>/eval_ood_mass.json: per range, the outcome rates and tray accuracy placed / (placed + wrong_bin).
Training ranges (svc/rl/weight_sort_env.py): gripper light 0.05-0.12 kg, heavy 0.25-0.35 kg (the jaws slip above
~0.4 kg, so "heavier" stays below that); hand light 0.10-0.25, heavy 0.60-0.90.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):   # one core per process (login node)
    os.environ.setdefault(_v, "1")

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

RANGES = {
    "train": None,
    "light_lighter": dict(light=(0.02, 0.05), light_hand=(0.04, 0.10)),
    "heavy_heavier": dict(heavy=(0.35, 0.40), heavy_hand=(0.90, 1.20)),
    "gap_narrow": dict(light=(0.12, 0.17), heavy=(0.20, 0.25), light_hand=(0.25, 0.40), heavy_hand=(0.45, 0.60)),
}


def run(run_dir: Path, n: int = 100) -> dict:
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from svc.rl import tasks
    from svc.rl.train_ppo import env_kw

    torch.set_num_threads(1)
    a = json.loads((run_dir / "args.json").read_text())
    assert a["task"] == "weight_sort", a["task"]
    model = PPO.load(run_dir / "ppo", device="cpu")
    res = {}
    for name, over in RANGES.items():
        env = tasks.make(a["task"], a["robot"], a["obs"], 0, a["reward"],
                         **{**env_kw(a["env"]), "demo_reuse": 0.0, **(over or {})})
        vn = VecNormalize.load(str(run_dir / "vecnorm.pkl"), DummyVecEnv([lambda: env]))
        vn.training, vn.norm_reward = False, False
        rows = []
        for k in range(20_000, 20_000 + n):
            o, _ = env.reset(seed=k, options=dict(demo=False))
            done = False
            while not done:
                act, _ = model.predict(vn.normalize_obs(o[None]), deterministic=True)
                o, r, te, tr, info = env.step(act[0])
                done = te or tr
            rows.append((info.get("outcome", "timeout"), bool(env.heavy), float(env.mass)))
        c = Counter(r[0] for r in rows)
        res[name] = dict(n=n, **{o: c[o] / n for o in env.OUTCOMES},
                         tray_acc=c["placed"] / max(1, c["placed"] + c["wrong_bin"]),
                         episodes=[dict(seed=20_000 + i, outcome=o, heavy=h, mass=m) for i, (o, h, m) in enumerate(rows)])
        print(run_dir.name, name, {k: round(v, 2) for k, v in res[name].items() if isinstance(v, float)}, flush=True)
    (run_dir / "eval_ood_mass.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    run(a.run_dir, a.n)


if __name__ == "__main__":
    main()
