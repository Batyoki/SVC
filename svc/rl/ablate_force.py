"""Force-channel ablation: does a trained policy actually use its force channel?

Re-runs the deterministic full-task evaluation of a finished run (same episode seeds 10000.. as eval.json, so the
comparison is paired episode by episode) with the force channel replaced by its training mean (0 after the saved
VecNormalize), i.e. the policy sees "average force, always". If success falls and crushing rises, the policy relies
on force; if nothing changes, it ignores the channel (and any gain over blind came from elsewhere).

  python -m svc.rl.ablate_force data/rl/vx300s/svc-residualgripperTrue_s0 [--n 150] [--budget 500]

Results go to <run>/ablate_force.jsonl, one episode per line, so a command killed at the 10-minute wall time keeps
what it finished and the next call continues (slurm/ablate_gen.py drives it through slurm/cpu_pack.sbatch).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

FORCE_OBS = ("svc", "svc_basic", "oracle", "current", "cat", "cat_h20", "svc_h10", "oracle_plus", "oracle_plus_h10")


def force_slice(env):
    """The force channel is the tail of the observation (svc/rl/grasp_env.py: GraspEnv._obs); for the variants of
    svc/rl/obs_variants.py an index array (base tail + extras + history)."""
    if hasattr(env, "force_index"):
        return env.force_index("all")
    n = env.idx.n
    n_force = 6 + (4 if env.hand else 1)
    from svc.rl.grasp_env import N_EXTRA
    extra = {"svc": n_force + N_EXTRA, "svc_basic": n_force, "oracle": n_force, "current": n}[env.cfg.obs]
    return slice(env.n_obs - extra, env.n_obs)


def done_seeds(path: Path) -> set[int]:
    if not path.exists():
        return set()
    return {json.loads(l)["seed"] for l in path.read_text().splitlines() if l.strip()}


def part_slice(env, part: str) -> slice:
    """'all' = the whole force channel; for obs=svc also 'wrench' (wrench + grip forces) or 'extra' (m̂, onset,
    P(contact), σ_F: the derived features, see svc/rl/svc_channel.py)."""
    if hasattr(env, "force_index"):
        return env.force_index(part)
    sl = force_slice(env)
    if part == "all":
        return sl
    from svc.rl.grasp_env import N_EXTRA
    if env.cfg.obs != "svc":
        raise SystemExit("--part wrench/extra needs obs=svc")
    return slice(sl.start, sl.stop - N_EXTRA) if part == "wrench" else slice(sl.stop - N_EXTRA, sl.stop)


def run(run_dir: Path, n: int = 150, budget: float = 1e9, mask: bool = True, part: str = "all") -> int:
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from svc.rl import tasks
    from svc.rl.train_ppo import env_kw

    torch.set_num_threads(1)
    a = json.loads((run_dir / "args.json").read_text())
    if a["obs"] not in FORCE_OBS:
        raise SystemExit(f"{run_dir}: obs={a['obs']} has no force channel")
    out = run_dir / (("ablate_force.jsonl" if part == "all" else f"ablate_force_{part}.jsonl") if mask
                     else "ablate_check.jsonl")   # check: no mask, must match eval.json
    todo = [k for k in range(10_000, 10_000 + n) if k not in done_seeds(out)]
    if not todo:
        return 0
    # Rebuild the env per evaluation chunk exactly as train_ppo.evaluate does (np.array_split over min(envs, 30)
    # workers): GraspEnv.reset draws one extra random number once its handover bank holds 8 states, so an episode's
    # scene depends on how many episodes the same env ran before it. A chunk that is partly done is replayed from its
    # start (only new seeds are written).
    model = PPO.load(run_dir / "ppo", device="cpu")
    n_eval = int(a.get("eval_n", 300)) // 2           # the chunking of eval.json, independent of n
    chunks = [c[c < 10_000 + n] for c in np.array_split(np.arange(10_000, 10_000 + n_eval),
                                                         max(1, min(a.get("envs", 16), 30)))]
    chunks = [c for c in chunks if len(c)]
    t0 = time.time()
    with out.open("a") as fh:
        for chunk in chunks:
            if not set(map(int, chunk)) & set(todo):
                continue
            if time.time() - t0 > budget:
                break
            env = tasks.make(a["task"], a["robot"], a["obs"], 0, a["reward"],
                             **{**env_kw(a["env"]), "demo_reuse": 0.0})
            vn = VecNormalize.load(str(run_dir / "vecnorm.pkl"), DummyVecEnv([lambda: env]))
            vn.training, vn.norm_reward = False, False
            sl = part_slice(env, part)
            for k in map(int, chunk):
                o, _ = env.reset(seed=k, options=dict(demo=False))
                done = False
                while not done:
                    x = vn.normalize_obs(o[None]).copy()
                    if mask:
                        x[:, sl] = 0.0               # training mean of every force feature
                    act, _ = model.predict(x, deterministic=True)
                    o, r, term, trunc, info = env.step(act[0])
                    done = term or trunc
                if k in todo:
                    fh.write(json.dumps(dict(seed=k, outcome=info.get("outcome", "timeout"), obj=info.get("obj", "-"),
                                             max_grip=float(info.get("max_grip", 0.0)),
                                             f_break=float(info.get("f_break", np.inf))), default=float) + "\n")
                    fh.flush()
    return len(todo) - len(done_seeds(out) & set(todo))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--no-mask", action="store_true", help="sanity check: reproduce eval.json episodes")
    ap.add_argument("--budget", type=float, default=1e9, help="stop starting new episodes after this many seconds")
    ap.add_argument("--part", default="all", choices=("all", "wrench", "extra"),
                    help="mask only part of the svc channel (writes ablate_force_<part>.jsonl)")
    a = ap.parse_args()
    left = run(a.run_dir, a.n, a.budget, not a.no_mask, a.part)
    print(f"{a.run_dir}: {left} episodes left")


if __name__ == "__main__":
    main()
