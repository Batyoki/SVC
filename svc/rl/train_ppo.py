"""PPO (or SAC) on the force-sensing RL tasks (svc/rl/tasks.py), one run per (task, robot, observation set, reward
variant, algorithm, seed).

    python -m svc.rl.train_ppo --robot vx300s --obs svc --seed 0 --steps 20e6 --envs 16
    python -m svc.rl.train_ppo --task weight_sort --robot ur5e_leap --obs svc --reward gentle --algo sac ...
    python -m svc.rl.train_ppo --robot vx300s --obs svc --seed 0 --eval-only     # evaluate the saved policy
    python -m svc.rl.train_ppo ... --resume          # continue from the latest checkpoint (after the 12 h limit)

Outputs in run_dir(): data/rl/<robot>/<tag>_s<seed>/ for the grasp task, data/rl_tasks/<task>/<robot>/<tag>_s<seed>/
otherwise, tag = obs[-reward][-algo] (defaults "shaped" and "ppo" left out, so older runs keep their names);
config.json (every argument), progress.csv (outcome rates during training), ppo.zip + vecnorm.pkl
(final), ckpt_<k>k.zip + vecnorm_<k>k.pkl (every --ckpt steps, the last two kept, and once more when --hours runs
out: the run then stops cleanly and the next job resumes it), eval.json (fixed evaluation: 150 full-task + 150
handover episodes, seeds 10_000+, deterministic actions).
Runner for the whole matrix: outputs/cmds/rl_matrix.sh (SLURM, slurm/rl.sbatch).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):   # one thread per env process
    os.environ.setdefault(_v, "1")

import argparse
import json
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np

from svc.utils.paths import BTP_ROOT

OUTCOMES = ("placed", "crushed", "dropped", "lost", "timeout")     # grasp task; others: svc.rl.tasks.outcomes()


def ckpt_steps(p: Path) -> int:
    return int(p.stem.split("_")[1][:-1]) * 1000


def env_kw(pairs) -> dict:
    """--env KEY=VALUE overrides of the task config (numbers parsed as float/int, true/false as bool)."""
    out = {}
    for p in pairs or []:
        k, v = p.split("=", 1)
        out[k] = {"true": True, "false": False}.get(v.lower(), None)
        if out[k] is None:
            out[k] = int(v) if v.lstrip("-").isdigit() else float(v)
    return out


def run_dir(robot: str, obs: str, seed: int, task: str = "grasp", reward: str = "shaped", algo: str = "ppo",
            env=None) -> Path:
    tag = obs + (f"-{reward}" if reward != "shaped" else "") + (f"-{algo}" if algo != "ppo" else "")
    tag += "".join(f"-{k.replace('_', '')}{v}" for k, v in sorted(env_kw(env).items()))
    root = BTP_ROOT / "data" / "rl" if task == "grasp" else BTP_ROOT / "data" / "rl_tasks" / task
    return root / robot / f"{tag}_s{seed}"


def rdir(a) -> Path:
    return run_dir(a.robot, a.obs, a.seed, a.task, a.reward, a.algo, a.env)


def train(a) -> None:
    import torch
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

    from svc.rl import tasks

    OUTCOMES, SUCCESS = tasks.outcomes(a.task), tasks.success(a.task)
    Algo = SAC if a.algo == "sac" else PPO
    torch.set_num_threads(4)
    out = rdir(a)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))
    venv = SubprocVecEnv([tasks.make_env(a.task, a.robot, a.obs, 1000 * a.seed + i, a.reward, **env_kw(a.env)) for i in range(a.envs)],
                         start_method="fork")
    venv = VecMonitor(venv, info_keywords=("outcome",))
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)

    class Log(BaseCallback):
        """Outcome rates over the last 500 episodes, written every ~200k steps."""

        def __init__(self, append: bool = False):
            super().__init__()
            self.recent, self.next_log, self.t0 = deque(maxlen=500), 0, time.time()
            self.ret = deque(maxlen=500)
            self.full = deque(maxlen=200)     # success of full-task training episodes (handed over after the tare)
            if not append:
                (out / "progress.csv").write_text("steps,minutes,episodes,return," + ",".join(OUTCOMES) +
                                                  f",{SUCCESS}_full\n")
            self.n_ep = 0

        def _on_step(self) -> bool:
            if a.anneal and self.num_timesteps >= getattr(self, "next_anneal", 0):
                # --anneal KEY=START:END:STEPS: linear schedule of one env config field over training steps
                for spec in a.anneal:
                    key, rest = spec.split("=", 1)
                    v0, v1, n = (float(x) for x in rest.split(":"))
                    v = v0 + (v1 - v0) * min(1.0, self.num_timesteps / n)
                    self.training_env.env_method("set_cfg", key, v)
                self.next_anneal = self.num_timesteps + 50_000
            for info in self.locals["infos"]:
                if "episode" in info:
                    self.recent.append(info.get("outcome", "timeout"))
                    if info.get("case", "full") == "full":
                        self.full.append(info.get("outcome") == SUCCESS)
                    self.ret.append(info["episode"]["r"])
                    self.n_ep += 1
            if self.num_timesteps >= self.next_log and self.recent:
                c = Counter(self.recent)
                row = [self.num_timesteps, (time.time() - self.t0) / 60, self.n_ep, float(np.mean(self.ret))] + \
                      [c[o] / len(self.recent) for o in OUTCOMES] + \
                      [float(np.mean(self.full)) if self.full else 0.0]
                with open(out / "progress.csv", "a") as f:
                    f.write(",".join(f"{x:.4g}" if isinstance(x, float) else str(x) for x in row) + "\n")
                print(f"{self.num_timesteps / 1e6:6.2f}M  return {row[3]:7.2f}  " +
                      "  ".join(f"{o} {c[o] / len(self.recent):.2f}" for o in OUTCOMES) +
                      f"  | {SUCCESS} (full task) {row[-1]:.2f}", flush=True)
                self.next_log += 200_000
            out_of_time = (time.time() - self.t0) / 3600 > a.hours
            if out_of_time or (a.ckpt and self.num_timesteps // a.ckpt != (self.num_timesteps - a.envs) // a.ckpt):
                k = self.num_timesteps // 1000
                self.model.save(out / f"ckpt_{k}k")
                venv.save(str(out / f"vecnorm_{k}k.pkl"))
                for old in sorted(out.glob("ckpt_*k.zip"), key=ckpt_steps)[:-2]:
                    old.unlink()
                    (out / f"vecnorm_{old.stem[5:]}.pkl").unlink(missing_ok=True)
            if out_of_time:
                print(f"time budget ({a.hours} h) used at {self.num_timesteps / 1e6:.2f}M steps: checkpointed, "
                      "stopping (resume with --resume)", flush=True)
                self.stopped = True
                return False
            return True

    ckpts = sorted(out.glob("ckpt_*k.zip"), key=ckpt_steps)
    if a.resume and ckpts:            # continue after a job time limit: latest checkpoint + its normalisation
        last = ckpts[-1]
        venv = VecNormalize.load(str(out / f"vecnorm_{last.stem[5:]}.pkl"), venv.venv)
        model = Algo.load(last, env=venv, device="cpu")
        done = model.num_timesteps
        print(f"resumed from {last.name} ({done / 1e6:.2f}M steps)", flush=True)
    elif a.algo == "sac":
        # off-policy baseline: replay buffer, entropy-tuned; one gradient step per 4 env transitions
        model = SAC("MlpPolicy", venv, learning_rate=3e-4, buffer_size=1_000_000, batch_size=512, gamma=0.99,
                    tau=0.005, train_freq=1, gradient_steps=max(1, a.envs // 4), learning_starts=20_000,
                    policy_kwargs=dict(net_arch=[256, 256]), seed=a.seed, device="cpu", verbose=0)
        done = 0
    else:
        model = PPO("MlpPolicy", venv, n_steps=a.n_steps, batch_size=a.batch, n_epochs=5, learning_rate=3e-4,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
                    policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=-0.5),
                    seed=a.seed, device="cpu", verbose=0)
        done = 0
    log = Log(append=done > 0)
    log.next_log, log.stopped = done, False
    model.learn(total_timesteps=max(0, int(a.steps) - done), callback=log, reset_num_timesteps=done == 0)
    if log.stopped and not a.eval_on_stop:
        venv.close()
        return
    model.save(out / "ppo")
    venv.save(str(out / "vecnorm.pkl"))
    venv.close()
    json.dump(vars(a), open(out / "args.json", "w"), indent=1)
    evaluate(a, a.eval_n)


def _eval_chunk(args) -> list[dict]:
    """Episodes seeds[...] of one evaluation case in one process (fixed seeds: the same episodes for every observation
    set; no handover-state reuse)."""
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from stable_baselines3 import SAC

    from svc.rl import tasks
    a, seeds, demo = args
    torch.set_num_threads(1)
    out = rdir(a)
    env = tasks.make(a.task, a.robot, a.obs, 0, a.reward, **{**env_kw(a.env), "demo_reuse": 0.0})
    vn = VecNormalize.load(str(out / "vecnorm.pkl"), DummyVecEnv([lambda: env]))
    vn.training, vn.norm_reward = False, False
    model = (SAC if a.algo == "sac" else PPO).load(out / "ppo", device="cpu")
    rows = []
    for k in seeds:
        o, _ = env.reset(seed=int(k), options=dict(demo=demo))
        done = False
        while not done:
            act, _ = model.predict(vn.normalize_obs(o[None]), deterministic=True)
            o, r, term, trunc, info = env.step(act[0])
            done = term or trunc
        rows.append(dict(outcome=info.get("outcome", "timeout"), obj=info.get("obj", "-"), mass=info.get("mass", 0.0),
                         max_grip=info.get("max_grip", 0.0), f_break=info.get("f_break", np.inf),
                         case="handover" if demo else "full", **info.get("metrics", {})))
    return rows


def _summary(rows: list[dict], outcomes=OUTCOMES) -> dict:
    c, n = Counter(r["outcome"] for r in rows), len(rows)
    base = {"outcome", "obj", "mass", "max_grip", "f_break", "case"}
    extra = sorted({k for r in rows for k, v in r.items() if k not in base and isinstance(v, (int, float))})
    return dict(n=n, **{o: c[o] / n for o in outcomes},
                per_object={o: {k: sum(r["outcome"] == k for r in rows if r["obj"] == o) /
                                   max(1, sum(r["obj"] == o for r in rows)) for k in outcomes}
                            for o in sorted({r["obj"] for r in rows})},
                grip_ratio=float(np.median([r["max_grip"] / r["f_break"] for r in rows])),
                metrics={k: float(np.nanmean([r.get(k, np.nan) for r in rows])) for k in extra})


def evaluate(a, n: int = 300) -> dict:
    """Deterministic policy on fixed seeds, two cases of n/2 episodes: "full" (handed over right after the scripted
    tare: the policy approaches, grasps, carries and places by itself; the headline numbers) and "handover"
    (handed over part-way, as in most training episodes)."""
    import multiprocessing as mp

    from svc.rl import tasks as T
    outcomes = T.outcomes(a.task)
    jobs = max(1, min(a.envs, 30))
    cases = {"full": False, "handover": True}
    work = [(a, chunk, demo) for demo in cases.values()
            for chunk in np.array_split(np.arange(10_000, 10_000 + n // 2), jobs) if len(chunk)]
    with mp.get_context("fork").Pool(jobs) as pool:
        rows = [r for part in pool.map(_eval_chunk, work) for r in part]
    full = [r for r in rows if r["case"] == "full"]
    res = dict(task=a.task, robot=a.robot, obs=a.obs, reward=a.reward, algo=a.algo, seed=a.seed,
               **_summary(full, outcomes), handover=_summary([r for r in rows if r["case"] == "handover"], outcomes),
               episodes=rows)
    (rdir(a) / "eval.json").write_text(json.dumps(res, indent=1, default=float))
    OUTCOMES = outcomes
    print("eval full", {o: round(res[o], 3) for o in OUTCOMES},
          "handover", {o: round(res["handover"][o], 3) for o in OUTCOMES}, flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    from svc.rl.rewards import VARIANTS
    from svc.rl.tasks import TASKS
    ap.add_argument("--task", default="grasp", choices=sorted(TASKS))
    ap.add_argument("--reward", default="shaped", choices=sorted(VARIANTS))
    ap.add_argument("--algo", default="ppo", choices=["ppo", "sac"])
    ap.add_argument("--robot", default="vx300s")
    ap.add_argument("--obs", default="svc", choices=["blind", "svc", "svc_basic", "oracle", "current",
                                                     "cat", "cat_h20", "svc_h10", "oracle_plus", "oracle_plus_h10"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--env", action="append", help="task config override KEY=VALUE (repeatable), e.g. demo_reset=0.8; "
                                                   "recorded in the run dir name and config.json")
    ap.add_argument("--steps", type=float, default=20e6)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--anneal", action="append", default=[],
                    help="KEY=START:END:STEPS linear schedule of an env config field (2026-11-28 reverse curriculum), "
                         "e.g. scratch_handover=0.8:0.0:15e6; start with --env KEY=START so the run folder differs")
    ap.add_argument("--n-steps", type=int, default=256, help="rollout length per env")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--ckpt", type=int, default=1_000_000)
    ap.add_argument("--hours", type=float, default=11.0, help="checkpoint and stop after this much wall time")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--eval-n", type=int, default=300, help="evaluation episodes (half full task, half handover)")
    ap.add_argument("--resume", action="store_true", help="continue from the latest ckpt_<N>M.zip in the run dir")
    ap.add_argument("--skip-done", action="store_true", help="do nothing if the run already has eval.json")
    ap.add_argument("--eval-on-stop", action="store_true", help="evaluate also when --hours ran out (pilots)")
    a = ap.parse_args()
    if a.skip_done and (rdir(a) / "eval.json").exists():
        print("already evaluated:", rdir(a))
        return
    evaluate(a, a.eval_n) if a.eval_only else train(a)


if __name__ == "__main__":
    main()
