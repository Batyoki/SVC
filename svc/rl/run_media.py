"""Videos and simple graphs for one RL run, saved inside the run directory so they stay linked to it.

    python -m svc.rl.run_media data/rl/vx300s/svc_s7                  # latest checkpoint (or the final policy)
    python -m svc.rl.run_media data/rl_tasks/wipe/vx300s/oracle_s7 --episodes 2 --ckpt final

Writes <run>/media/:
  curve.png                      training curve: success and failure shares vs steps (progress.csv)
  ep<k>_<outcome>/camera.mp4     the episode, 20 fps (one control step per frame, real time), free camera
  ep<k>_<outcome>/force.mp4      synced graph: the force channel the policy sees vs the true force
  ep<k>_<outcome>/summary.png    the same signals as a static figure (+ grip, reward)
  README.md                      which run, checkpoint, config and episode seeds produced the files
Episodes: the first success and the first failure among up to --search fixed-seed episodes (deterministic actions).
"""

from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path

import numpy as np

from svc.utils.paths import BTP_ROOT

C_SVC, C_TRUE, C_OK, C_BAD = "#2a78d6", "#c3c2b7", "#1baf7a", "#d95926"
# one colour per failure kind across tasks (success is C_OK)
C_OUT = {"crushed": "#d95926", "jammed": "#d95926", "pressed_hard": "#d95926", "dropped": "#eda100",
         "lost": "#8a5cc2", "wrong_bin": "#a0522d", "timeout": "#8a8a85", "unstable": "#cccccc"}


def load_policy(run: Path, ckpt: str):
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from svc.rl import tasks
    from svc.rl.train_ppo import ckpt_steps
    cfg = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
    parts = run.parts
    task = cfg.get("task", "grasp" if "rl_tasks" not in parts else parts[parts.index("rl_tasks") + 1])
    robot = cfg.get("robot", run.parent.name)
    obs = cfg.get("obs", run.name.rsplit("_s", 1)[0].split("-")[0])
    reward = cfg.get("reward", "shaped")
    algo = cfg.get("algo", "ppo")
    if ckpt == "final" or (ckpt == "latest" and (run / "ppo.zip").exists()):
        model_p, vn_p = run / "ppo.zip", run / "vecnorm.pkl"
    else:
        cks = sorted(run.glob("ckpt_*k.zip"), key=ckpt_steps)
        model_p = cks[-1] if ckpt == "latest" else run / f"ckpt_{ckpt}.zip"
        vn_p = run / f"vecnorm_{model_p.stem[5:]}.pkl"
    model = (SAC if algo == "sac" else PPO).load(model_p, device="cpu")
    from svc.rl.train_ppo import env_kw
    kw = {**env_kw(cfg.get("env")), "demo_reuse": 0.0}
    env = tasks.make(task, robot, obs, 0, reward, **kw)
    if obs == "svc" and model.observation_space.shape != env.observation_space.shape:
        obs = "svc_basic"                      # runs trained before svc_channel.py (2026-11-05): the basic channel
        env = tasks.make(task, robot, obs, 0, reward, **kw)
    vn = VecNormalize.load(str(vn_p), DummyVecEnv([lambda: env]))
    vn.training, vn.norm_reward = False, False
    return env, vn, model, dict(task=task, robot=robot, obs=obs, reward=reward, algo=algo, model=model_p.name)


def rollout(env, vn, model, seed: int, demo: bool, render=None):
    o, _ = env.reset(seed=seed, options=dict(demo=demo))
    rows, frames, done, ret = [], [], False, 0.0
    ng = 4 if env.hand else 1
    while not done:
        act, _ = model.predict(vn.normalize_obs(o[None]), deterministic=True)
        o, r, te, tr, info = env.step(act[0])
        done = te or tr
        ret += r
        f_pol = env.f_svc if env.cfg.obs in ("svc", "svc_basic") else (env.f_true if env.cfg.obs == "oracle" else None)
        rows.append(dict(t=env.t / env.cfg.ctrl_hz, fz_true=float(env.f_true[2]),
                         fz_pol=float(f_pol[2]) if f_pol is not None else np.nan,
                         grip_true=float(env.f_true[6:6 + ng].sum()),
                         grip_pol=float(f_pol[6:6 + ng].sum()) if f_pol is not None else np.nan, ret=ret))
        if render is not None:
            frames.append(render(env))
    return rows, frames, info


def make_renderer(env, size=(960, 540)):
    import mujoco
    env.model.vis.global_.offwidth = max(env.model.vis.global_.offwidth, size[0])
    env.model.vis.global_.offheight = max(env.model.vis.global_.offheight, size[1])
    r = mujoco.Renderer(env.model, size[1], size[0])
    r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
    cam = mujoco.MjvCamera()
    c = env.scene_cfg
    look = np.array([*(np.add(c["pick_xy"], c["place_xy"]) / 2), c["stand_h"] + 0.05])
    cam.lookat[:] = look
    cam.distance, cam.azimuth, cam.elevation = 0.9, 200.0, -28.0

    def f(e):
        r.update_scene(e.data, camera=cam)
        return r.render().copy()
    return f


def summary_png(rows, meta, outcome, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.array([x["t"] for x in rows])
    fig, ax = plt.subplots(3, 1, figsize=(7, 6), sharex=True)
    for a, k, lab in ((ax[0], "fz", "Fz at the grasp point [N]"), (ax[1], "grip", "grip force [N]")):
        a.plot(t, [x[k + "_true"] for x in rows], color="#555", lw=1.4, ls="--", label="true")
        if not np.all(np.isnan([x[k + "_pol"] for x in rows])):
            a.plot(t, [x[k + "_pol"] for x in rows], color=C_SVC, lw=1.4, label=f"policy sees ({meta['obs']})")
        a.set_ylabel(lab, fontsize=9)
        a.legend(frameon=False, fontsize=8)
    ax[2].plot(t, [x["ret"] for x in rows], color=C_OK if outcome == meta.get("success") else C_BAD, lw=1.6)
    ax[2].set_ylabel("return so far", fontsize=9)
    ax[2].set_xlabel("time [s]")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{meta['task']} / {meta['robot']} / {meta['obs']} ({meta['reward']}, {meta['algo']}): {outcome}",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def curve_png(run: Path, meta, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    p = run / "progress.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    cols = [c for c in df.columns if c not in ("steps", "minutes", "episodes", "return")]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for c in cols:
        if df[c].max() <= 0:
            continue
        good = c == meta.get("success")
        if c.endswith("_full"):           # success of the full-task training episodes only (since 2026-11-07)
            ax.plot(df.steps / 1e6, df[c], lw=2.0, ls="--", color=C_OK, label=c.replace("_", " (") + ")")
            continue
        ax.plot(df.steps / 1e6, df[c], lw=2.4 if good else 1.2, color=C_OK if good else C_OUT.get(c, "#444"),
                label=c, alpha=1.0 if good else 0.85)
    ax.set_xlabel("training steps [M]")
    ax.set_ylabel("share of training episodes")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8, ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"{meta['task']} / {meta['robot']} / {meta['obs']} ({meta['reward']}, {meta['algo']})", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ckpt", default="latest", help="latest | final | <k>k (e.g. 3000k)")
    ap.add_argument("--search", type=int, default=8)
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    from svc.render.synced import Graph, VideoSet
    from svc.rl import tasks
    run = Path(a.run) if Path(a.run).is_absolute() else BTP_ROOT / a.run
    env, vn, model, meta = load_policy(run, a.ckpt)
    meta["success"] = tasks.success(meta["task"])
    out = run / "media"
    out.mkdir(exist_ok=True)
    curve_png(run, meta, out / "curve.png")
    render = None if a.no_video else make_renderer(env)
    kept, notes = {}, []
    for k in range(a.search):
        seed = 10_000 + k
        rows, frames, info = rollout(env, vn, model, seed, demo=False, render=render)
        oc = info.get("outcome", "timeout")
        kind = "success" if oc == meta["success"] else "failure"
        if kind in kept:
            continue
        kept[kind] = oc
        d = out / f"ep{seed}_{oc}"
        d.mkdir(exist_ok=True)
        summary_png(rows, meta, oc, d / "summary.png")
        if frames:
            t = np.array([x["t"] for x in rows])
            vals = np.array([[x["fz_true"], x["fz_pol"]] for x in rows])
            lo, hi = np.nanpercentile(vals, 1) - 3, np.nanpercentile(vals, 99) + 3
            g = Graph("force", t, f"Fz at the grasp point: true vs what the {meta['obs']} policy sees", "N",
                      (lo, hi))
            g.line(vals[:, 0], C_TRUE, "true", true=True)
            if not np.all(np.isnan(vals[:, 1])):
                g.line(np.nan_to_num(vals[:, 1]), C_SVC, meta["obs"])
            g.finish()
            vs = VideoSet(d, fps=int(env.cfg.ctrl_hz))
            for i, fr in enumerate(frames):
                vs.write("camera", fr)
                vs.write("force", g.frame(i))
            vs.close()
        notes.append(f"| ep{seed}_{oc} | seed {seed}, {kind}, {len(rows)} steps, return {rows[-1]['ret']:.2f}, "
                     f"metrics {info.get('metrics', {})} |")
        if len(kept) == 2:
            break
    (out / "README.md").write_text("\n".join([
        f"# Media for {run.relative_to(BTP_ROOT)}", "",
        f"task {meta['task']}, robot {meta['robot']}, observation set {meta['obs']}, reward {meta['reward']}, "
        f"algorithm {meta['algo']}, policy file {meta['model']} (config.json in the run dir has every argument).",
        "Episodes: fixed seeds from 10000, deterministic actions, full task (no handover).", "",
        "| folder | episode |", "|---|---|", *notes, "",
        "curve.png: share of training episodes per outcome vs training steps (progress.csv)."]) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
