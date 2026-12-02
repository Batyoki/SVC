"""Score the RL svc channel improvements (svc/rl/svc_channel.py) against ground truth on scripted pick-and-place
replays: every variant on the same episodes (same seeds, so the physics is identical), all variants logged.

    python analysis/svc_channel_report.py --robot vx300s --episodes 16
    -> data/svc_plus/<robot>.json (all metrics, every variant), outputs/figures/svc_plus/<robot>_*.png (simple)

Metrics (lower is better unless noted):
  wrench_rms_free / _carry  force RMS error [N] vs the true grasp-point wrench before the grasp / while carried
  contact_rms_carry         force RMS error of the contact-only wrench (payload removed) vs true - m g  [N]
  payload_err               |m̂ - m| / m at the end of the carry
  touch_latency             touchdown detection delay [control steps] after the true tray contact (>1 N)
  touch_miss / false_carry  share of episodes with no detection / a detection during the carry (false alarm)
  (every metric: median over episodes; blown_share = episodes with > 20 N free-motion wrench error)
  grip_rms                  grip force RMS error on held steps [N] (hand: per finger)
  contact_auc               AUC of P(contact) against the true "anything touching" (higher is better)
"""

from __future__ import annotations

import argparse
import dataclasses
import json

import mujoco
import numpy as np

from svc.utils.paths import BTP_ROOT

G = 9.81
VARIANTS = {
    "basic": None,                                             # svc_basic
    "plus": {},                                                # all five, defaults
    "plus_nobias": dict(bias_fit=False),
    "plus_prior0.01": dict(rls_prior=0.01),
    "plus_prior1": dict(rls_prior=1.0),
    "plus_onset_norm": dict(onset_mode="norm"),
    "plus_nopayload": dict(payload=False),
    "plus_calib": dict(grip_calib=True),
}


def episode(robot: str, variant, seed: int):
    from svc.rl.grasp_env import GraspEnv, GraspEnvConfig
    from svc.rl.grip_ref import scripted_kw
    from svc.rl.svc_channel import SVCPlusConfig
    from svc.sim.pick_place import PHASES, config_for, plan
    kw = dict(robot=robot, demo_reuse=0.0, horizon_s=30.0)
    if variant is None:
        env = GraspEnv(GraspEnvConfig(obs="svc_basic", **kw), seed=0)
    else:
        env = GraspEnv(GraspEnvConfig(obs="svc", svc_plus=SVCPlusConfig(**variant), **kw), seed=0)
    env.reset(seed=seed, options=dict(demo=False, replay=False))
    env.f_break = np.inf
    d, m = env.data, env.model
    pos, _ = env._obj_state()
    cfg = config_for(robot, env.objects[env.k_obj], t_free=0.5, t_weigh=1.0, **scripted_kw(env, True))
    qpos, qvel = d.qpos.copy(), d.qvel.copy()
    q_des, phase, _ = plan(cfg, m, d, env.idx, pos[:2], 1.0 / env.cfg.ctrl_hz)
    d.qpos[:], d.qvel[:] = qpos, qvel
    env.idx.set_state(d, q_des[0], np.zeros(env.idx.n))
    mujoco.mj_forward(m, d)
    env.est.reset(env.idx.q(d), np.zeros(env.idx.n))
    if env.svcp is not None:
        env.svcp.reset()
    rows = []
    for k in range(len(q_des)):
        env.taring = PHASES[phase[k]] == "tare"
        if env.taring and (k == 0 or phase[k - 1] != phase[k]):
            env.tare, env.tare_n = np.zeros(6), 0
        env.step(None, q_des=q_des[k], check=False)
        objf = env._obj_forces()
        from svc.sim.ground_truth import robot_contacts
        ft = env._true_forces(robot_contacts(m, d, env.idx), objf)
        touching = bool(sum(objf.values()) > 0.5 or np.linalg.norm(ft[:3]) > 1.0)
        rows.append(dict(ph=PHASES[phase[k]], svc=env.f_svc.copy(), true=ft, tray=env._tray_force(),
                         z=env._obj_state()[0][2], touching=touching))
    return env, rows


def score(env, rows) -> dict:
    ng = 4 if env.hand else 1
    ph = np.array([r["ph"] for r in rows])
    S = np.array([r["svc"] for r in rows])
    T = np.array([r["true"] for r in rows])
    tray = np.array([r["tray"] for r in rows])
    out = {}
    free = np.isin(ph, ["free", "move", "tare"])
    carry = np.isin(ph, ["carry", "weigh"])
    err = np.linalg.norm(S[:, :3] - T[:, :3], axis=1)
    out["wrench_rms_free"] = float(np.sqrt(np.mean(err[free] ** 2)))
    out["wrench_rms_carry"] = float(np.sqrt(np.mean(err[carry] ** 2)))
    # medians: the true contact wrench has impact spikes of a few hundred N that dominate any RMS
    out["wrench_med_free"] = float(np.median(err[free]))
    out["wrench_med_carry"] = float(np.median(err[carry]))
    plus = S.shape[1] > 6 + ng
    Tc = T[:, :3].copy()
    Tc[:, 2] += env.mass * G
    if plus:                                         # S is already contact-only (payload removed)
        out["contact_rms_carry"] = out["wrench_rms_carry"] = float(np.sqrt(np.mean(
            np.linalg.norm(S[carry, :3] - Tc[carry], axis=1) ** 2)))
        Sraw = S[:, :3].copy()
        Sraw[:, 2] -= S[:, 6 + ng] * G
        out["wrench_rms_carry"] = float(np.sqrt(np.mean(np.linalg.norm(Sraw[carry] - T[carry, :3], axis=1) ** 2)))
        out["payload_err"] = float(abs(S[carry][-1, 6 + ng] - env.mass) / env.mass)
        out["contact_med_carry"] = float(np.median(np.linalg.norm(S[carry, :3] - Tc[carry], axis=1)))
    else:
        # basic: the best a policy could do with a constant payload guess is the carry-average Fz
        Sc = S[:, :3].copy()
        Sc[:, 2] -= S[carry, 2].mean() if carry.any() else 0.0
        out["contact_rms_carry"] = float(np.sqrt(np.mean(np.linalg.norm(Sc[carry] - (Tc[carry] - [0, 0, 0]),
                                                                      axis=1) ** 2)))
        out["payload_err"] = float(abs(max(0.0, -S[carry, 2].mean() / G) - env.mass) / env.mass) if carry.any() else 1.0
        out["contact_med_carry"] = float(np.median(np.linalg.norm(Sc[carry] - Tc[carry], axis=1)))
    # touchdown: first step in lower/open with true tray force > 1 N
    low = np.isin(ph, ["lower", "open"])
    k_true = np.flatnonzero(low & (tray > 1.0))
    if plus:
        sig = S[:, 6 + ng + 1]                       # onset peak [N], against 3 x the channel's own 1-σ force noise
        det = sig > 3.0 * np.maximum(S[:, 6 + ng + 3], 1.0)
    else:
        fz0 = S[carry, 2].mean() if carry.any() else 0.0
        det = S[:, 2] - fz0 > max(3.0, 1.5 * env.mass * G)
    out["false_carry"] = float(det[carry].any())
    if len(k_true):
        k_det = np.flatnonzero(low & det & (np.arange(len(det)) >= k_true[0] - 2))
        out["touch_miss"] = float(len(k_det) == 0)
        out["touch_latency"] = float(k_det[0] - k_true[0]) if len(k_det) else np.nan
    else:
        out["touch_miss"], out["touch_latency"] = np.nan, np.nan
    held = T[:, 6:6 + ng].sum(1) > 0.5
    out["grip_rms"] = float(np.sqrt(np.mean((S[held, 6:6 + ng] - T[held, 6:6 + ng]) ** 2))) if held.any() else np.nan
    out["grip_med"] = float(np.median(np.abs(S[held, 6:6 + ng] - T[held, 6:6 + ng]))) if held.any() else np.nan
    if plus:
        y = np.array([r["touching"] for r in rows])
        p = S[:, 6 + ng + 2]
        if y.any() and (~y).any():
            from scipy.stats import rankdata
            rk = rankdata(p)
            out["contact_auc"] = float((rk[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))
    return out


def figure(robot, name, env, rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ng = 4 if env.hand else 1
    t = np.arange(len(rows)) / env.cfg.ctrl_hz
    S = np.array([r["svc"] for r in rows]); T = np.array([r["true"] for r in rows])
    tray = np.array([r["tray"] for r in rows])
    fig, ax = plt.subplots(3 if S.shape[1] > 6 + ng else 2, 1, figsize=(7, 6), sharex=True)
    ax[0].plot(t, T[:, 2], color="#444", lw=1.5, label="true Fz")
    ax[0].plot(t, S[:, 2], color="#2a78d6", lw=1.2, label=f"svc Fz ({name})")
    ax[0].set_ylabel("Fz at grasp [N]"); ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_ylim(np.percentile(T[:, 2], 1) - 5, np.percentile(T[:, 2], 99) + 5)
    ax[1].plot(t, T[:, 6:6 + ng].sum(1), color="#444", lw=1.5, label="true grip")
    ax[1].plot(t, S[:, 6:6 + ng].sum(1), color="#2a78d6", lw=1.2, label="svc grip")
    ax[1].set_ylabel("grip [N]"); ax[1].legend(frameon=False, fontsize=8)
    if len(ax) > 2:
        ax[2].plot(t, S[:, 6 + ng + 1], color="#2a78d6", lw=1.2, label="svc onset [N]")
        ax[2].plot(t, 10 * S[:, 6 + ng + 2], color="#eda100", lw=1.2, label="10 x P(contact)")
        ax[2].plot(t, np.minimum(tray, 30), color="#444", lw=1, ls="--", label="true tray force (cap 30)")
        ax[2].legend(frameon=False, fontsize=8)
    ax[-1].set_xlabel("time [s]")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{robot}: {name}, {env.objects[env.k_obj]}, m={env.mass:.2f} kg", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="vx300s")
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    a = ap.parse_args()
    figdir = BTP_ROOT / "outputs" / "figures" / "svc_plus"
    figdir.mkdir(parents=True, exist_ok=True)
    res = {}
    for name in a.variants.split(","):
        per = []
        for e in range(a.episodes):
            env, rows = episode(a.robot, VARIANTS[name], 40_000 + e)
            per.append(score(env, rows))
            if e == 0:
                figure(a.robot, name, env, rows, figdir / f"{a.robot}_{name}.png")
        keys = sorted({k for p in per for k in p})
        # median over episodes: a few episodes where the UR5e estimate diverges (> 20 N free-motion error) would
        # dominate a mean; they are counted separately
        res[name] = {k: float(np.nanmedian([p.get(k, np.nan) for p in per])) for k in keys}
        res[name]["blown_share"] = float(np.mean([p.get("wrench_med_free", 0) > 20 for p in per]))
        res[name]["episodes"] = per
        print(a.robot, name, {k: round(v, 3) for k, v in res[name].items() if k != "episodes"}, flush=True)
    out = BTP_ROOT / "data" / "svc_plus" / f"{a.robot}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(robot=a.robot, episodes=a.episodes, variants=VARIANTS, results=res), indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
