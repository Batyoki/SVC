"""Model-based observer vs a learned torque model (svc/estimator/learned_torque.py) on the probe benchmark.

    python analysis/learned_torque_baseline.py --robot vx300s [--train 0 50] [--test 100 120]
    -> report/review/learned_torque_<robot>.json

Train: contact-free steps of the calibration episodes (the same split the observer's sigma is calibrated on; the
observer additionally knows the rigid-body model). Test: held-out episodes. Metrics per joint: residual RMSE against
the true external torque on all steps and on contact steps; whole-robot contact AUC of the whitened residual norm
(sigma per joint from the free steps of the training split, for both methods alike) against "any group in contact".
The observer's residual is the shipped estimator's (filter, friction identification, calibrated sigma).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from omegaconf import OmegaConf

from svc.data.episode_store import read_episode
from svc.estimator.learned_torque import LearnedTorque, windows
from svc.estimator.offline import residuals_only
from svc.robots.spec import load_robot_spec
from svc.utils.config import estimator_config
from svc.utils.paths import BTP_ROOT, CONFIG_DIR, DATA_DIR


def auc(score: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import rankdata
    if not y.any() or y.all():
        return float("nan")
    rk = rankdata(score)
    return float((rk[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def load(robot: str, eps):
    out = []
    for e in eps:
        a, at = read_episode(DATA_DIR / "probe" / robot / f"ep_{e:05d}.h5", keys=["q", "qd", "current", "tau_ext", "tau_motor", "gt"])
        a["free"] = np.all(np.abs(a["tau_ext"]) < 1e-9, 1)
        a["any"] = np.any([a[f"gt/{g}/active"] for g in at["groups"]], 0).astype(bool)
        out.append((a, at))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="vx300s")
    ap.add_argument("--train", type=int, nargs=2, default=[0, 50])
    ap.add_argument("--test", type=int, nargs=2, default=[100, 120])
    ap.add_argument("--H", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    torch.set_num_threads(4)
    spec = load_robot_spec(a.robot)
    kt = np.asarray(spec.current.kt, float)
    cfg = estimator_config(OmegaConf.load(CONFIG_DIR / "estimator" / f"{a.robot}.yaml"), str(DATA_DIR / "calib" / f"{a.robot}.yaml"))
    train, test = load(a.robot, range(*a.train)), load(a.robot, range(*a.test))
    # learned model on contact-free steps (target: the measured motor torque k_t i)
    X = np.concatenate([windows(d["q"], d["qd"], kt * d["current"], a.H)[d["free"]] for d, _ in train])
    Y = np.concatenate([(kt * d["current"])[d["free"]] for d, _ in train])
    model = LearnedTorque(len(kt), a.H)
    for ep, loss in model.fit(X, Y, epochs=a.epochs):
        if ep % 5 == 0 or ep == a.epochs - 1:
            print(f"epoch {ep} loss {loss:.4f}", flush=True)
    # sigma per joint for both methods from the free steps of the training split
    r_obs_train = np.concatenate([residuals_only(spec, d, at, cfg, free=d["free"])[d["free"]] for d, at in train])
    r_lrn_train = np.concatenate([model.residual(d["q"], d["qd"], kt * d["current"])[d["free"]] for d, _ in train])
    s_obs, s_lrn = r_obs_train.std(0) + 1e-6, r_lrn_train.std(0) + 1e-6
    res = dict(robot=a.robot, train=a.train, test=a.test, H=a.H, joints=spec.reduced_joints,
               sigma_observer=s_obs.tolist(), sigma_learned=s_lrn.tolist(), per_episode=[])
    acc = {k: [] for k in ("rmse_all_obs", "rmse_all_lrn", "rmse_contact_obs", "rmse_contact_lrn", "auc_obs", "auc_lrn")}
    for d, at in test:
        r_o = residuals_only(spec, d, at, cfg)                     # the shipped estimator: detector-free gating as in calibration
        r_l = model.residual(d["q"], d["qd"], kt * d["current"])
        c = ~d["free"]
        row = dict(rmse_all_obs=np.sqrt(np.mean((r_o - d["tau_ext"]) ** 2, 0)), rmse_all_lrn=np.sqrt(np.mean((r_l - d["tau_ext"]) ** 2, 0)),
                   rmse_contact_obs=np.sqrt(np.mean((r_o[c] - d["tau_ext"][c]) ** 2, 0)) if c.any() else np.full(len(kt), np.nan),
                   rmse_contact_lrn=np.sqrt(np.mean((r_l[c] - d["tau_ext"][c]) ** 2, 0)) if c.any() else np.full(len(kt), np.nan),
                   auc_obs=auc(np.sum((r_o / s_obs) ** 2, 1), d["any"]), auc_lrn=auc(np.sum((r_l / s_lrn) ** 2, 1), d["any"]))
        for k, v in row.items():
            acc[k].append(v)
        res["per_episode"].append({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in row.items()})
    summ = {k: np.nanmean(np.array(v, float), 0) for k, v in acc.items()}
    res["summary"] = {k: (v.tolist() if np.ndim(v) else float(v)) for k, v in summ.items()}
    print(f"\n{a.robot}: {len(test)} held-out episodes, learned model trained on {len(train)} calibration episodes (H={a.H})")
    print(f"{'joint':>16} {'rmse all obs':>13} {'lrn':>7} {'rmse contact obs':>17} {'lrn':>7}")
    for j, name in enumerate(spec.reduced_joints):
        print(f"{name:>16} {summ['rmse_all_obs'][j]:13.3f} {summ['rmse_all_lrn'][j]:7.3f} {summ['rmse_contact_obs'][j]:17.3f} {summ['rmse_contact_lrn'][j]:7.3f}")
    print(f"contact AUC (any group): observer {summ['auc_obs']:.3f}  learned {summ['auc_lrn']:.3f}")
    out = BTP_ROOT / "report" / "review" / f"learned_torque_{a.robot}.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    print("wrote", out)


if __name__ == "__main__":
    main()
