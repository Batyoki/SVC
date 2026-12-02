"""Noise-matched perfect contact: draw the simulator's true contact through a statistical model of the current-based
estimator's errors, so a policy trained on perfect contact sees what it will see when deployed on motor current.

Why (novelty roadmap D1, report/review/novelty_roadmap_2026-11-14.md §7.1): a LIBERO policy trained on the perfect
overlay drops 0.804 -> 0.721 when run on the current overlay, while one trained on current runs unchanged on perfect
contact. This closes the gap without needing current during training (e.g. a simulator or a tactile robot's data).

The error model (per contact group: left finger, right finger, palm), fitted on a calibration split of real
estimator output vs ground truth at the camera frame rate:
  confidence  p_contact | contact and p_contact | no contact, as empirical quantile functions, driven by an AR(1)
              Gaussian latent (misses, false alarms and their persistence)
  location    drawn point - true point while in contact (mean, covariance, AR(1)); false alarms are placed at the
              group's link point + a fitted offset distribution
  force       log magnitude ratio and direction noise while in contact (AR(1)); false-alarm forces from a fitted
              Gaussian
The synthetic estimate is drawn with the *same* renderer as the live current overlay (`svc_point`), so style,
graded intensity and arrow scaling match.

    python -m svc.data.noise_matched fit                                   # -> data/calib/noise_matched_libero_object.json
    python -m svc.data.noise_matched render --tasks 0 1 2 --out data/xeval_stage/policy_datasets_v2
    python -m svc.data.noise_matched check                                 # synthetic vs real statistics
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import norm

from svc.utils.paths import BTP_ROOT, git_hash

GROUPS = ("left_finger", "right_finger", "hand")
LOGS = BTP_ROOT / "data" / "libero_logs" / "libero_object"
EST = BTP_ROOT / "data" / "libero_estimates" / "libero_object"
MODEL = BTP_ROOT / "data" / "calib" / "noise_matched_libero_object.json"
P_DRAW = 1e-3          # svc_point draws a group when p_contact > 1e-3
NQ = 201


def _episode(log: Path):
    """Per camera frame: gt active/pos/force, link point, and the real estimator's p, map_point, force."""
    with h5py.File(log) as h, h5py.File(EST / log.name) as he:
        st = h["cameras/agentview_rgb/step"][()]
        out = {}
        for g in GROUPS:
            out[g] = dict(active=h[f"gt/{g}/active"][()][st].astype(bool), pos=h[f"gt/{g}/pos"][()][st],
                          force=h[f"gt/{g}/force"][()][st], ee=h[f"ee/{g}/xpos"][()][st],
                          p=he[f"{g}/p_contact"][()][st], mp=he[f"{g}/map_point"][()][st],
                          f=he[f"{g}/force"][()][st])
    return out


def _demo_index(p: Path) -> int:
    return int(p.stem.split("_")[-1])


def _lag1(seqs) -> float:
    a = np.concatenate([s[:-1] for s in seqs if len(s) > 1])
    b = np.concatenate([s[1:] for s in seqs if len(s) > 1])
    return float(np.clip(np.corrcoef(a, b)[0, 1], 0.0, 0.995)) if len(a) > 10 else 0.0


def _runs(mask):
    """Consecutive index runs where mask is True."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    cut = np.flatnonzero(np.diff(idx) > 1) + 1
    return np.split(idx, cut)


def _dir_sigma(angle_deg_median: float) -> float:
    """Isotropic noise sigma on a unit vector whose median angular error equals the target."""
    rng = np.random.default_rng(0)
    d = np.array([0.0, 0.0, 1.0])
    best = (1e9, 0.0)
    for s in np.linspace(0.0, 2.0, 201):
        v = d + s * rng.normal(size=(4000, 3))
        ang = np.degrees(np.arccos(np.clip((v / np.linalg.norm(v, axis=1, keepdims=True)) @ d, -1, 1)))
        best = min(best, (abs(np.median(ang) - angle_deg_median), s))
    return float(best[1])


def fit(demo_range=(30, 50)) -> dict:
    logs = [p for p in sorted(LOGS.glob("task*_demo_*.h5")) if demo_range[0] <= _demo_index(p) < demo_range[1]
            and (EST / p.name).exists()]
    eps = [_episode(p) for p in logs]
    model = dict(fit_demos=list(demo_range), n_episodes=len(eps), git=git_hash(), groups={})
    for g in GROUPS:
        E = [e[g] for e in eps]
        act = np.concatenate([e["active"] for e in E])
        p = np.concatenate([e["p"] for e in E])
        qs = np.linspace(0, 1, NQ)
        fmag = np.concatenate([np.linalg.norm(e["force"], axis=1) for e in E])
        # current only sees contacts that load the motors: confidence while in contact depends on contact force,
        # so its quantile function is fitted per force tercile
        edges = np.quantile(fmag[act], [1 / 3, 2 / 3]) if act.sum() > 30 else np.array([np.inf, np.inf])
        qa = [np.quantile(p[act & (np.digitize(fmag, edges) == b)], qs) if (act & (np.digitize(fmag, edges) == b)).sum() > 10
              else np.quantile(p[act], qs) if act.any() else np.zeros(NQ) for b in range(3)]
        qi = np.quantile(p[~act], qs)
        # latent normal scores of p within its condition, for the AR(1) persistence
        za = []
        for e in E:
            b = np.digitize(np.linalg.norm(e["force"], axis=1), edges)
            ua = np.array([np.searchsorted(qa[bb], pp) for bb, pp in zip(b, e["p"])]) / NQ
            u = np.where(e["active"], ua, np.searchsorted(qi, e["p"]) / NQ)
            za.append(norm.ppf(np.clip(u, 0.005, 0.995)))
        m = dict(qa=[q.tolist() for q in qa], qa_force_edges=edges.tolist(), qi=qi.tolist(), rho_p=_lag1(za),
                 contact_rate=float(act.mean()))
        # location while in contact and drawn
        sel = [(e["active"] & (e["p"] > 0.05)) for e in E]
        off = np.concatenate([e["mp"][s] - e["pos"][s] for e, s in zip(E, sel)]) if any(s.any() for s in sel) else np.zeros((0, 3))
        if len(off) > 20:
            # robust: a few far-off particle-filter jumps would otherwise inflate a Gaussian fit (palm: 46 vs 18 mm)
            med = np.median(off, 0)
            m["off_mu"], m["off_cov"] = med.tolist(), np.diag((1.4826 * np.median(np.abs(off - med), 0)) ** 2).tolist()
            m["rho_off"] = float(np.mean([_lag1([(e["mp"] - e["pos"])[r, k] for e, s in zip(E, sel) for r in _runs(s)])
                                          for k in range(3)]))
        else:
            m["off_mu"], m["off_cov"], m["rho_off"] = [0, 0, 0], (np.eye(3) * 1e-4).tolist(), 0.9
        # false alarms: drawn while not in contact, relative to the link point
        fsel = [(~e["active"] & (e["p"] > 0.05)) for e in E]
        fa = np.concatenate([e["mp"][s] - e["ee"][s] for e, s in zip(E, fsel)])
        ffa = np.concatenate([e["f"][s] for e, s in zip(E, fsel)])
        if len(fa) > 20:
            m["fa_mu"], m["fa_cov"] = fa.mean(0).tolist(), np.cov(fa.T).tolist()
            m["ffa_mu"], m["ffa_cov"] = ffa.mean(0).tolist(), np.cov(ffa.T).tolist()
        else:
            ref = np.concatenate([e["mp"][s] - e["ee"][s] for e, s in zip(E, sel)]) if len(off) else np.zeros((1, 3))
            m["fa_mu"], m["fa_cov"] = ref.mean(0).tolist(), (np.eye(3) * 1e-4).tolist()
            m["ffa_mu"], m["ffa_cov"] = [0, 0, 0], (np.eye(3) * 0.25).tolist()
        # force while in contact
        fs = [s & (np.linalg.norm(e["force"], axis=1) > 0.5) & (np.linalg.norm(e["f"], axis=1) > 1e-3)
              for e, s in zip(E, sel)]
        ft = np.concatenate([e["force"][s] for e, s in zip(E, fs)])
        fe = np.concatenate([e["f"][s] for e, s in zip(E, fs)])
        if len(ft) > 20:
            lr = np.log(np.linalg.norm(fe, axis=1) / np.linalg.norm(ft, axis=1))
            cos = np.sum(fe * ft, 1) / np.linalg.norm(fe, axis=1) / np.linalg.norm(ft, axis=1)
            ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
            m["lr_mu"], m["lr_sd"] = float(lr.mean()), float(lr.std())
            m["ang_median"], m["dir_sigma"] = float(np.median(ang)), _dir_sigma(float(np.median(ang)))
            m["rho_f"] = _lag1([np.log(np.linalg.norm(e["f"][r], axis=1) / np.linalg.norm(e["force"][r], axis=1))
                                for e, s in zip(E, fs) for r in _runs(s)])
        else:
            m.update(lr_mu=0.0, lr_sd=0.3, ang_median=30.0, dir_sigma=0.5, rho_f=0.9)
        model["groups"][g] = m
    return model


class Synth:
    """Synthetic estimator output for one episode, driven by the fitted error model."""

    def __init__(self, model: dict, rng: np.random.Generator):
        self.m, self.rng = model["groups"], rng

    def episode(self, gt: dict, ee: dict) -> dict:
        """gt[g]: active (T,), pos (T,3), force (T,3); ee[g]: (T,3) -> est[g]: p_contact, map_point, force (T,...)."""
        out = {}
        for g in GROUPS:
            m, T = self.m[g], len(gt[g]["active"])
            ar = lambda rho, shape: self._ar1(rho, T, shape)
            u = norm.cdf(ar(m["rho_p"], ()))
            qs = np.linspace(0, 1, NQ)
            b = np.digitize(np.linalg.norm(gt[g]["force"], axis=1), m["qa_force_edges"])
            pa = np.choose(b, [np.interp(u, qs, q) for q in m["qa"]])
            p = np.where(gt[g]["active"], pa, np.interp(u, qs, m["qi"]))
            Lo = np.linalg.cholesky(np.asarray(m["off_cov"]) + 1e-9 * np.eye(3))
            e_loc = np.asarray(m["off_mu"]) + ar(m["rho_off"], (3,)) @ Lo.T
            Lf = np.linalg.cholesky(np.asarray(m["fa_cov"]) + 1e-9 * np.eye(3))
            fa_loc = ee[g] + np.asarray(m["fa_mu"]) + ar(m["rho_off"], (3,)) @ Lf.T
            mp = np.where(gt[g]["active"][:, None], gt[g]["pos"] + e_loc, fa_loc)
            # force: magnitude ratio and direction noise on the true force; Gaussian false-alarm force otherwise
            ft = gt[g]["force"]
            mag = np.linalg.norm(ft, axis=1, keepdims=True)
            d = ft / np.maximum(mag, 1e-9) + m["dir_sigma"] * ar(m["rho_f"], (3,))
            d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
            f_act = d * mag * np.exp(m["lr_mu"] + m["lr_sd"] * ar(m["rho_f"], ()))[:, None]
            Lff = np.linalg.cholesky(np.asarray(m["ffa_cov"]) + 1e-9 * np.eye(3))
            f_fa = np.asarray(m["ffa_mu"]) + ar(m["rho_f"], (3,)) @ Lff.T
            f = np.where(gt[g]["active"][:, None], f_act, f_fa)
            out[g] = dict(p_contact=p, map_point=mp, force=f)
        return out

    def _ar1(self, rho, T, shape):
        x = np.empty((T, *shape))
        x[0] = self.rng.normal(size=shape)
        s = np.sqrt(1 - rho ** 2)
        for t in range(1, T):
            x[t] = rho * x[t - 1] + s * self.rng.normal(size=shape)
        return x


def render(tasks, out: Path, condition: str = "oracle_nm", max_state_err: float = 0.25) -> None:
    """Copy each task's demo HDF5 and redraw both cameras with the synthetic estimate (svc_point renderer)."""
    from libero.libero import benchmark, get_libero_path

    from svc.data.episode_store import read_episode
    from svc.data.libero_replay import CAMERAS
    from svc.render.camera import PinholeCamera
    from svc.render.conditions import render_condition
    from svc.render.overlay import OverlayStyle

    model = json.loads(MODEL.read_text())
    style = OverlayStyle(arrow_max_frac=0.15)          # the v2 datasets' style (configs/sweep/libero_svc.yaml)
    bench = benchmark.get_benchmark_dict()["libero_object"]()
    for t in tasks:
        src = os.path.join(get_libero_path("datasets"), bench.get_task_demonstration(t))
        dst = out / "libero_object" / condition / bench.get_task_demonstration(t)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(src, "r") as fi, h5py.File(dst, "w") as fo:
            for k, v in fi.attrs.items():
                fo.attrs[k] = v
            fi.copy("data", fo)
            for d in list(fo["data"].keys()):
                log_path = LOGS / f"task{t:02d}_{d}.h5"
                arrays, attrs = read_episode(log_path)
                if not attrs["replay_success"] or attrs["max_state_err"] > max_state_err:
                    del fo[f"data/{d}"]          # same exclusion as every other condition
                    continue
                steps = arrays["cameras/agentview_rgb/step"].astype(int)
                gt = {g: dict(active=arrays[f"gt/{g}/active"][steps].astype(bool), pos=arrays[f"gt/{g}/pos"][steps],
                              force=arrays[f"gt/{g}/force"][steps]) for g in GROUPS}
                ee = {g: arrays[f"ee/{g}/xpos"][steps] for g in GROUPS}
                rng = np.random.default_rng(1000 * t + int(d.split("_")[1]))
                est = Synth(model, rng).episode(gt, ee)
                for key in CAMERAS:
                    imgs = fo[f"data/{d}/obs/{key}"][()]
                    K, Ts = arrays[f"cameras/{key}/K"], arrays[f"cameras/{key}/T_cam_world"]
                    new = np.empty_like(imgs)
                    for i, (im, T) in enumerate(zip(imgs, Ts)):
                        cam = PinholeCamera(K, T, im.shape[1], im.shape[0])
                        frame = dict(est={g: {k2: est[g][k2][i] for k2 in ("p_contact", "map_point", "force")}
                                          for g in GROUPS},
                                     ee={g: ee[g][i] for g in GROUPS})
                        drawn, _ = render_condition("svc_point", im[::-1].copy(), cam, frame, style)
                        new[i] = drawn[::-1]
                    fo[f"data/{d}/obs/{key}"][...] = new
            fo.attrs["svc_noise_matched"] = json.dumps(dict(model=str(MODEL), git=git_hash()))
        print(dst, flush=True)


def check(demo_range=(0, 30), n=80) -> dict:
    """Synthetic vs real estimator statistics on demos outside the fit split (both against ground truth)."""
    model = json.loads(MODEL.read_text())
    logs = [p for p in sorted(LOGS.glob("task*_demo_*.h5")) if demo_range[0] <= _demo_index(p) < demo_range[1]
            and (EST / p.name).exists()][::max(1, 300 // n)][:n]
    res = {}
    acc = {g: dict(real=[], synth=[]) for g in GROUPS}
    for k, p in enumerate(logs):
        e = _episode(p)
        s = Synth(model, np.random.default_rng(k)).episode({g: e[g] for g in GROUPS}, {g: e[g]["ee"] for g in GROUPS})
        for g in GROUPS:
            for name, pp, mp in (("real", e[g]["p"], e[g]["mp"]), ("synth", s[g]["p_contact"], s[g]["map_point"])):
                acc[g][name].append((e[g]["active"], pp, np.linalg.norm(mp - e[g]["pos"], axis=1)))
    for g in GROUPS:
        res[g] = {}
        for name in ("real", "synth"):
            a = np.concatenate([x[0] for x in acc[g][name]])
            pp = np.concatenate([x[1] for x in acc[g][name]])
            err = np.concatenate([x[2] for x in acc[g][name]])
            det = pp > 0.5
            tp = (det & a).sum()
            res[g][name] = dict(f1=float(2 * tp / max(1, det.sum() + a.sum())), recall=float(tp / max(1, a.sum())),
                                false_alarm=float((det & ~a).sum() / max(1, (~a).sum())),
                                mean_p_contact=float(pp[a].mean()), mean_p_free=float(pp[~a].mean()),
                                loc_err_mm_median=float(np.median(err[a & (pp > 0.05)]) * 1000) if (a & (pp > 0.05)).any() else None)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fit", "render", "check"])
    ap.add_argument("--tasks", type=int, nargs="*", default=list(range(10)))
    ap.add_argument("--out", default=str(BTP_ROOT / "data" / "xeval_stage" / "policy_datasets_v2"))
    a = ap.parse_args()
    if a.mode == "fit":
        m = fit()
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        MODEL.write_text(json.dumps(m, indent=1))
        print(json.dumps({g: {k: (round(v, 3) if isinstance(v, float) else None) for k, v in d.items()
                              if not isinstance(v, list)} for g, d in m["groups"].items()}, indent=1))
    elif a.mode == "render":
        render(a.tasks, Path(a.out))
    else:
        print(json.dumps(check(), indent=1))


if __name__ == "__main__":
    main()
