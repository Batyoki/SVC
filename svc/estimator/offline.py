"""Run the estimator over a logged episode, and score it against simulator ground truth."""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2

from svc.estimator.svc_estimator import EstimatorConfig, SVCEstimator
from svc.robots.spec import RobotSpec

EST_KEYS = ["p_contact", "mean", "cov", "cov_crlb", "map_point", "map_index", "force", "gap"]


def residuals_only(spec: RobotSpec, arrays: dict, attrs: dict, cfg: EstimatorConfig, dynamics=None,
                   free: np.ndarray | None = None) -> np.ndarray:
    """Momentum residual over an episode (no localisation): for σ_r calibration and diagnostics.
    `free` (T,) bool gates friction identification (calibration passes the ground-truth contact-free mask,
    since there is no detector running here); default: every step counts as contact-free."""
    est = SVCEstimator(spec, cfg, attrs["dt"], dynamics=dynamics)
    est.reset(arrays["q"][0], arrays["qd"][0])
    free = np.ones(len(arrays["q"]), bool) if free is None else free
    return np.array([est.residual(q, qd, i, bool(f))
                     for q, qd, i, f in zip(arrays["q"], arrays["qd"], arrays["current"], free)])


def run_estimator(spec: RobotSpec, arrays: dict, attrs: dict, cfg: EstimatorConfig,
                  estimator: SVCEstimator | None = None, vision=None) -> dict:
    """`vision`: a svc.vision.free_space.FreeSpacePrior for this episode's scene (needs arrays["qpos"], the true
    configuration the camera sees). Every vision.cfg.every steps it takes a new frame and updates the estimator's
    prior; out[g]["vis_gt"] records the camera's label of the true contact point (-1: no contact)."""
    est = estimator or SVCEstimator(spec, cfg, attrs["dt"])
    est.reset(arrays["q"][0], arrays["qd"][0])
    groups = list(est.surfaces)
    out = {g: {k: [] for k in EST_KEYS + ["gt_index"] + (["vis_gt"] if vision else [])} for g in groups}
    res, labels = [], None
    for t, (q, qd, i) in enumerate(zip(arrays["q"], arrays["qd"], arrays["current"])):
        if vision is not None and t % vision.cfg.every == 0:
            from svc.vision.free_space import surface_labels
            vision.update(arrays["qpos"][t])
            est.dyn.update(q, qd)
            labels = surface_labels(vision, est.surfaces, est.dyn.data, est.idx)
            est.set_vision_prior({g: vision.logp(l) for g, l in labels.items()}, vision.cfg.support_in_detection,
                                 getattr(vision.cfg, "tip_margin", None))
        e = est.step(q, qd, i)
        res.append(est.observer.out.copy())
        for g in groups:
            for k in EST_KEYS:
                out[g][k].append(np.copy(getattr(e[g], k)))
            gt = arrays.get(f"gt/{g}/active")
            if gt is not None and gt[t]:
                pw, _ = est.surfaces[g].to_world(est.dyn.data, est.idx)
                out[g]["gt_index"].append(int(np.argmin(np.linalg.norm(pw - arrays[f"gt/{g}/pos"][t], axis=1))))
            else:
                out[g]["gt_index"].append(-1)
            if vision is not None:
                k = out[g]["gt_index"][-1]
                out[g]["vis_gt"].append(int(labels[g][k]) if k >= 0 else -1)
    result = {g: {k: np.array(v) for k, v in d.items()} for g, d in out.items()}
    result["residual"] = np.array(res)
    return result


def detection_latency(gt_on: np.ndarray, pred: np.ndarray, dt: float, quiet_s: float = 0.3,
                      window_s: float = 1.0) -> list[float | None]:
    """Time from each contact onset to the first detection, in ms (None: not detected within window_s).
    An onset is a rising edge of the true contact after at least quiet_s without contact, so chatter
    within one press is not counted again."""
    q, w = max(1, int(quiet_s / dt)), int(window_s / dt)
    out = []
    for k in np.flatnonzero(gt_on[1:] & ~gt_on[:-1]) + 1:
        if gt_on[max(0, k - q):k].any():
            continue
        hit = np.flatnonzero(pred[k:k + w])
        out.append(float(hit[0] * dt * 1e3) if len(hit) else None)
    return out


def score(est_out: dict, arrays: dict, surfaces: dict, coverage: float = 0.9, eps_pos: float = 2e-3,
          threshold: float = 0.5, dt: float | None = None) -> dict:
    """Detection F1, localisation error (Euclidean and geodesic on the mesh), force angle, calibration;
    with dt also detection latency per contact onset."""
    m = {"residual_rmse": np.sqrt(np.mean((est_out["residual"] - arrays["tau_ext"]) ** 2, axis=0)).tolist()}
    q90 = chi2.ppf(coverage, 3)
    for g, s in surfaces.items():
        e = est_out[g]
        gt_on = arrays[f"gt/{g}/active"].astype(bool)
        pred = e["p_contact"] > threshold
        tp, fp, fn = np.sum(pred & gt_on), np.sum(pred & ~gt_on), np.sum(~pred & gt_on)
        # untouched and never predicted: nothing to score (None, not 0)
        r = dict(f1=float(2 * tp / (2 * tp + fp + fn)) if tp + fp + fn else None,
                 precision=float(tp / (tp + fp)) if tp + fp else None,
                 recall=float(tp / (tp + fn)) if tp + fn else None,
                 false_alarm_rate=float(fp / max((~gt_on).sum(), 1)), n_contact_steps=int(gt_on.sum()))
        if dt is not None:
            lat = detection_latency(gt_on, pred, dt)
            hit = [x for x in lat if x is not None]
            r.update(latency_ms=lat, n_onsets=len(lat), onset_detect_rate=len(hit) / len(lat) if lat else None,
                     ttd_ms=float(np.median(hit)) if hit else None)
        both = np.flatnonzero(pred & gt_on & (e["map_index"] >= 0))
        if len(both):
            gt_pos = arrays[f"gt/{g}/pos"][both]
            r["err_map_mm"] = float(np.median(np.linalg.norm(e["map_point"][both] - gt_pos, axis=1)) * 1e3)
            r["err_mean_mm"] = float(np.median(np.linalg.norm(e["mean"][both] - gt_pos, axis=1)) * 1e3)
            geo = [s.geodesic(np.array([gi]))[0, mi] for gi, mi in zip(e["gt_index"][both], e["map_index"][both])]
            geo = np.array(geo)
            r["geodesic_map_mm"] = float(np.median(geo[np.isfinite(geo)]) * 1e3) if np.isfinite(geo).any() else None
            f_gt, f_est = arrays[f"gt/{g}/force"][both], e["force"][both]
            cos = np.sum(f_gt * f_est, 1) / (np.linalg.norm(f_gt, axis=1) * np.linalg.norm(f_est, axis=1) + 1e-12)
            r["force_angle_deg"] = float(np.median(np.degrees(np.arccos(np.clip(cos, -1, 1)))))
            r["force_mag_ratio"] = float(np.median(np.linalg.norm(f_est, axis=1) / (np.linalg.norm(f_gt, axis=1) + 1e-9)))
            cov = e["cov"][both] + e["cov_crlb"][both] + eps_pos ** 2 * np.eye(3)
            d = gt_pos - e["mean"][both]
            m2 = np.einsum("ni,nij,nj->n", d, np.linalg.inv(cov), d)
            r[f"coverage_{int(coverage * 100)}"] = float(np.mean(m2 <= q90))
            r["nll"] = float(np.mean(0.5 * (m2 + np.linalg.slogdet(2 * np.pi * cov)[1])))
        m[g] = r
    return m
