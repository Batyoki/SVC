"""Full sensorless pipeline: current -> momentum residual -> per-group contact posterior on the EE mesh.

Pure function of (q, q̇, i) streams and the nominal robot model, so it runs online or offline on logs.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from svc.estimator.dynamics import NominalDynamics
from svc.estimator.friction import FrictionID
from svc.estimator.likelihood import fit_cone_forces, tangent_basis
from svc.estimator.observer import MomentumObserver
from svc.estimator.particle_filter import SurfaceParticleFilter
from svc.observability.fisher import crlb, sensitivity
from svc.robots.spec import RobotSpec
from svc.robots.surface import SurfaceSet, build_surfaces


@dataclass
class EstimatorConfig:
    observer_gain: float = 40.0          # [1/s]
    n_particles: int = 300
    mu: float = 0.6                      # friction coefficient assumed by the cone
    cone_edges: int = 6
    qp_iters: int = 80
    sigma_r: list[float] | float = 0.05  # residual std per reduced joint [N m] while it moves; calibrate_sigma()
    sigma_r_still: list[float] | float | None = None  # same, inside the stiction band (None = sigma_r)
    filter_tau: float = 0.025            # output low-pass of the observer [s] (0 = first-order observer)
    friction_id: bool = True             # identify Δ(Coulomb, viscous) friction online from contact-free motion
    friction_forget: float = 0.9995
    friction_id_exclude: list[str] = field(default_factory=list)  # joints without enough free motion to identify
    lik_temperature: float = 1.0         # >1 flattens the per-step likelihood (model error)
    detect_threshold: float = 16.0       # chi²-style gap e_null - e_min needed to call a contact
    detect_scale: float = 4.0
    p_smoothing: float = 0.5             # EMA on P(contact)
    gibbs_sweeps: int = 2
    anchor_reseed: bool = True           # re-seed particles at an anchor that beats them all
    pf_every: int = 1                    # run the filter every k observer steps
    crlb_prior_u: float = 0.03
    crlb_prior_f: float = 20.0
    learned_weight: float = 0.0          # β in L_phys · L_θ^β (0 = physics only)
    history: int = 32                    # steps fed to the learned term
    seed: int = 0


@dataclass
class GroupEstimate:
    p_contact: float = 0.0
    mean: np.ndarray = field(default_factory=lambda: np.zeros(3))         # world
    cov: np.ndarray = field(default_factory=lambda: np.eye(3) * 1e-4)    # particle covariance, world
    cov_crlb: np.ndarray = field(default_factory=lambda: np.eye(3) * 1e-4)
    map_point: np.ndarray = field(default_factory=lambda: np.zeros(3))
    map_normal: np.ndarray = field(default_factory=lambda: np.zeros(3))
    map_index: int = -1                  # index into the group's SurfaceSet
    force: np.ndarray = field(default_factory=lambda: np.zeros(3))       # world, on the robot
    gap: float = 0.0                     # e_null - e_min


class SVCEstimator:
    def __init__(self, spec: RobotSpec, cfg: EstimatorConfig, dt: float,
                 surfaces: dict[str, SurfaceSet] | None = None, learned=None,
                 dynamics: NominalDynamics | None = None):
        self.spec, self.cfg, self.dt = spec, cfg, dt
        self.dyn = dynamics or NominalDynamics(spec)
        self.idx = self.dyn.idx
        self.kt = np.asarray(spec.current.kt, float)
        self.sigma_move = np.broadcast_to(np.asarray(cfg.sigma_r, float), (self.dyn.n,)).copy()
        still = cfg.sigma_r if cfg.sigma_r_still is None else cfg.sigma_r_still
        self.sigma_still = np.broadcast_to(np.asarray(still, float), (self.dyn.n,)).copy()
        self.sigma = self.sigma_move.copy()
        self.surfaces = surfaces or build_surfaces(self.dyn.model, self.dyn.data, self.idx, seed=cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        self.pf = {g: SurfaceParticleFilter(s, cfg.n_particles, self.rng) for g, s in self.surfaces.items()}
        self._bodies = {g: s.body_ids(self.idx) for g, s in self.surfaces.items()}
        self.learned = learned
        self.observer = MomentumObserver(self.dyn.n, cfg.observer_gain, dt, cfg.filter_tau)
        self.raw_observer = MomentumObserver(self.dyn.n, cfg.observer_gain, dt)   # uncorrected, for friction ID
        self.friction = FrictionID(self.dyn.n, self.dyn.vel_eps, cfg.observer_gain, dt, cfg.friction_forget,
                                   ranges=self.idx.joint_ranges(),
                                   mask=np.array([j not in cfg.friction_id_exclude for j in spec.reduced_joints]))

    def reset(self, q: np.ndarray, qd: np.ndarray) -> None:
        self.dyn.update(q, qd)
        self.observer.reset(self.dyn.M, qd)
        self.raw_observer.reset(self.dyn.M, qd)
        self.friction.reset()
        for pf in self.pf.values():
            pf.reset()
        self.est = {g: GroupEstimate() for g in self.surfaces}
        self.vision_logp = None
        self.vision_tip = None
        self.hist = deque(maxlen=self.cfg.history)
        self.k = 0

    def residual(self, q, qd, current, free: bool | None = None) -> np.ndarray:
        """Filtered external-torque estimate. `free` says whether this step is contact-free for friction ID
        (default: no group currently detects a contact)."""
        d = self.dyn
        d.update(q, qd)
        tau_known = self.kt * current + d.passive - d.friction
        if self.cfg.friction_id:
            if free is None:
                free = all(e.p_contact < 0.2 for e in self.est.values()) if hasattr(self, "est") else True
            r_raw = self.raw_observer.step(d.M, qd, tau_known, d.bias)
            self.friction.update(qd, r_raw, free, q)
            tau_known = tau_known + self.friction.correction(qd)
        # stationary joints get the stiction-band σ, sliding ones the calibrated moving σ
        w = np.tanh(np.abs(qd) / (2 * d.vel_eps))
        self.sigma = w * self.sigma_move + (1 - w) * self.sigma_still
        return self.observer.step(d.M, qd, tau_known, d.bias)

    def step(self, q: np.ndarray, qd: np.ndarray, current: np.ndarray) -> dict[str, GroupEstimate]:
        r = self.residual(q, qd, current)
        self.hist.append(np.concatenate([r, q, qd]))
        self.k += 1
        if self.k % self.cfg.pf_every == 0:
            self._localize(r)
        return self.est

    def set_vision_prior(self, logp: dict[str, np.ndarray] | None, bonus_in_detection: bool = True,
                         tip_margin: float | None = None) -> None:
        """Log prior over each group's surface samples from a camera (svc/vision/free_space.py), used from the
        next localisation on: a sample the camera sees as surrounded by free space gets log ε. It enters as a
        penalty on the cone-fit error, e'(x) = e(x) - 2T log p(x), so it shapes detection (the evidence gap),
        the competition between groups and the particle weights alike. None switches vision off.
        bonus_in_detection=False keeps the positive part of the prior (log p > 0, points next to an object the camera
        sees) out of detection: it then only moves particles and the MAP point.
        tip_margin ("tip, not create"): the camera may raise a group's evidence gap only when motor current alone
        already reaches tip_margin x detect_threshold; below that the current-only gap is kept, so the camera can
        push a borderline contact over the threshold but cannot create one on a surface no joint feels."""
        self.vision_logp = logp
        self.vision_bonus_detect = bonus_in_detection
        self.vision_tip = tip_margin

    def _err(self, g: str, fit, detection: bool = False) -> np.ndarray:
        """Cone-fit error of the current candidates of group g, with the vision prior (if any) applied.
        `detection`: the error used for the evidence gap and the group ordering."""
        if self.vision_logp is None or g not in self.vision_logp:
            return fit.err
        lp = self.vision_logp[g][self._sel[g]]
        if detection and not self.vision_bonus_detect:
            lp = np.minimum(lp, 0.0)
        return fit.err - 2 * self.cfg.lik_temperature * lp

    # ------------------------------------------------------------------ localization
    def _candidates(self, g: str):
        """Particles first, then the group's fixed anchor set. Anchors make detection and the competition
        between groups independent of where each filter currently has its particles."""
        s, pf = self.surfaces[g], self.pf[g]
        sel = np.concatenate([pf.idx, s.anchors])
        self._sel[g] = sel
        p, n = s.to_world(self.dyn.data, self.idx, sel)
        Jp, Jr = self.dyn.point_jacobians(p, self._bodies[g][sel])
        return p, n, Jp, Jr

    def _localize(self, r: np.ndarray) -> None:
        cfg, w = self.cfg, 1.0 / self.sigma
        for pf in self.pf.values():
            pf.predict()
        self._sel = {}
        cand = {g: self._candidates(g) for g in self.pf}
        contrib = {g: np.zeros_like(r) for g in self.pf}
        self._last_rg = {}
        learned_logp = self.learned.log_probs(np.array(self.hist)) if (self.learned and cfg.learned_weight) else None

        # order groups by how much of the full residual each can explain alone
        order = sorted(self.pf, key=lambda g: self._err(g, self._fit(r, cand[g]), detection=True).min())
        for sweep in range(cfg.gibbs_sweeps):
            last = sweep == cfg.gibbs_sweeps - 1
            for g in order:
                r_g = r - sum(c for h, c in contrib.items() if h != g)
                self._last_rg[g] = r_g
                fit = self._fit(r_g, cand[g])
                e_null = float(np.sum((r_g * w) ** 2))
                err = self._err(g, fit, detection=True)
                j = int(err.argmin())
                gap = e_null - float(err[j])
                if self.vision_tip is not None and self.vision_logp is not None and g in self.vision_logp:
                    gap_cur = e_null - float(fit.err.min())          # motor current alone
                    if gap_cur < self.vision_tip * cfg.detect_threshold:
                        gap = min(gap, gap_cur)
                p_inst = contact_probability(gap, cfg.detect_threshold, cfg.detect_scale)
                contrib[g] = fit.tau[j] if p_inst > 0.5 else np.zeros_like(r)
                if last:
                    self._update_group(g, cand[g], fit, gap, p_inst, learned_logp)

    def _fit(self, r, cand):
        p, n, Jp, Jr = cand
        return fit_cone_forces(r, Jp, n, self.sigma, self.cfg.mu, self.cfg.cone_edges, iters=self.cfg.qp_iters)

    def _update_group(self, g, cand, fit, gap, p_inst, learned_logp) -> None:
        cfg, pf, est = self.cfg, self.pf[g], self.est[g]
        P = pf.n
        p, n, Jp, Jr = (a[:P] for a in cand)
        est.p_contact = cfg.p_smoothing * est.p_contact + (1 - cfg.p_smoothing) * p_inst
        est.gap = gap
        if p_inst < 0.5:
            pf.reset()  # no evidence on this surface: forget, so a new contact is found from scratch
            return
        err = self._err(g, fit)
        j_all = int(err.argmin())
        if cfg.anchor_reseed and j_all >= P and err[j_all] < err[:P].min() - 2 * cfg.detect_scale:
            # an anchor beats every particle: re-seed part of the filter around it
            pf.idx[: P // 4] = self.surfaces[g].anchors[j_all - P]
            cand = self._candidates(g)
            fit = self._fit(self._last_rg[g], cand)
            p, n, Jp, Jr = (a[:P] for a in cand)
        err = self._err(g, fit)[:P]
        loglik = -0.5 * err / cfg.lik_temperature
        if learned_logp is not None and g in learned_logp:
            loglik = loglik + cfg.learned_weight * learned_logp[g][self.surfaces[g].anchor_of[pf.idx]]
        pf.update(loglik - loglik.max())
        est.mean, est.cov = pf.moments(p)
        j = int(np.argmax(loglik + pf.logw))
        est.map_point, est.map_normal, est.map_index = p[j], n[j], int(pf.idx[j])
        est.force = fit.force[j]
        t1, t2 = tangent_basis(n[j:j + 1])
        G = sensitivity(Jp[j:j + 1], Jr[j:j + 1], t1, t2, est.force[None])
        est.cov_crlb = crlb([G], n[j:j + 1], self.sigma, cfg.crlb_prior_u, cfg.crlb_prior_f).cov_pos[0]


def contact_probability(gap: float, threshold: float, scale: float) -> float:
    """Evidence gap (e_null - e_min >= 0) -> P(contact). A Hill curve g^k / (g^k + θ^k): 0.5 at the threshold,
    like the logistic 1/(1+exp(-(g-θ)/scale)) it replaces (so detections are unchanged), but 0 for zero
    evidence. The logistic gave sigmoid(-θ/scale) = 0.27 for LEAP's θ = 4 even on a link no joint can sense
    (the palm of a fixed hand), which drew ghost blobs into every overlay. k = θ/scale matches the logistic's
    slope at θ; k >= 4 keeps noise-level gaps faint (P(θ/2) <= 0.06)."""
    g = max(gap, 0.0)
    k = max(threshold / scale, 4.0)
    return float(g ** k / (g ** k + threshold ** k)) if g > 0 else 0.0


def calibrate_sigma_split(residuals: np.ndarray, qd: np.ndarray, vel_eps: float, floor: float = 1e-3):
    """(σ moving, σ still) per joint from contact-free residuals; a joint counts as still for |q̇| < ε."""
    move = np.abs(qd) > 2 * vel_eps
    still = np.abs(qd) < vel_eps
    s_move = np.array([calibrate_sigma(residuals[move[:, j], j:j + 1], floor)[0] if move[:, j].sum() > 50 else np.nan
                       for j in range(residuals.shape[1])])
    s_still = np.array([calibrate_sigma(residuals[still[:, j], j:j + 1], floor)[0] if still[:, j].sum() > 50 else np.nan
                        for j in range(residuals.shape[1])])
    s_all = calibrate_sigma(residuals, floor)
    s_move = np.where(np.isnan(s_move), s_all, s_move)
    return s_move, np.where(np.isnan(s_still), s_all, np.maximum(s_still, s_move))


def calibrate_sigma(residuals_free_motion: np.ndarray, floor: float = 1e-3) -> np.ndarray:
    """Per-joint residual std from contact-free segments (model error + current noise)."""
    return np.maximum(residuals_free_motion.std(axis=0) + np.abs(residuals_free_motion.mean(axis=0)), floor)
