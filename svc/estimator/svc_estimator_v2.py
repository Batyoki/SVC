"""Estimator v2 (audit of 2026-11-16): two guards the audit found missing in svc/estimator/svc_estimator.py.

v1 is untouched; this file subclasses it. With the new fields at their defaults the class reproduces v1 step for
step, so any difference in a comparison comes from the guard that was switched on.

1. Friction-identification gate (`friction_gate`).
   v1 updates the friction RLS on every step where no group's smoothed P(contact) is >= 0.2. That flag lags the
   residual (the EMA on P(contact), and in LIBERO one localisation per 25 physics steps), and a contact too weak
   for the detector never raises it. On such steps the contact torque is fitted as friction and then subtracted
   from every later residual, which hides the contact. v2 gates each joint's update on the RLS innovation:
       skip joint j when  (r_j - phi_j^T theta_j)^2  >  gate^2 (sigma_j^2 + phi_j^T P_j phi_j).
   The bracket is the innovation variance the RLS itself predicts: large while theta is still uncertain (so the
   initial friction error is learnt as before), close to sigma_j^2 once it has converged (so a residual several
   sigma above what friction can explain is left alone). Friction drifts slowly; a contact does not.

2. Particle hold (`pf_hold_steps`).
   v1 resets a group's particles on the first localisation step with P_inst < 0.5. One step of weak evidence
   (an unloading, a slide, a quantisation dip) therefore throws the converged location away, and the next step
   starts from 300 uniformly random surface samples. v2 keeps the particles (weights frozen, random walk still
   on) for up to `pf_hold_steps` consecutive misses and resets only after that.

    from svc.estimator.svc_estimator_v2 import EstimatorConfigV2, SVCEstimatorV2
    cfg = EstimatorConfigV2(**vars(v1_cfg), friction_gate=4.0, pf_hold_steps=5)

The CPU comparison on the held-out probe episodes is analysis/audit_estimator_v2.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from svc.estimator.svc_estimator import EstimatorConfig, SVCEstimator


@dataclass
class EstimatorConfigV2(EstimatorConfig):
    friction_gate: float | None = None   # innovation gate in standard deviations; None = v1 (P(contact) gate only)
    pf_hold_steps: int = 0               # localisation steps a group's particles survive without evidence; 0 = v1


class SVCEstimatorV2(SVCEstimator):
    def reset(self, q: np.ndarray, qd: np.ndarray) -> None:
        super().reset(q, qd)
        self._miss = {g: 0 for g in self.surfaces}
        self.n_gated = 0                 # friction updates the gate refused (diagnostic)

    # ------------------------------------------------------------------ 1. gated friction identification
    def residual(self, q, qd, current, free: bool | None = None) -> np.ndarray:
        gate = getattr(self.cfg, "friction_gate", None)
        if not self.cfg.friction_id or gate is None:
            return super().residual(q, qd, current, free)
        d = self.dyn
        d.update(q, qd)
        tau_known = self.kt * current + d.passive - d.friction
        if free is None:
            free = all(e.p_contact < 0.2 for e in self.est.values()) if hasattr(self, "est") else True
        r_raw = self.raw_observer.step(d.M, qd, tau_known, d.bias)
        # the stiction-band / moving sigma blend, as in v1 (needed here before the gate)
        w = np.tanh(np.abs(qd) / (2 * d.vel_eps))
        self.sigma = w * self.sigma_move + (1 - w) * self.sigma_still
        fid = self.friction
        if free:
            # innovation test per joint against the RLS's own predicted innovation variance; the regressor is the
            # same low-passed one the update will use (FrictionID.update filters phi before the fit)
            phi_f = fid.phi_f + fid.K * fid.dt * (fid.regressor(qd) - fid.phi_f)
            innov = r_raw - np.einsum("jk,jk->j", phi_f, fid.theta)
            var = self.sigma ** 2 + np.einsum("jk,jkl,jl->j", phi_f, fid.P, phi_f)
            ok = innov ** 2 <= gate ** 2 * var
            self.n_gated += int((~ok).sum())
            mask_keep = fid.mask.copy()
            fid.mask = fid.mask & ok
            fid.update(qd, r_raw, True, q)
            fid.mask = mask_keep
        else:
            fid.update(qd, r_raw, False, q)
        tau_known = tau_known + fid.correction(qd)
        return self.observer.step(d.M, qd, tau_known, d.bias)

    # ------------------------------------------------------------------ 2. particle hold through brief misses
    def _update_group(self, g, cand, fit, gap, p_inst, learned_logp) -> None:
        hold = getattr(self.cfg, "pf_hold_steps", 0)
        if hold <= 0:
            return super()._update_group(g, cand, fit, gap, p_inst, learned_logp)
        cfg, est = self.cfg, self.est[g]
        if p_inst < 0.5:
            est.p_contact = cfg.p_smoothing * est.p_contact + (1 - cfg.p_smoothing) * p_inst
            est.gap = gap
            self._miss[g] += 1
            if self._miss[g] > hold:
                self.pf[g].reset()
            return
        self._miss[g] = 0
        super()._update_group(g, cand, fit, gap, p_inst, learned_logp)
