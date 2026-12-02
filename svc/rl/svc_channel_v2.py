"""Guarded pose-dependent bias fit for the RL force channel (audit 2026-11-16; the UR5e failure of the improved
channel: its bias fit occasionally diverges, one scripted replay in 12 exceeds 20 N free-motion error).

SVCPlusV2 adds three guards to SVCPlus (svc/rl/svc_channel.py), each switchable in SVCPlusConfigV2:
  gate      skip an RLS update whose innovation exceeds `gate` standard deviations of the running innovation
            scale (after `gate_warmup` updates), so a contact that slipped past the "free" flag is not learnt as bias;
  cap       the subtracted bias is clipped to a norm of `bias_cap` newtons per joint-space row; a fit that asks for
            more than that is not trusted;
  reset     when the uncapped correction exceeds `reset_above` the fit is reset (theta = 0, P = prior), so a diverged
            fit cannot poison the rest of the episode.
With gate = None, bias_cap = inf, reset_above = inf the class is SVCPlus.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from svc.rl.svc_channel import SVCPlus, SVCPlusConfig, features


@dataclass
class SVCPlusConfigV2(SVCPlusConfig):
    gate: float | None = 4.0
    gate_warmup: int = 200
    bias_cap: float = 8.0          # [N m] per arm joint, roughly the largest free-motion model error seen on the UR5e
    reset_above: float = 20.0


class SVCPlusV2(SVCPlus):
    def reset(self) -> None:
        super().reset()
        self.n_fit, self.n_gated, self.n_reset = 0, 0, 0
        self.innov_var = np.ones(6)

    def fit_bias(self, q: np.ndarray, r_arm: np.ndarray) -> None:
        cfg = self.cfg
        if not cfg.bias_fit:
            return
        phi = features(q)
        e = r_arm - phi @ self.theta
        g = getattr(cfg, "gate", None)
        if g is not None and self.n_fit >= cfg.gate_warmup:
            if np.any(e ** 2 > g * g * self.innov_var):
                self.n_gated += 1
                return
        self.innov_var += 0.01 * (e ** 2 - self.innov_var)
        lam = cfg.rls_forget
        Pphi = self.P @ phi
        k = Pphi / (lam + phi @ Pphi)
        self.theta += np.outer(k, e)
        self.P = (self.P - np.outer(k, Pphi)) / lam
        self.n_fit += 1

    def bias(self, q: np.ndarray) -> np.ndarray:
        if not self.cfg.bias_fit:
            return np.zeros(6)
        b = features(q) @ self.theta
        n = float(np.linalg.norm(b))
        if n > getattr(self.cfg, "reset_above", np.inf):
            self.theta[:] = 0.0
            self.P = np.eye(self.n_feat) / self.cfg.rls_prior
            self.n_fit, self.n_reset = 0, self.n_reset + 1
            return np.zeros(6)
        cap = getattr(self.cfg, "bias_cap", np.inf)
        return b * (cap / n) if n > cap else b
