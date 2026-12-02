"""Improved software force channel for RL ("svc" observation set; the old one is "svc_basic").

Everything here still comes from motor current, encoder q and q̇ only. Five additions on top of the momentum-
observer wrench of svc/rl/grasp_env.py (each motivated by a failure seen in the RL traces, 2026-11-05):

1. Payload compensation. While an object is held and lifted, its weight dominates the wrench (UR5e trace: -3.6 N
   carried, touchdown read as a *drop* of that weight). The channel estimates the payload mass m̂ from the
   vertical force during the lifted carry and reports the contact-only wrench W - m̂ g, plus m̂ itself.
2. Pose-dependent bias correction. The nominal arm model's gravity / friction error depends on the pose, so a tare
   in one pose leaves a bias elsewhere (UR5e carry: 4-6 N lateral bias against a true 0.3 N). A recursive least-
   squares fit on contact-free steps (before the first grasp) learns the residual as a function of the arm pose,
   r_free(q) ≈ Φ(q) θ, with Fourier features of the joint angles, and subtracts it.
3. Fast contact onset. The filtered observer (gain 40/s plus a 25 ms low-pass, ≈ 6 Hz) under-reads and lags
   impacts (touchdown: 33 N read vs 280 N true, 1-2 control steps late). The unfiltered observer state, high-
   passed against a 0.2 s average, gives an onset magnitude; the channel reports its peak over the control period.
4. Per-finger grip calibration. Finger forces through a near-singular finger Jacobian are biased (FINGER_LAM);
   a per-channel gain (svc grip -> true grip, through zero, Huber-robust on steady held steps, fitted on simulated rollouts by
   `python -m svc.rl.svc_channel --calibrate --robot R`, data/rl/grip_calib_<robot>.json). Tested and OFF by default:
   it raised the median grip error on held steps of both hand robots (the error is not a simple gain).
5. Confidence. P(contact) from the residual's chi² against the estimator's calibrated noise σ (same threshold /
   scale as the offline detector), and the wrench's 1-σ force uncertainty (σ propagated through the Jacobian
   pseudo-inverse), so the policy can tell a real contact from noise.

Each piece can be switched off (SVCPlusConfig) for the ablations in analysis/svc_channel_report.py.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

import numpy as np

from svc.utils.paths import BTP_ROOT

G = 9.81


@dataclass
class SVCPlusConfig:
    payload: bool = True
    bias_fit: bool = True
    onset: bool = True
    grip_calib: bool = False      # off: on held steps it raised the median grip error (UR5e 4.4 -> 7.5 N,
                                  # ViperX + LEAP 5.6 -> 6.9 N; analysis/svc_channel_report.py, 2026-11-05)
    confidence: bool = True
    grip_hold: float = 1.0        # [N] svc grip (gripper: per jaw; hand: summed) above this = holding
    lift_dz: float = 0.02         # [m] hand raised this far above where the grip started = lifted (payload update)
    payload_alpha: float = 0.02   # per proprio step (200 Hz): ~0.25 s average
    rls_forget: float = 0.999
    rls_prior: float = 100.0      # ridge prior on θ: P0 = I / prior. 0.01 overfit the few free poses (15-23 N carry
                                  # error); 1 broke the ViperX + LEAP payload (error 1.6); 100 best on both arms
    onset_tau: float = 0.2        # [s] slow average the onset is high-passed against
    onset_mode: str = "up"        # "up": upward part of the high-passed force (a support pushing back; no false alarms
                                  # in carry, ViperX 25% with "norm"); "norm": its magnitude
    detect_threshold: float = 16.0
    detect_scale: float = 4.0


N_EXTRA = 4   # m̂, onset, P(contact), σ_F


def path(robot: str):
    return BTP_ROOT / "data" / "rl" / f"grip_calib_{robot}.json"


def features(q: np.ndarray) -> np.ndarray:
    """Fourier features of the six arm joints (and the shoulder+elbow sum, the main gravity coupling)."""
    a = q[:6]
    s = np.concatenate([[a[1] + a[2], a[1] + a[2] + a[3]], a])
    return np.concatenate([[1.0], np.sin(s), np.cos(s)])


class SVCPlus:
    """Per-episode state of the improved channel. Driven from GraspEnv._physics at the proprio rate."""

    def __init__(self, cfg: SVCPlusConfig, robot: str, hand: bool, dt: float, n_grip: int):
        self.cfg, self.hand, self.dt = cfg, hand, dt
        self.n_feat = len(features(np.zeros(6)))
        calib = json.loads(path(robot).read_text()) if (cfg.grip_calib and path(robot).exists()) else None
        self.calib = (np.asarray(calib["a"]), np.asarray(calib["b"])) if calib else (np.ones(n_grip),
                                                                                   np.zeros(n_grip))
        self.reset()

    def reset(self) -> None:
        nf = self.n_feat
        self.theta = np.zeros((nf, 6))
        self.P = np.eye(nf) / self.cfg.rls_prior
        self.m_hat, self.m_n = 0.0, 0
        self.gripped_ever, self.z_grip = False, None
        self.slow = None
        self.onset_peak = 0.0
        self.p_contact, self.sigma_f = 0.0, 0.0

    # ---------------------------------------------------------------- 2. pose-dependent bias
    def bias(self, q: np.ndarray) -> np.ndarray:
        return features(q) @ self.theta if self.cfg.bias_fit else np.zeros(6)

    def fit_bias(self, q: np.ndarray, r_arm: np.ndarray) -> None:
        """RLS update of r_free(q) = Φ(q)θ on a contact-free step (same θ shape for all six joints)."""
        if not self.cfg.bias_fit:
            return
        phi = features(q)
        lam = self.cfg.rls_forget
        Pphi = self.P @ phi
        k = Pphi / (lam + phi @ Pphi)
        self.theta += np.outer(k, r_arm - phi @ self.theta)
        self.P = (self.P - np.outer(k, Pphi)) / lam

    # ---------------------------------------------------------------- per proprio step
    def update(self, W: np.ndarray, W_fast: np.ndarray, grip: np.ndarray, ee_z: float, r_arm: np.ndarray,
               sigma_arm: np.ndarray, Jpinv: np.ndarray, free: bool) -> None:
        cfg = self.cfg
        held = float(grip.sum() if self.hand else grip[0]) > cfg.grip_hold
        if held and not self.gripped_ever:
            self.gripped_ever, self.z_grip = True, ee_z
        # 3. onset: unfiltered wrench high-passed against a slow average; peak over the control period
        if self.slow is None:
            self.slow = W_fast[:3].copy()
        a = self.dt / cfg.onset_tau
        self.slow += a * (W_fast[:3] - self.slow)
        hp = W_fast[:3] - self.slow
        on = float(np.linalg.norm(hp)) if cfg.onset_mode == "norm" else max(0.0, float(hp[2]))
        self.onset_peak = max(self.onset_peak, on)
        # 1. payload: vertical force while held and lifted, not during an impact
        if (cfg.payload and held and self.z_grip is not None and ee_z > self.z_grip + cfg.lift_dz
                and self.onset_peak < 3.0 + 2 * self.sigma_f):
            m = max(0.0, -W[2] / G)
            self.m_hat = m if self.m_n == 0 else self.m_hat + cfg.payload_alpha * (m - self.m_hat)
            self.m_n += 1
        # 5. confidence
        if cfg.confidence:
            chi2 = float(np.sum((r_arm / np.maximum(sigma_arm, 1e-6)) ** 2))
            z = (chi2 - cfg.detect_threshold) / cfg.detect_scale
            self.p_contact = 0.9 * self.p_contact + 0.1 * float(1 / (1 + np.exp(-np.clip(z, -30, 30))))
            Sf = Jpinv[:3] * sigma_arm[None, :]
            self.sigma_f = float(np.sqrt(np.sum(Sf ** 2)))

    def out(self, f: np.ndarray) -> np.ndarray:
        """f = [W(6), grip...] (tared) -> [W_contact(6), grip_cal..., m̂, onset, P(contact), σ_F]; resets the onset
        peak for the next control period."""
        f = f.copy()
        if self.cfg.payload and self.m_n > 0:
            f[2] += self.m_hat * G                       # remove the payload's weight (force on the hand: -m g z)
        a, b = self.calib
        f[6:] = np.maximum(a * f[6:] + b, 0.0)
        extra = np.array([self.m_hat if self.cfg.payload else 0.0,
                          self.onset_peak if self.cfg.onset else 0.0,
                          self.p_contact if self.cfg.confidence else 0.0,
                          self.sigma_f if self.cfg.confidence else 0.0])
        self.onset_peak = 0.0
        return np.concatenate([f, extra])


# -------------------------------------------------------------------- calibration of the grip channels
def calibrate(robot: str, episodes: int) -> dict:
    """Fit true grip ≈ a * svc grip + b per channel on scripted pick-and-place rollouts (held steps only)."""
    from svc.rl.grasp_env import GraspEnv, GraspEnvConfig
    env = GraspEnv(GraspEnvConfig(robot=robot, obs="svc_basic", demo_reuse=0.0), seed=11)
    X, Y = [], []
    for ep in range(episodes):
        env.reset(seed=20_000 + ep, options=dict(demo=True))
        done = False
        while not done:
            _, _, te, tr, _ = env.step(np.zeros(5))
            done = te or tr
            X.append(env.f_svc[6:].copy())
            Y.append(env.f_true[6:].copy())
    X, Y = np.array(X), np.array(Y)
    a, b, rms0, rms1 = [], [], [], []
    for c in range(X.shape[1]):
        # steady holding only: both channels above 0.5 N and the true force below its 98th percentile (impacts
        # of a few hundred N at closing/touchdown are not what a grip calibration should fit)
        hi = np.percentile(Y[Y[:, c] > 0.5, c], 98) if (Y[:, c] > 0.5).sum() > 20 else np.inf
        m = (Y[:, c] > 0.5) & (X[:, c] > 0.5) & (Y[:, c] < hi)
        if m.sum() < 20:
            a.append(1.0), b.append(0.0), rms0.append(float("nan")), rms1.append(float("nan"))
            continue
        # through the origin: an intercept made an empty hand read up to 9 N (ViperX + LEAP index finger)
        A = X[m, c][:, None]
        w = np.ones(m.sum())
        for _ in range(10):                                    # Huber IRLS
            sol = np.linalg.lstsq(A * w[:, None], Y[m, c] * w, rcond=None)[0]
            e = np.abs(A @ sol - Y[m, c])
            k = 1.345 * np.median(e) / 0.6745 + 1e-9
            w = np.sqrt(np.where(e <= k, 1.0, k / e))
        a.append(float(sol[0])), b.append(0.0)
        rms0.append(float(np.sqrt(np.mean((X[m, c] - Y[m, c]) ** 2))))
        rms1.append(float(np.sqrt(np.mean((A @ sol - Y[m, c]) ** 2))))
    out = dict(a=a, b=b, rms_before=rms0, rms_after=rms1, n=int(len(X)), episodes=episodes)
    path(robot).parent.mkdir(parents=True, exist_ok=True)
    path(robot).write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--robot", default="vx300s")
    ap.add_argument("--episodes", type=int, default=40)
    a = ap.parse_args()
    if a.calibrate:
        print(a.robot, calibrate(a.robot, a.episodes))


if __name__ == "__main__":
    main()
