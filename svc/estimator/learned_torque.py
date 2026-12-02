"""Learned external-torque baseline (NEXT-style, audit 2026-11-16 §4.7): an MLP that predicts the motor torque a
contact-free motion needs from a short history of (q, q̇, i), trained on contact-free steps only. Its residual
    r_learned = k_t i - f_theta(q, q̇ history)
plays the role of the momentum observer's residual, with no rigid-body model, friction model or observer gain.
Compared on held-out probe episodes by residual RMSE against the true external torque and by a contact-detection AUC
(analysis/learned_torque_baseline.py).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class TorqueMLP(nn.Module):
    def __init__(self, n_in: int, n_out: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, n_out))

    def forward(self, x):
        return self.net(x)


def windows(q: np.ndarray, qd: np.ndarray, tau_m: np.ndarray, H: int) -> np.ndarray:
    """Features at every step t: [q_t, q̇_{t-H+1..t}, τ_{m,t-H+1..t-1}] (the current torque is the target)."""
    T, n = q.shape
    pad = lambda a: np.concatenate([np.repeat(a[:1], H - 1, 0), a])
    qd_p, tm_p = pad(qd), pad(tau_m)
    f = [q]
    for h in range(H):
        f.append(qd_p[h:h + T])
    for h in range(H - 1):
        f.append(tm_p[h:h + T])
    return np.concatenate(f, 1)


class LearnedTorque:
    def __init__(self, n: int, H: int = 8, hidden: int = 256, device: str = "cpu"):
        self.n, self.H, self.device = n, H, device
        self.net = TorqueMLP(n + H * n + (H - 1) * n, n, hidden).to(device)
        self.mean = self.std = self.ymean = self.ystd = None

    def fit(self, X: np.ndarray, Y: np.ndarray, epochs: int = 30, lr: float = 1e-3, batch: int = 2048, seed: int = 0):
        torch.manual_seed(seed)
        self.mean, self.std = X.mean(0), X.std(0) + 1e-6
        self.ymean, self.ystd = Y.mean(0), Y.std(0) + 1e-6
        x = torch.as_tensor((X - self.mean) / self.std, dtype=torch.float32, device=self.device)
        y = torch.as_tensor((Y - self.ymean) / self.ystd, dtype=torch.float32, device=self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        n = len(x)
        for ep in range(epochs):
            perm = torch.randperm(n, device=self.device)
            tot = 0.0
            for i in range(0, n, batch):
                b = perm[i:i + batch]
                loss = nn.functional.smooth_l1_loss(self.net(x[b]), y[b])
                opt.zero_grad(); loss.backward(); opt.step()
                tot += float(loss) * len(b)
            sched.step()
            yield ep, tot / n

    @torch.no_grad()
    def predict(self, X: np.ndarray) -> np.ndarray:
        x = torch.as_tensor((X - self.mean) / self.std, dtype=torch.float32, device=self.device)
        return self.net(x).cpu().numpy() * self.ystd + self.ymean

    def residual(self, q, qd, tau_m) -> np.ndarray:
        return tau_m - self.predict(windows(q, qd, tau_m, self.H))
