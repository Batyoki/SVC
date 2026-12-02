"""Learned likelihood correction L_θ(x | r_{t-H:t}, q_{t-H:t}, q̇_{t-H:t}), trained on simulator contacts.

Per contact group: P(contact) and a categorical over the group's farthest-point anchors. In the hybrid
estimator the particle weight is L_phys(x) · L_θ(anchor(x))^β; alone, it is the UniTac-style baseline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn


class ContactPriorNet(nn.Module):
    def __init__(self, n_in: int, groups: list[str], n_anchors: int, hidden: int = 128):
        super().__init__()
        self.groups = list(groups)
        self.enc = nn.Sequential(nn.Conv1d(n_in, hidden, 5, padding=2), nn.GELU(),
                                 nn.Conv1d(hidden, hidden, 5, padding=2), nn.GELU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.contact = nn.Linear(hidden, len(groups))
        self.where = nn.Linear(hidden, len(groups) * n_anchors)
        self.n_anchors = n_anchors

    def forward(self, x: torch.Tensor):
        """x: (B,H,F) -> contact logits (B,G), anchor logits (B,G,K)."""
        h = self.enc(x.transpose(1, 2)).transpose(1, 2)
        _, hT = self.gru(h)
        hT = hT[-1]
        return self.contact(hT), self.where(hT).view(-1, len(self.groups), self.n_anchors)


class LearnedLikelihood:
    """Inference wrapper used by SVCEstimator (expects history rows [r, q, q̇])."""

    def __init__(self, path: str | Path, device: str = "cpu"):
        ck = torch.load(path, map_location=device, weights_only=False)
        self.meta = ck["meta"]
        self.net = ContactPriorNet(**self.meta["net"]).to(device).eval()
        self.net.load_state_dict(ck["state_dict"])
        self.mean, self.std = np.array(self.meta["mean"]), np.array(self.meta["std"])
        self.H, self.device = self.meta["history"], device

    @torch.no_grad()
    def predict(self, hist: np.ndarray):
        x = (hist[-self.H:] - self.mean) / self.std
        if len(x) < self.H:
            x = np.concatenate([np.repeat(x[:1], self.H - len(x), 0), x])
        c, w = self.net(torch.as_tensor(x[None], dtype=torch.float32, device=self.device))
        return torch.sigmoid(c)[0].cpu().numpy(), torch.log_softmax(w, -1)[0].cpu().numpy()

    def log_probs(self, hist: np.ndarray) -> dict[str, np.ndarray]:
        _, logp = self.predict(hist)
        return {g: logp[i] for i, g in enumerate(self.net.groups)}


def make_windows(features: np.ndarray, active: np.ndarray, anchor: np.ndarray, H: int, stride: int = 2):
    """features (T,F); active (T,G) bool; anchor (T,G) int (-1 if inactive) -> windows ending at each t."""
    idx = np.arange(H - 1, len(features), stride)
    X = np.stack([features[t - H + 1: t + 1] for t in idx])
    return X, active[idx], anchor[idx]
