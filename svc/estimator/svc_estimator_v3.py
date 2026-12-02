"""Estimator v3 (2026-11-28): a per-joint current-bias term in the friction identification.

Wave A and test D found a constant Hall-sensor offset b_j (plus a slow walk) to be the estimator's weak spot: the
residual picks up k_t,j b_j, and the friction regressor [-tanh(q̇/ε), -q̇] (svc/estimator/friction.py) has no
constant column to absorb it, so it shows up as a phantom contact torque. v3 appends a constant column:
    d_j = -Δf_c,j tanh(q̇_j/ε) - Δb_j q̇_j + β_j,          β_j ≈ k_t,j b_j
fitted by the same RLS, on the same contact-free moving steps, with the same forgetting (so a slow walk is
tracked). v1/v2 are untouched; with bias_id=False this class is v2 exactly.

    from svc.estimator.svc_estimator_v3 import EstimatorConfigV3, SVCEstimatorV3
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from svc.estimator.friction import FrictionID
from svc.estimator.svc_estimator_v2 import EstimatorConfigV2, SVCEstimatorV2


class FrictionBiasID(FrictionID):
    def __init__(self, base: FrictionID, bias_prior_std: float):
        self.__dict__.update(base.__dict__)
        p = np.diag(self.P0)
        self.P0 = np.diag(np.concatenate([p, [bias_prior_std ** 2]]))
        self.reset()

    def reset(self) -> None:
        self.theta = np.zeros((self.n, 3))
        self.P = np.repeat(self.P0[None], self.n, 0)
        self.phi_f = np.zeros((self.n, 3))
        self.n_updates = np.zeros(self.n, int)

    def regressor(self, qd: np.ndarray) -> np.ndarray:
        return np.stack([-np.tanh(qd / self.eps), -qd, np.ones_like(qd)], -1)


@dataclass
class EstimatorConfigV3(EstimatorConfigV2):
    bias_id: bool = False            # True: identify a constant torque offset per joint (current bias × k_t)
    bias_prior_std: float = 0.5      # prior std of that offset [N m]


class SVCEstimatorV3(SVCEstimatorV2):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        if getattr(self.cfg, "bias_id", False):
            self.friction = FrictionBiasID(self.friction, self.cfg.bias_prior_std)
