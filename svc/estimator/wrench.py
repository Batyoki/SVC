"""Software force/torque sensor: the estimated external joint torque mapped to a wrench at a point of the hand.

τ_ext = Jᵀ W for a wrench W = [F, M] acting at the site (world frame, moment about the site), so
W = (J Jᵀ + λI)⁻¹ J τ̂_ext on the arm joints. Uses only the nominal robot model and the measured joint
positions; τ̂_ext is the momentum observer's residual (current-based), so no force sensor is involved.
"""

from __future__ import annotations

import mujoco
import numpy as np

from svc.estimator.dynamics import NominalDynamics


def site_wrench(dyn: NominalDynamics, q: np.ndarray, tau: np.ndarray, site: str = "pinch", n_arm: int = 6,
                lam: float = 1e-4) -> np.ndarray:
    """q, tau: (T, n) reduced joint positions and external torques -> (T, 6) wrench [F, M] at the site."""
    m, d, idx = dyn.model, dyn.data, dyn.idx
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, site)
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    cols = idx.dofs[:n_arm]
    out = np.zeros((len(q), 6))
    for t in range(len(q)):
        idx.set_state(d, q[t])
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_jacSite(m, d, jp, jr, sid)
        J = np.vstack([jp, jr])[:, cols]
        out[t] = np.linalg.solve(J @ J.T + lam * np.eye(6), J @ tau[t, :n_arm])
    return out
