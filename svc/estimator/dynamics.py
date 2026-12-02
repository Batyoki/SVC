"""Rigid-body terms of the estimator's own (nominal, robot-only) model, in reduced joint coordinates."""

from __future__ import annotations

import mujoco
import numpy as np

from svc.robots.spec import RobotIndex, RobotSpec, load_robot_model


def skew(v: np.ndarray) -> np.ndarray:
    """Batched cross-product matrix: (...,3) -> (...,3,3)."""
    z = np.zeros(v.shape[:-1])
    return np.stack([np.stack([z, -v[..., 2], v[..., 1]], -1),
                     np.stack([v[..., 2], z, -v[..., 0]], -1),
                     np.stack([-v[..., 1], v[..., 0], z], -1)], -2)


def _full_mass(m, d, dst) -> None:
    """mj_fullM is (m, d, dst) in MuJoCo >= 3.3 and (m, dst, qM) before (the LIBERO env pins 3.2.7)."""
    try:
        mujoco.mj_fullM(m, d, dst)
    except TypeError:
        mujoco.mj_fullM(m, dst, d.qM)


def passive_gravcomp(m: mujoco.MjModel, d: mujoco.MjData) -> np.ndarray:
    """Gravity compensation MuJoCo routes through qfrc_passive. On hardware the servos supply it,
    so it belongs to the motor torque (and the current), not to the passive forces."""
    if not np.any(m.body_gravcomp):
        return np.zeros(m.nv)
    act = getattr(m, "jnt_actgravcomp", np.zeros(m.njnt))[m.dof_jntid]
    return d.qfrc_gravcomp * (1 - act)


class NominalDynamics:
    """M(q), C(q,q̇)q̇ + g(q), passive and friction terms, and contact Jacobians from the nominal MJCF.

    Built from the robot file alone, never from the simulated scene, so model error and the absence of
    object knowledge are the same as they will be on hardware.
    """

    def __init__(self, spec: RobotSpec, model: mujoco.MjModel | None = None, coulomb_vel_eps: float = 0.02):
        self.spec = spec
        self.model = model if model is not None else load_robot_model(spec)
        self.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT  # no self-contact in the observer
        self.data = mujoco.MjData(self.model)
        self.idx = RobotIndex(self.model, spec)
        self.n = self.idx.n
        self.vel_eps = coulomb_vel_eps
        self._Mfull = np.zeros((self.model.nv, self.model.nv))
        self._jacp = np.zeros((3, self.model.nv))
        self._jacr = np.zeros((3, self.model.nv))
        self.update(self.idx.home_q(), np.zeros(self.n))

    def update(self, q: np.ndarray, qd: np.ndarray) -> None:
        m, d, ix = self.model, self.data, self.idx
        ix.set_state(d, q, qd)
        mujoco.mj_fwdPosition(m, d)
        mujoco.mj_fwdVelocity(m, d)
        _full_mass(m, d, self._Mfull)
        A = ix.A
        self.M = A.T @ self._Mfull[np.ix_(ix.dofs, ix.dofs)] @ A
        self.bias = ix.reduce(d.qfrc_bias)
        self.passive = ix.reduce(d.qfrc_passive - passive_gravcomp(m, d))
        qd_full = A @ qd
        self.friction = A.T @ (m.dof_frictionloss[ix.dofs] * np.tanh(qd_full / self.vel_eps))
        self._body_cache = {}

    def body_jacobian(self, body: int):
        """(Jp at body origin, Jr, origin) in reduced coordinates, cached per update."""
        if body not in self._body_cache:
            mujoco.mj_jacBody(self.model, self.data, self._jacp, self._jacr, body)
            A, dofs = self.idx.A, self.idx.dofs
            self._body_cache[body] = (self._jacp[:, dofs] @ A, self._jacr[:, dofs] @ A, self.data.xpos[body].copy())
        return self._body_cache[body]

    def point_jacobians(self, points: np.ndarray, bodies: np.ndarray):
        """Translational and rotational Jacobians of world points rigidly attached to `bodies`.

        Jp(x) = Jp(o) - [x - o]x Jr. Returns (N,3,n), (N,3,n).
        """
        Jp = np.empty((len(points), 3, self.n))
        Jr = np.empty_like(Jp)
        for b in np.unique(bodies):
            sel = bodies == b
            jp, jr, o = self.body_jacobian(int(b))
            Jp[sel] = jp[None] - skew(points[sel] - o) @ jr[None]
            Jr[sel] = jr[None]
        return Jp, Jr
