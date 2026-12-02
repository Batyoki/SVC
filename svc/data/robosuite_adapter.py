"""Log SVC proprioception and ground truth from any robosuite env (robosuite 1.5 here, 1.4 inside LIBERO).

robosuite steps physics several times per env.step; the logger wraps sim.step and, where it exists, sim.step2
(robosuite 1.5 with lite_physics; 1.4 has no step2), so the observer sees every physics step (or every
`decimation`-th), as a real servo bus would, independent of the policy rate.
"""

from __future__ import annotations

import copy

import mujoco
import numpy as np

from svc.estimator.dynamics import NominalDynamics
from svc.robots.spec import RobotIndex, RobotSpec
from svc.sim.current import ServoSensors
from svc.sim.ground_truth import aggregate_by_group, external_torque, robot_contacts


def mj_handles(env):
    return env.sim.model._model, env.sim.data._data


def nominal_from_env(spec: RobotSpec, env) -> NominalDynamics:
    """Estimator model = a frozen copy of the env's compiled model (robot rows only are ever used)."""
    model, _ = mj_handles(env)
    return NominalDynamics(spec, model=copy.deepcopy(model))


class RobosuiteLogger:
    def __init__(self, env, spec: RobotSpec, rng: np.random.Generator | None = None, decimation: int = 1,
                 kt_true: np.ndarray | None = None):
        self.env, self.spec = env, spec
        self.model, self.data = mj_handles(env)
        self.idx = RobotIndex(self.model, spec)
        rng = rng or np.random.default_rng(0)
        self.sensors = ServoSensors(self.idx, kt_true if kt_true is not None else spec.current.kt, rng)
        self.decimation, self._k = decimation, 0
        self.groups = list(spec.groups)
        self.log = []
        self._sim = env.sim       # robosuite may replace env.sim on reset: unhook the sim that was hooked
        self._orig = {name: getattr(env.sim, name) for name in ("step", "step2") if hasattr(env.sim, name)}
        for name, fn in self._orig.items():
            setattr(env.sim, name, self._wrap(fn))

    @property
    def dt(self) -> float:
        return self.model.opt.timestep * self.decimation

    def _wrap(self, fn):
        def stepped(*a, **kw):
            out = fn(*a, **kw)
            self._k += 1
            if self._k % self.decimation == 0:
                self.log.append(self.read())
            return out
        return stepped

    def read(self) -> dict:
        m, d, idx = self.model, self.data, self.idx
        q, qd, i, tau_m = self.sensors.read(m, d)
        cs = robot_contacts(m, d, idx)
        agg = aggregate_by_group(cs, self.groups, d, idx)
        return dict(q=q, qd=qd, current=i, tau_motor=tau_m, tau_ext=external_torque(m, d, idx, cs),
                    tau_ext_groups=external_torque(m, d, idx, cs, groups_only=True), qpos=d.qpos.copy(),
                    gt={g: agg[g] for g in self.groups},
                    ee={g: d.xpos[idx.group_bodies[g][0]].copy() for g in self.groups})

    def arrays(self) -> dict:
        L = self.log
        out = {k: np.array([r[k] for r in L]) for k in ["q", "qd", "current", "tau_motor", "tau_ext",
                                                        "tau_ext_groups", "qpos"]}
        out["gt"] = {g: {k: np.array([r["gt"][g][k] for r in L]) for k in L[0]["gt"][g]} for g in self.groups}
        out["ee"] = {g: {"xpos": np.array([r["ee"][g] for r in L])} for g in self.groups}
        return out

    def close(self):
        for name in self._orig:
            self._sim.__dict__.pop(name, None)   # drop the instance-level hook; the class method shows again
