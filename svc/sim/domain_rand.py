"""Per-episode randomisation of the *true* (simulated) robot; the estimator keeps the nominal model."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import mujoco
import numpy as np

from svc.robots.spec import RobotIndex


@dataclass
class DRConfig:
    damping: tuple[float, float] = (0.7, 1.3)
    frictionloss: tuple[float, float] = (0.5, 2.0)
    armature: tuple[float, float] = (0.8, 1.2)
    mass: tuple[float, float] = (0.9, 1.1)
    kt: tuple[float, float] = (0.9, 1.1)            # true / nominal torque constant
    noise_scale: tuple[float, float] = (0.5, 2.0)
    enabled: bool = True


def apply_dr(model: mujoco.MjModel, idx: RobotIndex, cfg: DRConfig, rng: np.random.Generator) -> dict:
    """Mutates `model` in place; returns everything sampled, for the episode record."""
    n_dof, kt_nom = len(idx.dofs), np.asarray(idx.spec.current.kt, float)
    if not cfg.enabled:
        return dict(kt_true=kt_nom, noise_scale=1.0)
    u = lambda r, size=None: rng.uniform(*r, size=size)
    s = dict(damping=u(cfg.damping, n_dof), frictionloss=u(cfg.frictionloss, n_dof), armature=u(cfg.armature, n_dof))
    model.dof_damping[idx.dofs] *= s["damping"]
    model.dof_frictionloss[idx.dofs] *= s["frictionloss"]
    model.dof_armature[idx.dofs] *= s["armature"]
    bodies = np.array(sorted(idx.robot_bodies - {0}))
    s["mass"] = u(cfg.mass, len(bodies))
    model.body_mass[bodies] *= s["mass"]
    model.body_inertia[bodies] *= s["mass"][:, None]
    s["kt_true"] = kt_nom * u(cfg.kt, len(kt_nom))
    s["noise_scale"] = float(u(cfg.noise_scale))
    return s


def dr_to_attrs(cfg: DRConfig) -> dict:
    return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(cfg).items()}
