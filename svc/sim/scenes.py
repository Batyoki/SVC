"""Scene assembly with MjSpec: robot MJCF + obstacles/objects + cameras + lights."""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from svc.robots.spec import RobotSpec, load_mjspec

_G = mujoco.mjtGeom
SHAPES = {"box": _G.mjGEOM_BOX, "sphere": _G.mjGEOM_SPHERE, "cylinder": _G.mjGEOM_CYLINDER}


@dataclass
class Obstacle:
    shape: str
    size: list[float]
    pos: list[float]
    quat: list[float] = field(default_factory=lambda: [1.0, 0, 0, 0])
    free: bool = False          # free object (graspable) or fixed to the world
    mass: float = 0.1
    friction: float = 0.8
    rgba: list[float] = field(default_factory=lambda: [0.85, 0.45, 0.2, 1.0])


@dataclass
class CameraSpec:
    name: str
    pos: list[float]
    lookat: list[float]
    fovy: float = 58.0
    width: int = 256
    height: int = 256


def lookat_quat(pos, lookat, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """MuJoCo camera orientation (x right, y up, looking along -z) facing `lookat`."""
    fwd = np.asarray(lookat, float) - np.asarray(pos, float)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(fwd, (0.0, 1.0, 0.0))
    right /= np.linalg.norm(right)
    R = np.stack([right, np.cross(right, fwd), -fwd], axis=1)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    return q


def build_scene(robot: RobotSpec, obstacles: list[Obstacle] = (), cameras: list[CameraSpec] = (),
                floor: bool = True, timestep: float = 0.002) -> tuple[mujoco.MjSpec, mujoco.MjModel]:
    spec = load_mjspec(robot)
    spec.option.timestep = timestep
    wb = spec.worldbody
    wb.add_light(pos=[0, 0, 2.0], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.7, 0.7, 0.7])
    if floor:
        wb.add_geom(name="floor", type=_G.mjGEOM_PLANE, size=[2, 2, 0.05], rgba=[0.3, 0.35, 0.4, 1])
    for i, o in enumerate(obstacles):
        b = wb.add_body(name=f"obstacle_{i}", pos=o.pos, quat=o.quat)
        if o.free:
            b.add_freejoint()
        b.add_geom(name=f"obstacle_{i}_geom", type=SHAPES[o.shape], size=list(o.size) + [0] * (3 - len(o.size)),
                   rgba=o.rgba, friction=[o.friction, 0.005, 0.0001], mass=o.mass)
    for c in cameras:
        wb.add_camera(name=c.name, pos=c.pos, quat=lookat_quat(c.pos, c.lookat), fovy=c.fovy)
    return spec, spec.compile()
