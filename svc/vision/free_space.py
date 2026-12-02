"""Camera free-space prior on contact location: the camera says where a contact *can* be.

A depth camera cannot see a contact (it is hidden between the robot and the object), but it can see *empty space*.
For a candidate contact point x on the robot surface with outward normal n, look at y = x + δ n, just outside the
surface where the touching object would have to be:

* the camera sees past y (observed depth > depth of y + tol): y is observed free, nothing touches x  -> FREE
* the camera sees a scene surface at y (|observed - depth(y)| <= tol): an object is there             -> SUPPORT
* anything else (y outside the image, a depth hole, y hidden behind the object or the robot itself)  -> UNKNOWN

The prior only rules out FREE points (log ε); SUPPORT and UNKNOWN keep the current-based likelihood unchanged, so a
contact behind the object (the case that motivates drawing contact for a policy) is never suppressed. Several
cameras: FREE in any camera rules a point out.

Depth images come from MuJoCo ray casting (mj_multiRay, CPU only, no GL), one ray per pixel centre, with Gaussian
depth noise and random holes, so the same code runs on the login node and inside SLURM jobs.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

FREE, SUPPORT, UNKNOWN = 0, 1, 2


@dataclass
class VisionConfig:
    cameras: tuple[str, ...] = ("front", "side")
    width: int = 128                 # depth image resolution (rays per frame = width * height per camera)
    height: int = 128
    noise_mm: float = 2.0            # depth noise std
    hole_frac: float = 0.0           # share of pixels with no depth (real sensors: shiny / thin / edge pixels)
    delta_mm: float = 5.0            # how far outside the surface the touching object must be
    tol_mm: float = 6.0              # depth agreement band (>= 3 x noise)
    every: int = 10                  # estimator steps per camera frame (dt 4 ms -> 25 Hz)
    eps: float = 1e-4                # prior weight of a point the camera sees as free
    support_gain: float = 1.0        # prior weight of a point next to an observed object surface (>1 favours it)
    support_in_detection: bool = True  # False: the support bonus shapes only *where* (particles, MAP), not *whether*
                                       # (the evidence gap), so a strong gain cannot create contacts
    tip_margin: float | None = None  # "tip, not create": the camera may raise the evidence gap only where motor
                                     # current alone already reaches tip_margin x the detection threshold; below
                                     # that the current-only gap is used (needs support_in_detection=True)
    erode: bool = False              # rule a point out only if its surface-graph neighbours are free too
    # cameras mounted on the robot, added to the scene: (name, body, pos, lookat in the body frame, fovy)
    mounted: tuple = ()
    seed: int = 0


# an ALOHA-style wrist camera: above the gripper, looking at the fingertips
WRIST = {"vx300s": ("wrist", "gripper_link", (0.0, 0.0, 0.07), (0.13, 0.0, -0.01), 87.0)}


class RayDepthCamera:
    """z-depth and geom id per pixel of a MuJoCo camera, by ray casting (pinhole, OpenGL camera axes)."""

    def __init__(self, model: mujoco.MjModel, name: str, width: int, height: int):
        self.m, self.id = model, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        if self.id < 0:
            raise KeyError(f"camera {name!r} not in the scene")
        self.W, self.H = width, height
        self.f = 0.5 * height / np.tan(np.deg2rad(model.cam_fovy[self.id]) / 2)
        u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
        # camera frame: x right, y up, looking along -z; z component -1 makes the ray distance the z-depth
        self.dirs_cam = np.stack([(u - width / 2) / self.f, -(v - height / 2) / self.f, -np.ones_like(u)], -1)
        self.dirs_cam = self.dirs_cam.reshape(-1, 3)

    def pose(self, data: mujoco.MjData):
        return data.cam_xpos[self.id].copy(), data.cam_xmat[self.id].reshape(3, 3).copy()

    def render(self, data: mujoco.MjData):
        c, R = self.pose(data)
        vec = (self.dirs_cam @ R.T).ravel()
        n = self.W * self.H
        geom, dist = np.zeros(n, np.int32), np.zeros(n)
        try:        # MuJoCo >= 3.3 takes an optional normal output; 3.2 (LIBERO env) does not
            mujoco.mj_multiRay(self.m, data, c, vec, None, 1, -1, geom, dist, None, n, 10.0)
        except TypeError:
            mujoco.mj_multiRay(self.m, data, c, vec, None, 1, -1, geom, dist, n, 10.0)
        depth = np.where(dist < 0, np.inf, dist)
        return depth.reshape(self.H, self.W), geom.reshape(self.H, self.W)

    def project(self, data: mujoco.MjData, pts: np.ndarray):
        """World points (N,3) -> pixel (u, v) as ints and z-depth; z <= 0 means behind the camera."""
        c, R = self.pose(data)
        pc = (pts - c) @ R
        z = -pc[:, 2]
        zs = np.where(z > 1e-6, z, np.nan)
        u = np.floor(self.f * pc[:, 0] / zs + self.W / 2)
        v = np.floor(-self.f * pc[:, 1] / zs + self.H / 2)
        return u, v, z


class FreeSpacePrior:
    """Per-frame depth images of the true scene, and the FREE / SUPPORT / UNKNOWN label of candidate points."""

    def __init__(self, model: mujoco.MjModel, robot_geom: np.ndarray, cfg: VisionConfig):
        self.m, self.d, self.cfg = model, mujoco.MjData(model), cfg
        self.robot_geom = robot_geom                    # (ngeom,) bool: geom belongs to the robot
        self.cams = [RayDepthCamera(model, c, cfg.width, cfg.height) for c in cfg.cameras]
        self.rng = np.random.default_rng(cfg.seed)
        self.frames = []

    def update(self, qpos: np.ndarray) -> None:
        """New camera frame with the true robot configuration (the camera sees the real robot and scene)."""
        self.d.qpos[: len(qpos)] = qpos
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)
        self.frames = []
        for cam in self.cams:
            depth, geom = cam.render(self.d)
            depth = depth + self.rng.normal(0, self.cfg.noise_mm * 1e-3, depth.shape)
            if self.cfg.hole_frac > 0:
                depth[self.rng.random(depth.shape) < self.cfg.hole_frac] = np.nan
            self.frames.append((cam, depth, geom))

    def classify(self, points: np.ndarray, normals: np.ndarray) -> np.ndarray:
        """Label (N,) for candidate contact points/normals (world, from the estimator's own robot model)."""
        y = points + normals * self.cfg.delta_mm * 1e-3
        tol = self.cfg.tol_mm * 1e-3
        free = np.zeros(len(y), bool)
        support = np.zeros(len(y), bool)
        for cam, depth, geom in self.frames:
            u, v, z = cam.project(self.d, y)
            ok = np.isfinite(u) & (u >= 0) & (u < cam.W) & (v >= 0) & (v < cam.H) & (z > 0)
            ui, vi = np.where(ok, u, 0).astype(int), np.where(ok, v, 0).astype(int)
            D = depth[vi, ui]
            seen = ok & ~np.isnan(D)
            free |= seen & (D > z + tol)
            g = geom[vi, ui]
            support |= seen & (np.abs(D - z) <= tol) & (g >= 0) & ~self.robot_geom[np.maximum(g, 0)]
        lab = np.full(len(y), UNKNOWN)
        lab[support] = SUPPORT
        lab[free & ~support] = FREE
        return lab

    def logp(self, labels: np.ndarray) -> np.ndarray:
        return np.select([labels == FREE, labels == SUPPORT], [np.log(self.cfg.eps), np.log(self.cfg.support_gain)], 0.0)


def robot_geom_mask(model: mujoco.MjModel, prefixes: tuple[str, ...] | None = None) -> np.ndarray:
    """Geoms on the robot. Probe scenes: everything except the world body (floor) and obstacle bodies. Scenes
    with many objects (LIBERO): bodies whose names start with one of `prefixes` (e.g. robot0_, gripper0_)."""
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(b)) or "" for b in model.geom_bodyid]
    if prefixes:
        return np.array([n.startswith(tuple(prefixes)) for n in names])
    return np.array([b != 0 and not n.startswith("obstacle") for b, n in zip(model.geom_bodyid, names)])


def episode_prior(attrs: dict, cfg: VisionConfig) -> FreeSpacePrior:
    """Rebuild a probe episode's scene (robot, obstacles, cameras) from its stored metadata."""
    from svc.robots.spec import load_robot_spec
    from svc.sim.scenes import CameraSpec, Obstacle, build_scene, lookat_quat

    spec = load_robot_spec(attrs["robot"])
    obstacles = [Obstacle(**t["obstacle"]) for t in attrs.get("targets", []) if t.get("obstacle")]
    cams = [CameraSpec(**c) for c in attrs["cameras"]]
    mspec, model = build_scene(spec, obstacles, cams, bool(attrs["cfg"].get("floor", True)))
    mounted = cfg.mounted or tuple(WRIST[attrs["robot"]] for c in cfg.cameras if c == "wrist" and attrs["robot"] in WRIST)
    if mounted:
        for name, body, pos, lookat, fovy in mounted:
            mspec.body(body).add_camera(name=name, pos=list(pos), quat=lookat_quat(pos, lookat), fovy=fovy)
        model = mspec.compile()
    return FreeSpacePrior(model, robot_geom_mask(model), cfg)


def surface_labels(prior: FreeSpacePrior, surfaces: dict, data, idx) -> dict[str, np.ndarray]:
    """FREE / SUPPORT / UNKNOWN for every sample of every group, with the robot posed in `data` (the
    estimator's own model at the measured joint angles). With cfg.erode, a FREE sample whose surface-graph
    neighbours are not all FREE becomes UNKNOWN: the edge of a contact patch is never ruled out by a single
    noisy pixel."""
    out = {}
    for g, s in surfaces.items():
        lab = prior.classify(*s.to_world(data, idx))
        if prior.cfg.erode:
            free = lab == FREE
            lab = np.where(free & ~free[s.neighbors].all(1), UNKNOWN, lab)
        out[g] = lab
    return out
