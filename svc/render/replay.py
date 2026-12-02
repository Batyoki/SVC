"""Re-render camera frames of a logged episode from its simulator states (collect on CPU, render on GPU)."""

from __future__ import annotations

import mujoco
import numpy as np

from svc.render.camera import mujoco_camera
from svc.robots.spec import RobotSpec
from svc.sim.scenes import CameraSpec, Obstacle, build_scene


def rerender(spec: RobotSpec, arrays: dict, attrs: dict, cameras: list[CameraSpec] | None = None,
             hz: float | None = None, window: tuple[int, int] | None = None) -> dict:
    """Returns {camera: {rgb (T,H,W,3), step (T,), K (3,3), T_cam_world (T,4,4)}}."""
    cameras = cameras or [CameraSpec(**c) for c in attrs["cameras"]]
    obstacles = [Obstacle(**t["obstacle"]) for t in attrs["targets"]]
    _, model = build_scene(spec, obstacles, cameras, attrs["cfg"]["floor"], attrs["cfg"]["timestep"])
    g = model.vis.global_   # offscreen buffer must hold the largest camera (default 640x480)
    g.offwidth, g.offheight = max(g.offwidth, *(c.width for c in cameras)), max(g.offheight, *(c.height for c in cameras))
    model.vis.quality.offsamples = max(model.vis.quality.offsamples, 8)
    data = mujoco.MjData(model)
    every = max(1, int(round(1.0 / ((hz or attrs["cfg"]["camera_hz"]) * attrs["dt"]))))
    lo, hi = window or (0, len(arrays["qpos"]))
    steps = np.arange(lo, min(hi, len(arrays["qpos"])), every)
    out = {}
    for c in cameras:
        with mujoco.Renderer(model, c.height, c.width) as r:
            rgb, T = [], []
            for k in steps:
                data.qpos[:] = arrays["qpos"][k]
                mujoco.mj_forward(model, data)
                r.update_scene(data, camera=c.name)
                rgb.append(r.render().copy())
                cam = mujoco_camera(model, data, c.name, c.width, c.height)
                T.append(cam.T_cam_world)
            out[c.name] = dict(rgb=np.array(rgb), step=steps, K=cam.K, T_cam_world=np.array(T))
    return out
