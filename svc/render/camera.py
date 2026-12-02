"""Pinhole camera (OpenCV convention), projection of points and of 3D covariances into the image."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass
class PinholeCamera:
    K: np.ndarray            # (3,3)
    T_cam_world: np.ndarray  # (4,4): x_cam = R x_world + t; camera looks along +z, y down
    width: int
    height: int

    @property
    def R(self):
        return self.T_cam_world[:3, :3]

    @property
    def t(self):
        return self.T_cam_world[:3, 3]

    def to_cam(self, X: np.ndarray) -> np.ndarray:
        return X @ self.R.T + self.t

    def project(self, X: np.ndarray):
        """World points (N,3) -> pixels (N,2), depth (N,)."""
        Xc = self.to_cam(np.atleast_2d(X))
        z = Xc[:, 2]
        uv = (Xc @ self.K.T)[:, :2] / z[:, None]
        return uv, z

    def projection_jacobian(self, X: np.ndarray) -> np.ndarray:
        """∂(u,v)/∂X_world, (N,2,3)."""
        Xc = self.to_cam(np.atleast_2d(X))
        x, y, z = Xc.T
        fx, fy = self.K[0, 0], self.K[1, 1]
        J = np.zeros((len(Xc), 2, 3))
        J[:, 0, 0], J[:, 0, 2] = fx / z, -fx * x / z ** 2
        J[:, 1, 1], J[:, 1, 2] = fy / z, -fy * y / z ** 2
        return J @ self.R

    def project_gaussian(self, mu: np.ndarray, cov: np.ndarray):
        """μ_2D = π(μ_3D), Σ_2D = J_π Σ_3D J_πᵀ (first-order)."""
        uv, z = self.project(mu[None])
        J = self.projection_jacobian(mu[None])[0]
        return uv[0], J @ cov @ J.T, z[0]

    def unproject(self, uv: np.ndarray, depth: np.ndarray) -> np.ndarray:
        pix = np.concatenate([np.atleast_2d(uv), np.ones((len(np.atleast_2d(uv)), 1))], 1)
        Xc = (pix @ np.linalg.inv(self.K).T) * np.asarray(depth)[:, None]
        return (Xc - self.t) @ self.R


def mujoco_camera(model: mujoco.MjModel, data: mujoco.MjData, name: str, width: int, height: int) -> PinholeCamera:
    """Intrinsics from fovy (square pixels) and extrinsics from the camera's current pose."""
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
    fy = 0.5 * height / np.tan(np.deg2rad(model.cam_fovy[cid]) / 2)
    K = np.array([[fy, 0, width / 2], [0, fy, height / 2], [0, 0, 1.0]])
    R_wc = data.cam_xmat[cid].reshape(3, 3)            # columns: cam x (right), y (up), z (backward)
    R_cv = R_wc @ np.diag([1.0, -1.0, -1.0])           # to OpenCV: y down, z forward
    T = np.eye(4)
    T[:3, :3] = R_cv.T
    T[:3, 3] = -R_cv.T @ data.cam_xpos[cid]
    return PinholeCamera(K, T, width, height)


def plucker_rays(cam: PinholeCamera) -> np.ndarray:
    """Per-pixel Plücker embedding (d, o×d) in world frame, (H,W,6): the camera-conditioning baseline."""
    u, v = np.meshgrid(np.arange(cam.width) + 0.5, np.arange(cam.height) + 0.5)
    pix = np.stack([u, v, np.ones_like(u)], -1)
    d = pix @ np.linalg.inv(cam.K).T @ cam.R
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    o = -cam.R.T @ cam.t
    return np.concatenate([d, np.cross(o, d)], -1)
