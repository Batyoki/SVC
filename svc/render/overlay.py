"""Image-space contact overlays: uncertainty ellipses with P(contact) opacity, force arrows, markers."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from svc.render.camera import PinholeCamera

PALETTE = [(230, 80, 60), (60, 140, 230), (80, 190, 90), (220, 170, 40), (170, 90, 210), (40, 200, 200)]


@dataclass
class OverlayStyle:
    max_alpha: float = 0.85
    n_sigma: float = 2.0           # blob support in standard deviations
    min_sigma_px: float = 2.0      # floor on rendered spread (sub-pixel posteriors stay visible)
    fixed_sigma_px: float = 6.0    # SVC-point / oracle spread
    arrow_m_per_N: float = 0.01    # 1 N -> 1 cm in the world before projection
    arrow_max_m: float = 0.08
    arrow_max_frac: float | None = None   # also cap the drawn length to this fraction of the image width
                                          # (a wrist camera centimetres away makes 8 cm span half the image)
    marker_px: int = 4
    draw_arrows: bool = True


def _px(uv: np.ndarray) -> tuple[int, int]:
    return int(round(float(uv[0]))), int(round(float(uv[1])))


def _drawable(uv: np.ndarray, img: np.ndarray, margin: float = 4.0) -> bool:
    """A point just in front of the camera projects to coordinates OpenCV cannot take (int32 overflow); skip
    anything not finite or further than `margin` image sizes outside the frame."""
    H, W = img.shape[:2]
    return bool(np.all(np.isfinite(uv)) and -margin * W < uv[0] < (1 + margin) * W
                and -margin * H < uv[1] < (1 + margin) * H)


def group_color(i: int) -> tuple[int, int, int]:
    return PALETTE[i % len(PALETTE)]


def draw_gaussian(img: np.ndarray, mu2: np.ndarray, cov2: np.ndarray, color, alpha: float, style: OverlayStyle):
    """Alpha-blend exp(-½ d_M²) in place, with d_M the Mahalanobis distance under cov2."""
    w, V = np.linalg.eigh(0.5 * (cov2 + cov2.T))
    w = np.maximum(w, style.min_sigma_px ** 2)
    cov2 = V @ np.diag(w) @ V.T
    r = style.n_sigma * np.sqrt(w.max()) + 1
    H, W = img.shape[:2]
    x0, x1 = int(max(0, mu2[0] - r)), int(min(W, mu2[0] + r + 1))
    y0, y1 = int(max(0, mu2[1] - r)), int(min(H, mu2[1] + r + 1))
    if x0 >= x1 or y0 >= y1:
        return
    u, v = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    d = np.stack([u - mu2[0], v - mu2[1]], -1)
    m2 = np.einsum("...i,ij,...j->...", d, np.linalg.inv(cov2), d)
    # fade to exactly 0 on the n_sigma ellipse: a plain truncated Gaussian leaves a visible square edge
    # (alpha·e^{-2} ≈ 0.1 at 2σ), which on a large posterior reads as a box, not a blob
    tail = np.exp(-0.5 * style.n_sigma ** 2)
    a = (alpha * np.clip((np.exp(-0.5 * m2) - tail) / (1 - tail), 0, 1))[..., None]
    patch = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = np.clip((1 - a) * patch + a * np.array(color, np.float32), 0, 255).astype(np.uint8)


def draw_force_arrow(img, cam: PinholeCamera, x: np.ndarray, f: np.ndarray, color, style: OverlayStyle, alpha=1.0):
    L = min(np.linalg.norm(f) * style.arrow_m_per_N, style.arrow_max_m)
    if L < 1e-4:
        return
    tip = x + f / (np.linalg.norm(f) + 1e-12) * L
    (p0, p1), z = cam.project(np.stack([x, tip]))
    if np.any(z <= 0) or not _drawable(p0, img):
        return
    if style.arrow_max_frac is not None:
        d = p1 - p0
        cap = style.arrow_max_frac * img.shape[1]
        if np.linalg.norm(d) > cap:
            p1 = p0 + d / np.linalg.norm(d) * cap
    if not _drawable(p1, img):
        return
    alpha = float(np.asarray(alpha).squeeze())   # live estimator P(contact) is a numpy scalar/array; OpenCV 5 wants a double
    layer = img.copy()
    cv2.arrowedLine(layer, _px(p0), _px(p1), color, 2,
                    cv2.LINE_AA, tipLength=0.3)
    cv2.addWeighted(layer, alpha, img, 1 - alpha, 0, dst=img)


def draw_posterior(img, cam: PinholeCamera, mean, cov3, p_contact, force, color, style: OverlayStyle):
    mu2, cov2, z = cam.project_gaussian(mean, cov3)
    if z <= 0:
        return
    p_contact = float(np.asarray(p_contact).squeeze())
    draw_gaussian(img, mu2, cov2, color, style.max_alpha * p_contact, style)
    if style.draw_arrows and force is not None:
        draw_force_arrow(img, cam, mean, force, color, style, alpha=p_contact)


def draw_marker(img, cam: PinholeCamera, x, color, style: OverlayStyle, filled=True):
    (uv,), (z,) = cam.project(x[None])
    if z > 0 and _drawable(uv, img):
        cv2.circle(img, _px(uv), style.marker_px, color, -1 if filled else 1, cv2.LINE_AA)
