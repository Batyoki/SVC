"""The eight policy-input conditions of the study, rendered from the same logged frame.

Each returns (image, extra_state). Conditions differ only in what is drawn or appended; the episode,
the camera and the policy are shared, so any difference in success rate is due to the overlay.
"""

from __future__ import annotations

import numpy as np

from svc.render.camera import PinholeCamera
from svc.render.overlay import OverlayStyle, draw_marker, draw_posterior, group_color

CONDITIONS = ["plain", "markers", "current_in_state", "ec2c", "binary", "svc_point", "svc_posterior", "oracle"]


def _fixed_cov(cam: PinholeCamera, x: np.ndarray, sigma_px: float) -> np.ndarray:
    """An isotropic 3D covariance that projects to roughly sigma_px at x's depth."""
    z = cam.to_cam(x[None])[0, 2]
    s = sigma_px * z / cam.K[0, 0]
    return np.eye(3) * s ** 2


def render_condition(name: str, image: np.ndarray, cam: PinholeCamera, frame: dict,
                     style: OverlayStyle | None = None, binary_threshold: float = 0.5):
    """`frame` keys (per group g, all world frame):
    est[g]: p_contact, mean, cov, cov_crlb, map_point, force   (sensorless estimator)
    gt[g]:  active, pos, force                                   (simulator oracle)
    ee[g]:  reference point of the group's link (marker)
    state:  current, residual, q_des, q                          (vectors)
            ec2c (optional): command-execution mismatch for robots without joint targets (LIBERO's OSC Panda)
    """
    style = style or OverlayStyle()
    img = image.copy()
    groups = list(frame["ee"])
    extra = np.zeros(0)
    st = frame.get("state", {})

    if name == "plain":
        pass
    elif name == "markers":
        for i, g in enumerate(groups):
            draw_marker(img, cam, frame["ee"][g], group_color(i), style)
    elif name == "current_in_state":
        extra = np.concatenate([st["current"], st["residual"]])
    elif name == "ec2c":
        extra = st["ec2c"] if "ec2c" in st else st["q_des"] - st["q"]   # command–execution mismatch
    elif name == "binary":
        for i, g in enumerate(groups):
            on = frame["est"][g]["p_contact"] > binary_threshold
            draw_marker(img, cam, frame["ee"][g], group_color(i), style, filled=on)
    elif name == "svc_point":
        for i, g in enumerate(groups):
            e = frame["est"][g]
            if e["p_contact"] > 1e-3:
                draw_posterior(img, cam, e["map_point"], _fixed_cov(cam, e["map_point"], style.fixed_sigma_px),
                               e["p_contact"], e["force"], group_color(i), style)
    elif name == "svc_posterior":
        for i, g in enumerate(groups):
            e = frame["est"][g]
            if e["p_contact"] > 1e-3:
                cov = e["cov"] + e["cov_crlb"]   # particle spread + identifiability floor
                draw_posterior(img, cam, e["mean"], cov, e["p_contact"], e["force"], group_color(i), style)
    elif name == "oracle":
        for i, g in enumerate(groups):
            o = frame["gt"][g]
            if o["active"]:
                draw_posterior(img, cam, o["pos"], _fixed_cov(cam, o["pos"], style.fixed_sigma_px),
                               1.0, o["force"], group_color(i), style)
    else:
        raise KeyError(f"unknown condition {name}; choose from {CONDITIONS}")
    return img, extra
