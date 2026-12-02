"""Paper figure: one contact moment rendered at high resolution under every image condition (GPU node, EGL).

MUJOCO_GL=egl python analysis/render_condition_figure.py vx300s leap_right

Uses the showcase episode (median localisation error, data/showcase/<robot>/index.json) and its first still,
with the same contact-aimed camera as scripts/make_showcase.py. Writes figures/conditions_<robot>/<cond>.png
(one tile per condition, no text, for slides) and figures/conditions_<robot>.png (labelled strip, for the paper).
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from svc.data.episode_store import read_episode
from svc.render.camera import PinholeCamera
from svc.render.conditions import render_condition
from svc.render.overlay import OverlayStyle
from svc.render.replay import rerender
from svc.robots.spec import load_robot_spec
from svc.sim.scenes import CameraSpec
from svc.utils.paths import BTP_ROOT, DATA_DIR

CONDS = ["plain", "markers", "binary", "svc_point", "svc_posterior", "oracle"]
LABELS = {"plain": "plain", "markers": "link markers", "binary": "binary contact", "svc_point": "SVC point",
          "svc_posterior": "SVC posterior", "oracle": "oracle (ground truth)"}
W, H = 960, 720


def main(robot: str) -> None:
    spec = load_robot_spec(robot)
    idx = json.loads((DATA_DIR / "showcase" / spec.name / "index.json").read_text())
    ep = idx["episodes"][0]
    k = int(ep["stills"][0])
    ef = next((DATA_DIR / "estimates" / spec.name / "test").rglob(f"{ep['episode']}.h5"))
    est, eattrs = read_episode(ef)
    arrays, attrs = read_episode(eattrs["source"])
    groups = attrs["groups"]
    cams = [CameraSpec(**c) for c in attrs["cameras"]]
    c0 = cams[0]
    # same framing as the showcase: median end-effector position over the shown window, probe camera direction
    lo, hi = ep.get("window", [0, len(arrays["q"])])
    ee = np.stack([arrays[f"ee/{g}/xpos"] for g in groups], 1).mean(1)[lo:hi]
    act = np.any([arrays[f"gt/{g}/active"][lo:hi].astype(bool) for g in groups], 0)
    target = np.median(ee[act] if act.any() else ee, 0)
    view = np.asarray(c0.pos, float) - np.asarray(c0.lookat, float)
    cam_spec = CameraSpec(name=c0.name, pos=(target + view / np.linalg.norm(view) * 0.40).tolist(),
                          lookat=target.tolist(), fovy=45.0, width=W, height=H)
    v = rerender(spec, arrays, attrs, [cam_spec], hz=1e6, window=(k, k + 1))[c0.name]
    cam = PinholeCamera(v["K"], v["T_cam_world"][0], W, H)
    keys = ["p_contact", "mean", "cov", "cov_crlb", "map_point", "force"]
    fr = dict(est={g: {x: est[f"{g}/{x}"][k] for x in keys} for g in groups},
              gt={g: dict(active=bool(arrays[f"gt/{g}/active"][k]), pos=arrays[f"gt/{g}/pos"][k],
                          force=arrays[f"gt/{g}/force"][k]) for g in groups},
              ee={g: arrays[f"ee/{g}/xpos"][k] for g in groups}, state={})
    s = W / 256
    style = OverlayStyle(min_sigma_px=2.0 * s, fixed_sigma_px=6.0 * s, marker_px=int(4 * s))
    out = BTP_ROOT / "figures" / f"conditions_{spec.name}"
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for c in CONDS:
        img, _ = render_condition(c, v["rgb"][0], cam, fr, style)
        cv2.imwrite(str(out / f"{c}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        t = img.copy()
        cv2.rectangle(t, (0, 0), (W, 64), (20, 20, 24), -1)
        cv2.putText(t, LABELS[c], (20, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(t)
    grid = np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:], 1)], 0)
    cv2.imwrite(str(BTP_ROOT / "figures" / f"conditions_{spec.name}.png"),
                cv2.cvtColor(cv2.resize(grid, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR))
    p = {g: round(float(fr["est"][g]["p_contact"]), 2) for g in groups}
    print(spec.name, ep["episode"], "step", k, "P(contact)", p, "gt", {g: fr["gt"][g]["active"] for g in groups})


if __name__ == "__main__":
    for r in sys.argv[1:]:
        main(r)
