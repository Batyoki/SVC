"""Overlay job: render every policy-input condition for logged episodes (needs a GL context: EGL on GPU nodes).

MUJOCO_GL=egl python scripts/render_overlays.py robot=vx300s n_episodes=1
Writes <data_root>/overlays/<robot>/<episode>_<camera>.mp4 (conditions side by side) and a PNG contact sheet.
"""

from pathlib import Path

import cv2
import hydra
import numpy as np

from svc.data.episode_store import read_episode
from svc.render.camera import PinholeCamera
from svc.render.conditions import render_condition
from svc.render.replay import rerender
from svc.robots.spec import load_robot_spec
from svc.utils.config import overlay_style


def frame_at(arrays, est, groups, k):
    def g_est(g):
        return {key: est[f"{g}/{key}"][k] for key in ["p_contact", "mean", "cov", "cov_crlb", "map_point", "force"]}
    return dict(
        est={g: g_est(g) for g in groups},
        gt={g: dict(active=bool(arrays[f"gt/{g}/active"][k]), pos=arrays[f"gt/{g}/pos"][k],
                    force=arrays[f"gt/{g}/force"][k]) for g in groups},
        ee={g: arrays[f"ee/{g}/xpos"][k] for g in groups},
        state=dict(current=arrays["current"][k], residual=est["residual"][k], q_des=arrays["q_des"][k], q=arrays["q"][k]),
    )


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg):
    spec = load_robot_spec(cfg.robot)
    style = overlay_style(cfg.overlay.style)
    conds = list(cfg.overlay.conditions)
    files = sorted(Path(cfg.est_dir).rglob("ep_*.h5"))[cfg.episode_offset: cfg.episode_offset + cfg.n_episodes]
    out = Path(cfg.data_root) / "overlays" / spec.name
    out.mkdir(parents=True, exist_ok=True)
    for ef in files:
        est, eattrs = read_episode(ef)
        arrays, attrs = read_episode(eattrs["source"])
        groups = attrs["groups"]
        cams = {k.split("/")[1] for k in arrays if k.startswith("cameras/")}
        if cfg.overlay.camera in cams:
            c = f"cameras/{cfg.overlay.camera}"
            views = {cfg.overlay.camera: dict(rgb=arrays[f"{c}/rgb"], step=arrays[f"{c}/step"],
                                              K=arrays[f"{c}/K"], T_cam_world=arrays[f"{c}/T_cam_world"])}
        else:
            views = {cfg.overlay.camera: rerender(spec, arrays, attrs)[cfg.overlay.camera]}
        for name, v in views.items():
            H, W = v["rgb"].shape[1:3]
            vid = cv2.VideoWriter(str(out / f"{ef.stem}_{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                  float(cfg.task.camera_hz), (W * len(conds), H))
            sheet = []
            for t, k in enumerate(v["step"]):
                cam = PinholeCamera(v["K"], v["T_cam_world"][t], W, H)
                fr = frame_at(arrays, est, groups, k)
                tiles = []
                for cn in conds:
                    img, _ = render_condition(cn, v["rgb"][t], cam, fr, style)
                    cv2.putText(img, cn, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
                    tiles.append(img)
                row = np.concatenate(tiles, axis=1)
                vid.write(cv2.cvtColor(row, cv2.COLOR_RGB2BGR))
                if any(fr["gt"][g]["active"] for g in groups) and len(sheet) < 6 and t % 3 == 0:
                    sheet.append(row)
            vid.release()
            if sheet:
                cv2.imwrite(str(out / f"{ef.stem}_{name}.png"), cv2.cvtColor(np.concatenate(sheet, 0), cv2.COLOR_RGB2BGR))
            print(out / f"{ef.stem}_{name}.mp4", flush=True)


if __name__ == "__main__":
    main()
