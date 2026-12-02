"""Final-output media only: a few representative episodes per robot as HD video + stills (GPU node, EGL).

MUJOCO_GL=egl python scripts/make_showcase.py robot=vx300s task=probe_vx300s est_dir=data/estimates/vx300s

Episodes are picked by localisation error, closest to the median of all scored episodes (+ `showcase_extra`
quantiles), so the media show typical behaviour, not the best case; the pick and its metrics go in
index.json. Per episode:
  <ep>.mp4  1920x1080 H.264 (CRF 18): main view with the SVC posterior | oracle view, P(contact) and
            localisation-error traces, residual torques
  <ep>_k<step>.png  1280x720 stills of the main view at up to 3 contact moments
Nothing else is written; the probe logs keep everything needed to re-render.
"""

import json
from pathlib import Path

import cv2
import hydra
import imageio.v2 as imageio
import numpy as np

from svc.data.episode_store import read_episode
from svc.render.camera import PinholeCamera
from svc.render.conditions import render_condition
from svc.render.overlay import OverlayStyle, group_color
from svc.render.replay import rerender
from svc.robots.spec import load_robot_spec
from svc.sim.scenes import CameraSpec

W, H = 1920, 1080
MAIN = (1280, 720)
SIDE = (640, 360)
BG = (18, 18, 22)
FG = (230, 230, 235)
MUTED = (140, 140, 150)


def pick_episodes(files, quantiles):
    scored = []
    for f in files:
        _, a = read_episode(f, keys=[])
        errs = [m["err_map_mm"] for m in a["metrics"].values() if isinstance(m, dict) and m.get("n_contact_steps", 0)
                and m.get("err_map_mm") is not None]
        if errs:
            scored.append((float(np.mean(errs)), f, a["metrics"]))
    scored.sort(key=lambda x: x[0])
    errs = np.array([s[0] for s in scored])
    picks = []
    for q in quantiles:
        j = int(np.argmin(np.abs(errs - np.quantile(errs, q))))
        if scored[j] not in picks:
            picks.append(scored[j])
    return picks, errs


def frame_at(arrays, est, groups, k):
    keys = ["p_contact", "mean", "cov", "cov_crlb", "map_point", "force"]
    return dict(est={g: {x: est[f"{g}/{x}"][k] for x in keys} for g in groups},
                gt={g: dict(active=bool(arrays[f"gt/{g}/active"][k]), pos=arrays[f"gt/{g}/pos"][k],
                            force=arrays[f"gt/{g}/force"][k]) for g in groups},
                ee={g: arrays[f"ee/{g}/xpos"][k] for g in groups},
                state=dict(current=arrays["current"][k], residual=est["residual"][k], q_des=arrays["q"][k],
                           q=arrays["q"][k]))


def text(img, s, xy, scale=0.7, color=FG, thick=1):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def trace_panel(size, series, t_now, t_max, title, y_max, colors, labels, unit):
    """Line plot of each series up to t_now; series: list of (T,) arrays (nan = gap)."""
    w, h = size
    img = np.full((h, w, 3), BG, np.uint8)
    x0, y0, x1, y1 = 56, 34, w - 12, h - 26
    text(img, title, (12, 22), 0.6)
    for frac in (0, 0.5, 1):
        y = int(y1 - frac * (y1 - y0))
        cv2.line(img, (x0, y), (x1, y), (45, 45, 52), 1)
        text(img, f"{frac * y_max:g}", (8, y + 5), 0.45, MUTED)
    text(img, unit, (x1 - 60, y1 + 20), 0.45, MUTED)
    for s, c, lab, i in zip(series, colors, labels, range(len(series))):
        n = min(t_now + 1, len(s))
        xs = x0 + (np.arange(n) / max(t_max - 1, 1)) * (x1 - x0)
        ys = y1 - np.clip(s[:n] / y_max, 0, 1) * (y1 - y0)
        ok = ~np.isnan(ys)
        for seg in np.split(np.arange(n), np.flatnonzero(np.diff(ok.astype(int)) != 0) + 1):
            seg = seg[ok[seg]]
            if len(seg) > 1:
                cv2.polylines(img, [np.stack([xs[seg], ys[seg]], 1).astype(np.int32)], False, c, 2, cv2.LINE_AA)
        text(img, lab, (x0 + 8 + i * (x1 - x0 - 8) // len(series), y0 + 16), 0.45, c)
    return img


def compose(main, side, panels, header):
    canvas = np.full((H, W, 3), BG, np.uint8)
    canvas[:MAIN[1], :MAIN[0]] = main
    canvas[:SIDE[1], MAIN[0]:] = side
    y = SIDE[1]
    for p in panels:
        canvas[y:y + p.shape[0], MAIN[0]:MAIN[0] + p.shape[1]] = p
        y += p.shape[0]
    canvas[MAIN[1]:, :MAIN[0]] = header
    return canvas


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg):
    spec = load_robot_spec(cfg.robot)
    files = sorted(Path(cfg.est_dir).rglob("ep_*.h5"))
    quantiles = [0.5] + list(cfg.get("showcase_extra", []))
    picks, all_errs = pick_episodes(files, quantiles)
    out = Path(cfg.data_root) / "showcase" / spec.name
    out.mkdir(parents=True, exist_ok=True)
    scale = MAIN[0] / 256
    style = OverlayStyle(min_sigma_px=2.0 * scale, fixed_sigma_px=6.0 * scale, marker_px=int(4 * scale))
    index = dict(robot=spec.name, n_scored=len(all_errs), median_err_mm=float(np.median(all_errs)),
                 episodes=[])
    for err, ef, metrics in picks:
        est, eattrs = read_episode(ef)
        arrays, attrs = read_episode(eattrs["source"])
        groups = attrs["groups"]
        cams = [CameraSpec(**c) for c in attrs["cameras"]]
        main_c = next(c for c in cams if c.name == cfg.overlay.camera)
        other_c = next((c for c in cams if c.name != main_c.name), main_c)
        # a probe episode touches several targets far apart, so one fixed camera cannot frame them all: show the
        # longest stretch where a contact is both real and detected (±pad), with the camera aimed at the
        # median end-effector position over it, seen from the probe camera's direction at a fixed distance
        act = np.zeros(len(arrays["q"]), bool)
        det = np.zeros(len(arrays["q"]), bool)
        for g in groups:
            a_g = arrays[f"gt/{g}/active"].astype(bool)
            act |= a_g
            det |= a_g & (est[f"{g}/p_contact"] > 0.5)
        seg = max(np.split(np.arange(len(det)), np.flatnonzero(np.diff(det.astype(int))) + 1),
                  key=lambda s: len(s) if det[s[0]] else -1)
        pad = int(float(cfg.get("showcase_pad_s", 1.5)) / attrs["dt"])
        window = (max(0, int(seg[0]) - pad), min(len(det), int(seg[-1]) + 1 + pad))
        in_win = np.zeros(len(det), bool)
        in_win[window[0]:window[1]] = True
        ee = np.stack([arrays[f"ee/{g}/xpos"] for g in groups], 1).mean(1)
        sel = act & in_win
        target = np.median(ee[sel] if sel.any() else ee[in_win], 0)
        view = np.asarray(main_c.pos, float) - np.asarray(main_c.lookat, float)
        dist = float(cfg.get("showcase_distance", 0.45))
        main_c = CameraSpec(name=main_c.name, pos=(target + view / np.linalg.norm(view) * dist).tolist(),
                            lookat=target.tolist(), fovy=float(cfg.get("showcase_fovy", 45.0)),
                            width=MAIN[0], height=MAIN[1])
        other_c = CameraSpec(**{**vars(other_c), "width": SIDE[0], "height": SIDE[1]})
        hz = 30.0
        views = rerender(spec, arrays, attrs, [main_c] if other_c.name == main_c.name else [main_c, other_c], hz,
                         window=window)
        mv, sv = views[main_c.name], views[other_c.name]
        steps = mv["step"]
        T = len(steps)
        # traces over all episode steps, sampled at the video frames
        p_c = [est[f"{g}/p_contact"][steps] for g in groups]
        loc = []
        for g in groups:
            act = arrays[f"gt/{g}/active"][steps].astype(bool)
            e = np.linalg.norm(est[f"{g}/map_point"][steps] - arrays[f"gt/{g}/pos"][steps], axis=1) * 1e3
            loc.append(np.where(act & (est[f"{g}/p_contact"][steps] > 0.5), e, np.nan))
        res = np.abs(est["residual"][steps])
        colors = [group_color(i) for i in range(len(groups))]
        writer = imageio.get_writer(out / f"{ef.stem}.mp4", fps=hz, codec="libx264", quality=None, macro_block_size=8,
                                    pixelformat="yuv420p", ffmpeg_params=["-crf", "18", "-preset", "slow"])
        stills, last_still = [], -10 ** 9
        for t, k in enumerate(steps):
            fr = frame_at(arrays, est, groups, int(k))
            cam = PinholeCamera(mv["K"], mv["T_cam_world"][t], *MAIN)
            img, _ = render_condition("svc_posterior", mv["rgb"][t], cam, fr, style)
            text(img, "SVC posterior (current + joint state only)", (20, 40), 1.0, (255, 255, 255), 2)
            scam = PinholeCamera(sv["K"], sv["T_cam_world"][t], *SIDE)
            simg, _ = render_condition("oracle", sv["rgb"][t], scam, fr, OverlayStyle(
                min_sigma_px=2.0 * SIDE[0] / 256, fixed_sigma_px=6.0 * SIDE[0] / 256, marker_px=int(4 * SIDE[0] / 256)))
            text(simg, "ground truth (simulator)", (14, 30), 0.7, (255, 255, 255), 2)
            pan1 = trace_panel((640, 360), p_c, t, T, "P(contact)", 1.0, colors, groups, "")
            pan2 = trace_panel((640, 360), loc, t, T, "localisation error (detected contacts)", 80.0, colors,
                               groups, "mm")
            header = np.full((H - MAIN[1], MAIN[0], 3), BG, np.uint8)
            text(header, f"{spec.name}  |  {ef.stem}  |  t = {k * attrs['dt']:.2f} s", (20, 40), 0.8)
            text(header, "residual |tau_ext| per joint [N m]", (20, 80), 0.6, MUTED)
            n = res.shape[1]
            bw = (MAIN[0] - 40) // n
            ymax = max(float(np.percentile(res, 99)), 1e-3)
            for j in range(n):
                hgt = int(min(res[t, j] / ymax, 1) * 230)
                cv2.rectangle(header, (20 + j * bw + 6, 330 - hgt), (20 + (j + 1) * bw - 6, 330), (90, 160, 230), -1)
                text(header, spec.reduced_joints[j][:12], (20 + j * bw + 6, 352), 0.45, MUTED)
            writer.append_data(compose(img, simg, [pan1, pan2], header))
            if (any(fr["gt"][g]["active"] and fr["est"][g]["p_contact"] > 0.5 for g in groups)
                    and len(stills) < 3 and t - last_still > hz):
                cv2.imwrite(str(out / f"{ef.stem}_k{int(k):05d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                stills.append(int(k))
                last_still = t
        writer.close()
        index["episodes"].append(dict(episode=ef.stem, mean_err_map_mm=err, stills=stills, window=list(window),
                                      metrics={g: {x: metrics[g].get(x) for x in ("f1", "err_map_mm", "coverage_90")}
                                               for g in groups}))
        print(out / f"{ef.stem}.mp4", f"err {err:.1f} mm (median of {len(all_errs)}: {np.median(all_errs):.1f})",
              flush=True)
    (out / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
