"""Synced videos of one pick-and-place episode (scripts/pick_place_demo.py), written to <out_dir>/:

  camera_main.mp4    1280x720  main view with the estimated-contact overlay (SVC posterior)
  camera_close.mp4   1280x720  close-up following the gripper, same overlay
  graph_grip.mp4     1280x720  grip force per jaw: estimated (gripper current) vs true
  graph_motor.mp4    1280x720  motor torque from current (shoulder, elbow, wrist)
  graph_ext.mp4      1280x720  external joint torque: estimated vs true
  graph_load.mp4     1280x720  software F/T: vertical load at the gripper in grams, estimated vs true
  readout.mp4        1280x720  object, phase, time, live weight and grip numbers
  combined.mp4       1920x1080 all of the above in one layout

All at 30 fps with the same frame count (svc/render/synced.py), so any subset can be recombined in an editor.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from svc.data.episode_store import read_episode
from svc.render.camera import PinholeCamera, mujoco_camera
from svc.render.conditions import render_condition
from svc.render.overlay import OverlayStyle, group_color
from svc.render.synced import BG, INK, MUTED, TRUE_C, Graph, VideoSet, font, rgb, smooth, write_readme
from svc.robots.spec import load_robot_spec
from svc.sim.pick_place import G, PHASES
from svc.sim.scenes import CameraSpec, Obstacle, build_scene, lookat_quat

W, H, FPS = 1920, 1080, 30
MAIN, SIDE = (1280, 720), (640, 360)
HD = (1280, 720)                   # size of every separate stream
EST_C = "#3987e5"
ARM_C = ["#3987e5", "#d95926", "#199e70"]
# per robot: name on screen, three arm joints to plot (first two also in the external-torque graph), main camera
PROFILES = {
    "vx300s": dict(label="ViperX 300 s", arm=["shoulder", "elbow", "wrist_angle"],
                   main=([0.92, -0.62, 0.74], [0.24, 0.0, 0.11])),
    "vx300s_leap": dict(label="ViperX 300 s + LEAP hand", arm=["shoulder", "elbow", "wrist_angle"],
                        main=([1.0, -0.78, 0.78], [0.3, 0.0, 0.18])),
    "ur5e_leap": dict(label="UR5e + LEAP hand", arm=["shoulder_lift_joint", "elbow_joint", "wrist_1_joint"],
                      main=([1.42, -1.0, 0.98], [0.42, 0.02, 0.24])),
}
FINGERS = ["index", "middle", "ring", "thumb"]
FINGER_MCP = {"index": "if_mcp", "middle": "mf_mcp", "ring": "rf_mcp", "thumb": "th_mcp"}
CLOSE_OFFSET, CLOSE_LOOK = np.array([0.23, 0.0, 0.11]), np.array([0.0, 0.0, -0.03])
SMOOTH_S = 0.05      # display low-pass of the noisy estimated traces [s]
STREAMS = {"camera_main": "main view, estimated contact overlay (one colour per jaw / finger)",
           "camera_close": "close-up following the gripper or hand, same overlay",
           "graph_grip": "grip force: per jaw from the gripper current, or per finger (SVC estimator: force at the "
                         "estimated contact point, from motor current); estimated (solid) vs true (dashed)",
           "graph_motor": "arm motor torque from current (three arm joints)",
           "graph_ext": "external joint torque: estimated vs true (two arm joints)",
           "graph_load": "software F/T: vertical load at the gripper / palm [g], estimated vs true",
           "graph_finger_motor": "hand only: finger knuckle (MCP) motor torque from current",
           "readout": "object, phase, time, live weight and grip numbers",
           "combined": "camera views and the four main graphs in one 1920x1080 layout"}
_rgb, _smooth, _font = rgb, smooth, font


def _hex(c) -> str:
    return "#%02x%02x%02x" % tuple(int(v) for v in c)


def _scene(spec, attrs):
    obstacles = [Obstacle(**t["obstacle"]) for t in attrs["targets"]]
    close = CameraSpec("close", [0.5, 0, 0.3], [0.3, 0, 0.1], 48.0, *SIDE)
    main = CameraSpec("main", *PROFILES[spec.name]["main"], 42.0, *MAIN)
    mspec, _ = build_scene(spec, obstacles, [main, close], True, attrs["cfg"]["timestep"])
    mspec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                      rgb1=[0.50, 0.52, 0.55], rgb2=[0.45, 0.47, 0.50], width=512, height=512)
    mat = mspec.add_material(name="grid", texrepeat=[120, 120])
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    mspec.geom("floor").material = "grid"
    model = mspec.compile()
    g = model.vis.global_
    g.offwidth, g.offheight = max(g.offwidth, MAIN[0]), max(g.offheight, MAIN[1])
    model.vis.quality.offsamples = 8
    model.vis.headlight.ambient[:] = 0.35
    model.vis.headlight.diffuse[:] = 0.5
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    model.geom_rgba[floor] = [1, 1, 1, 1]
    model.geom_rgba[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obstacle_1_geom")] = [0.16, 0.36, 0.62, 1]  # tray
    model.geom_size[floor, :2] = 6.0          # past the horizon of the main view
    return model


def make_video(raw: Path, est_path: Path, out_dir: Path, preview: list[float] | None = None,
               only: set[str] | None = None) -> Path:
    """Write the synced streams of one episode to out_dir (see module doc). preview: only save combined frames at
    these times [s] as PNGs (layout check). only: subset of stream names to write."""
    arrays, attrs = read_episode(raw)
    est, _ = read_episode(est_path)
    spec = load_robot_spec(attrs["robot"])
    groups, dt = attrs["groups"], attrs["dt"]
    prof = PROFILES[spec.name]
    hand = "thumb" in groups
    J = {n: spec.reduced_joints.index(n) for n in prof["arm"]}
    JOINT_C = dict(zip(prof["arm"], ARM_C))
    pretty = lambda n: n.replace("_joint", "").replace("_", " ")
    every = max(1, int(round(1.0 / (FPS * dt))))
    steps = np.arange(0, len(arrays["q"]), every)
    t = steps * dt
    ns = max(1, int(round(SMOOTH_S / dt)))
    phase = arrays["phase"]
    kt = np.asarray(spec.current.kt, float)

    # --- signals (full rate, then sampled at the video frames)
    if hand:     # per finger: force from that finger's own 4 motor currents vs. the true contact force on it
        grip_true = _smooth(np.stack([np.linalg.norm(arrays[f"gt/{f}/force"], axis=1) for f in FINGERS], 1), ns)
        grip_est = _smooth(np.stack([np.linalg.norm(est[f"{f}/force"], axis=1) * (est[f"{f}/p_contact"] > 0.5)
                                     for f in FINGERS], 1), ns)     # force at the estimated contact point
    else:        # pad contacts chatter: same display filter
        grip_true = _smooth(np.abs(arrays["tau_ext"][:, -1]) / 2, ns)
        grip_est = _smooth(np.abs(est["residual"][:, -1]) / 2, ns)
    tau_motor = _smooth(arrays["current"] * kt, ns)
    ext_est = _smooth(est["residual"], ns)
    load_true = -1e3 * arrays["wrench_true"][:, 2] / G
    load_est = -1e3 * _smooth(est["wrench_tared"][:, 2], ns) / G
    weigh = np.flatnonzero(phase == PHASES.index("weigh"))
    tare = np.flatnonzero(phase == PHASES.index("tare"))
    mass_true = 1e3 * attrs["obj_mass"]
    mass_est = float(np.mean(-1e3 * est["wrench_tared"][weigh, 2] / G))
    held = (np.any([arrays[f"gt/{f}/active"] for f in FINGERS], 0) if hand else
            arrays["gt/left_jaw/active"] & arrays["gt/right_jaw/active"])
    in_hand = held & (arrays["obj_pos"][:, 2] > 0.01 + arrays["obj_pos"][0, 2])

    def span(idx):
        return (idx[0] * dt, idx[-1] * dt)

    lift_idx = np.flatnonzero(in_hand)
    bands_hand = [(*span(lift_idx), "object in hand", "#3987e5")] if len(lift_idx) else []
    hi = max(np.percentile(grip_true, 98.5), np.percentile(grip_est, 99.5)) * 1.25   # brief impact spikes clip
    if hand:
        g_grip = Graph("graph_grip", t, "Finger force from motor current", "N", (0, max(hi, 1.0)),
                       bands_hand, HD)
        for i, f in enumerate(FINGERS):
            c = _hex(group_color(groups.index(f)))
            g_grip.line(grip_est[steps, i], c, f)
            g_grip.line(grip_true[steps, i], c, true=True)
        g_grip.legend_only(TRUE_C, "true", true=True)
    else:
        g_grip = Graph("graph_grip", t, "Grip force per jaw", "N", (0, max(hi, 1.0)), bands_hand, HD)
        g_grip.line(grip_est[steps], "#d95926", "estimated (gripper current)")
        g_grip.line(grip_true[steps], TRUE_C, "true", true=True)
    tm = tau_motor[:, list(J.values())]
    g_motor = Graph("graph_motor", t, "Motor torque from current", "N·m", (tm.min() - 0.3, tm.max() + 0.5),
                    bands_hand, HD)
    for n, j in J.items():
        g_motor.line(tau_motor[steps, j], JOINT_C[n], pretty(n))
    a0, a1 = prof["arm"][:2]
    ee = ext_est[:, [J[a0], J[a1]]]
    et = arrays["tau_ext"][:, [J[a0], J[a1]]]
    lo = min(np.percentile(ee, 0.5), np.percentile(et, 0.5))           # brief impact spikes clip
    hi = max(np.percentile(ee, 99.5), np.percentile(et, 99.5))
    pad = 0.15 * (hi - lo + 0.2)
    g_ext = Graph("graph_ext", t, "External torque: estimated vs true", "N·m", (lo - pad, hi + pad), bands_hand, HD)
    for n in (a0, a1):
        g_ext.line(ext_est[steps, J[n]], JOINT_C[n], f"{pretty(n)} (estimated)")
        g_ext.line(arrays["tau_ext"][steps, J[n]], JOINT_C[n], true=True)
    g_ext.legend_only(TRUE_C, "true", true=True)
    ymax = max(mass_true * 1.9, 250)
    lo_load = min(-0.45 * ymax, np.percentile(load_est, 1) * 1.1)
    g_load = Graph("graph_load", t, f"Software F/T: load at the {'hand' if hand else 'gripper'}", "grams",
                   (lo_load, max(ymax, np.percentile(load_est, 99) * 1.1)),
                   [(*span(tare), "tare", "#c98500"), (*span(weigh), "weigh", "#c98500")], HD)
    g_load.line(load_est[steps], EST_C, "estimated (current only)")
    g_load.line(load_true[steps], TRUE_C, "true", true=True)
    g_load.hline(mass_true, "#c98500", f"true mass {mass_true:.0f} g")
    graphs = [g_grip, g_motor, g_ext, g_load]
    if hand:     # extra stream (not in the combined layout): the finger knuckle motors, from current
        fm = tau_motor[:, [spec.reduced_joints.index(FINGER_MCP[f]) for f in FINGERS]]
        g_fm = Graph("graph_finger_motor", t, "Finger knuckle (MCP) motor torque from current", "N·m",
                     (fm.min() - 0.05, fm.max() + 0.1), bands_hand, HD)
        for i, f in enumerate(FINGERS):
            g_fm.line(fm[steps, i], _hex(group_color(groups.index(f))), f)
        graphs.append(g_fm)
    for g in graphs:
        g.finish()
    slots = {"graph_grip": (1280, 360), "graph_motor": (0, 720), "graph_ext": (640, 720), "graph_load": (1280, 720)}

    # --- cameras
    model = _scene(spec, attrs)
    data = mujoco.MjData(model)
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "close")
    pinch = _smooth(arrays["pinch_pos"], int(round(0.3 / dt)))
    style_main = OverlayStyle(min_sigma_px=10.0, fixed_sigma_px=12.0, marker_px=8, arrow_max_frac=0.10)
    style_close = OverlayStyle(min_sigma_px=16.0, fixed_sigma_px=20.0, marker_px=12, arrow_max_frac=0.18)
    f_big, f_mid, f_small = _font(30, True), _font(22), _font(17)
    f_r1, f_r2, f_r3 = _font(52, True), _font(40), _font(30)
    out_dir = Path(out_dir)
    shots = {int(np.argmin(np.abs(steps * dt - s))) for s in preview or []}
    vs = None if preview else VideoSet(out_dir, FPS, only)
    r_main, r_close = mujoco.Renderer(model, *MAIN[::-1]), mujoco.Renderer(model, *HD[::-1])
    for r in (r_main, r_close):       # software GL (Mesa llvmpipe) draws shadow maps with acne stripes
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
    keys = ["p_contact", "mean", "cov", "cov_crlb", "map_point", "force"]
    for i, k in enumerate(steps):
        if preview and i not in shots:
            continue
        data.qpos[:] = arrays["qpos"][k]
        model.cam_pos[cid] = pinch[k] + CLOSE_OFFSET
        model.cam_quat[cid] = lookat_quat(model.cam_pos[cid], pinch[k] + CLOSE_LOOK)
        mujoco.mj_forward(model, data)
        frame = dict(est={g: {x: est[f"{g}/{x}"][k] for x in keys} for g in groups},
                     gt={g: dict(active=bool(arrays[f"gt/{g}/active"][k]), pos=arrays[f"gt/{g}/pos"][k],
                                 force=arrays[f"gt/{g}/force"][k]) for g in groups},
                     ee={g: arrays[f"ee/{g}/xpos"][k] for g in groups}, state={})
        views = []
        for r, name, size, style in ((r_main, "main", MAIN, style_main), (r_close, "close", HD, style_close)):
            r.update_scene(data, camera=name)
            cam = mujoco_camera(model, data, name, *size)
            img, _ = render_condition("svc_posterior", r.render(), PinholeCamera(cam.K, cam.T_cam_world, *size),
                                      frame, style)
            views.append(img)
        gimg = {g.name: g.frame(i) for g in graphs}

        done, mid = k >= weigh[-1], k >= weigh[0]
        wtxt = (f"weight from motor current: {mass_est:.0f} g" if done else
                f"weighing ... {np.mean(-1e3 * est['wrench_tared'][weigh[0]:k + 1, 2] / G):.0f} g" if mid else
                "weight from motor current: --")
        wcol = _rgb("#c98500") if done else INK
        gtxt = (f"finger force: {grip_est[k].sum():.1f} N total  (true {grip_true[k].sum():.1f} N)" if hand else
                f"grip force: {grip_est[k]:.1f} N per jaw  (true {grip_true[k]:.1f} N)")

        # readout stream: the numbers alone, large
        if vs is None or vs.wants("readout"):
            ro = Image.new("RGB", HD, _rgb(BG))
            d = ImageDraw.Draw(ro)
            d.text((60, 60), attrs["obj_label"], font=f_r1, fill=INK)
            d.text((60, 140), f"true mass {mass_true:.0f} g", font=f_r3, fill=MUTED)
            d.text((60, 230), f"phase: {PHASES[phase[k]]}", font=f_r2, fill=INK)
            d.text((60, 290), f"t = {k * dt:5.2f} s", font=f_r3, fill=MUTED)
            d.text((60, 420), wtxt, font=f_r2, fill=wcol)
            d.text((60, 490), gtxt, font=f_r3, fill=INK)
            d.text((60, 640), f"{prof['label']}  ·  no F/T or tactile sensor  ·  everything from motor current",
                   font=_font(24), fill=MUTED)
            if vs:
                vs.write("readout", np.asarray(ro))

        # combined layout (as before)
        canvas = np.empty((H, W, 3), np.uint8)
        canvas[:] = _rgb(BG)
        canvas[:MAIN[1], :MAIN[0]] = views[0]
        canvas[:SIDE[1], MAIN[0]:] = cv2.resize(views[1], SIDE, interpolation=cv2.INTER_AREA)
        for name, (x, y) in slots.items():
            canvas[y:y + 360, x:x + 640] = cv2.resize(gimg[name], (640, 360), interpolation=cv2.INTER_AREA)
        pil = Image.fromarray(canvas)
        d = ImageDraw.Draw(pil)
        d.rectangle([0, 0, 900, 112], fill=(20, 20, 23))
        d.text((22, 14), f"{attrs['obj_label']}  ·  true mass {mass_true:.0f} g", font=f_big, fill=INK)
        d.text((22, 60), f"phase: {PHASES[phase[k]]}    t = {k * dt:5.2f} s    {prof['label']}, no F/T or tactile sensor",
               font=f_small, fill=MUTED)
        d.text((22, 84), "overlay: estimated contact (" + ("one colour per finger" if hand else
                                                           "red: left jaw, blue: right jaw") + ")", font=f_small, fill=MUTED)
        d.rectangle([0, MAIN[1] - 108, 760, MAIN[1]], fill=(20, 20, 23))
        d.text((22, MAIN[1] - 98), wtxt, font=f_big, fill=wcol)
        d.text((22, MAIN[1] - 50), gtxt, font=f_mid, fill=INK)
        d.rectangle([MAIN[0], 0, MAIN[0] + 250, 34], fill=(20, 20, 23))
        d.text((MAIN[0] + 10, 6), f"close-up (follows {'hand' if hand else 'gripper'})", font=f_small, fill=MUTED)
        if preview:
            out_dir.parent.mkdir(parents=True, exist_ok=True)
            pil.save(out_dir.parent / f"{out_dir.name}_t{k * dt:05.2f}.png")
            continue
        vs.write("combined", np.asarray(pil))
        vs.write("camera_main", views[0])
        vs.write("camera_close", views[1])
        for name, img in gimg.items():
            vs.write(name, img)
    r_main.close(), r_close.close()
    if vs:
        counts = vs.close()
        write_readme(out_dir, f"{attrs['obj_label']} ({mass_true:.0f} g), {prof['label']} pick-and-place",
                     {k: v for k, v in STREAMS.items() if k in counts}, len(steps), FPS)
    print(out_dir, f"{len(steps)} frames, mass est {mass_est:.0f} g (true {mass_true:.0f})", flush=True)
    return out_dir / "combined.mp4"


def concat_videos(videos: list[Path], out: Path) -> Path:
    """Join per-object videos (same size and rate) into one file, re-encoded at the same quality."""
    writer = imageio.get_writer(out, fps=FPS, codec="libx264", quality=None, macro_block_size=8,
                                pixelformat="yuv420p", ffmpeg_params=["-crf", "18", "-preset", "slow"])
    for v in videos:
        with imageio.get_reader(v) as r:
            for f in r:
                writer.append_data(f)
    writer.close()
    print(out, flush=True)
    return out
