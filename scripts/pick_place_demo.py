"""Pick-and-place demo of sensorless force/torque sensing (svc/sim/pick_place.py) on the ViperX 300 s with its
gripper (default) or an arm carrying a LEAP hand (--robot ur5e_leap | vx300s_leap).

    python scripts/pick_place_demo.py sim     [--robot R] [--objects ...] [--seeds 0 1 2 3]  # simulate, log servos
    python scripts/pick_place_demo.py calib   [--robot R]                    # σ calibration episodes + data/calib/R.yaml
    python scripts/pick_place_demo.py est     [--robot R] [--objects ...] [--seeds ...]      # SVC estimator + software F/T
    python scripts/pick_place_demo.py summary [--robot R]                    # table + figure over all episodes
    MUJOCO_GL=egl python scripts/pick_place_demo.py video [--robot R] [--objects ...] [--concat]  # synced videos

Run everything: bash outputs/cmds/pick_place.sh (gripper), bash outputs/cmds/pick_place_leap.sh (hands).
Outputs (ROOT = data/pick_place for vx300s, data/pick_place_<robot> otherwise): ROOT/{raw,est}/<object>_s<seed>.h5,
figures/pick_place[_<robot>].json, figures/fig_pick_place[_<robot>].{pdf,png},
data/showcase/pick_place[_<robot>]/<object>/{camera_*,graph_*,readout,combined}.mp4 (separate synced streams, see
svc/render/pick_place_video.py) + all_objects.mp4.

Software F/T: the estimator's external-torque residual (from motor current) through the arm Jacobian gives the
wrench at the gripper centre (svc/estimator/wrench.py). Like a real F/T sensor it is tared once per grasp: the
reading with the empty gripper above the object, in the carry configuration, is subtracted. The object's weight is
read in the air above the tray. Both readings average whole periods of a slow ±1.5 cm vertical dither: at rest,
joint stiction carries an unknown share of a static load (up to ±250 g here), moving up and down cancels it; the grip force is the gripper joint's residual (both jaws, one motor).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from svc.data.episode_store import read_episode, write_episode
from svc.estimator.dynamics import NominalDynamics
from svc.estimator.offline import run_estimator, score
from svc.estimator.svc_estimator import SVCEstimator
from svc.estimator.wrench import site_wrench
from svc.robots.spec import load_robot_spec
from svc.sim.pick_place import G, HAND_OBJECTS, OBJECTS, PHASES, config_for, is_hand, run_pick_place
from svc.utils.config import estimator_config
from svc.utils.paths import BTP_ROOT, git_hash

ROBOT = "vx300s"
ROOT = BTP_ROOT / "data" / "pick_place"
GRIPPER_OBJECTS = ["foam_cube", "tennis_ball", "wood_block", "soda_can", "steel_weight"]
CALIB_SEEDS = range(900, 906)          # σ calibration episodes (contact-free phases), never evaluated


def set_robot(robot: str) -> None:
    global ROBOT, ROOT
    ROBOT = robot
    ROOT = BTP_ROOT / "data" / ("pick_place" if robot == "vx300s" else f"pick_place_{robot}")


def suffix() -> str:
    return "" if ROBOT == "vx300s" else f"_{ROBOT}"


def default_objects() -> list[str]:
    return list(HAND_OBJECTS) if is_hand(load_robot_spec(ROBOT)) else GRIPPER_OBJECTS


def _path(kind: str, obj: str, seed: int) -> Path:
    return ROOT / kind / f"{obj}_s{seed}.h5"


def simulate(objects, seeds, force=False) -> None:
    spec = load_robot_spec(ROBOT)
    for obj in objects:
        for s in seeds:
            p = _path("raw", obj, s)
            if p.exists() and not force:
                continue
            arrays, attrs = run_pick_place(spec, config_for(ROBOT, obj), seed=1000 + s)
            write_episode(p, arrays, attrs)
            print(p.name, f"placed={attrs['placed']} max z {attrs['lifted_max_z']:.3f}", flush=True)


def calibrate() -> None:
    """σ per joint (moving / still) from the contact-free steps of separate calibration episodes, one object each,
    as scripts/calibrate_sigma.py does for probe episodes. Writes data/calib/<robot>.yaml."""
    from omegaconf import OmegaConf as OC
    from svc.estimator.offline import residuals_only
    from svc.estimator.svc_estimator import calibrate_sigma_split
    spec = load_robot_spec(ROBOT)
    objs = default_objects()
    ecfg = estimator_config(OmegaConf.load(BTP_ROOT / "configs" / "estimator" / f"{ROBOT}.yaml"))
    free, free_qd = [], []
    for i, seed in enumerate(CALIB_SEEDS):
        p = ROOT / "calib" / f"ep_{seed}.h5"
        if not p.exists():
            arrays, attrs = run_pick_place(spec, config_for(ROBOT, objs[i % len(objs)]), seed=seed)
            write_episode(p, arrays, attrs)
        arrays, attrs = read_episode(p, keys=["q", "qd", "current", "tau_ext"])
        quiet = np.all(np.abs(arrays["tau_ext"]) < 1e-9, axis=1)
        r = residuals_only(spec, arrays, attrs, ecfg, free=quiet)
        # contact-free *and* 0.3 s away from any contact: the filtered residual takes that long to decay after a
        # release (the probe episodes calibrate_sigma.py uses have few releases; a pick-and-place has one per episode)
        w = int(0.3 / attrs["dt"])
        quiet = np.convolve((~quiet).astype(float), np.ones(2 * w + 1), mode="same") == 0
        quiet[: int(1.0 / attrs["dt"])] = False   # observer start-up and friction-ID warm-up
        free.append(r[quiet]), free_qd.append(arrays["qd"][quiet])
    free, free_qd = np.concatenate(free), np.concatenate(free_qd)
    s_move, s_still = calibrate_sigma_split(free, free_qd, NominalDynamics(spec).vel_eps)
    out = BTP_ROOT / "data" / "calib" / f"{ROBOT}.yaml"
    OC.save(OC.create({"sigma_r": s_move.tolist(), "sigma_r_still": s_still.tolist(), "n_steps": int(len(free)),
                       "episodes": [f"{ROOT.name}/calib/ep_{s}.h5" for s in CALIB_SEEDS],
                       "filter_tau": ecfg.filter_tau, "friction_id": ecfg.friction_id}), out)
    for name, a, b in zip(spec.reduced_joints, s_move, s_still):
        print(f"{name:>20s} σ_move {a:.4f}  σ_still {b:.4f}")
    print("wrote", out)


def phase_window(phase: np.ndarray, name: str) -> np.ndarray:
    """Steps of one phase; for tare/weigh these are whole dither periods (friction and inertia average out)."""
    return np.flatnonzero(phase == PHASES.index(name))


def estimate(objects, seeds, force=False) -> None:
    spec = load_robot_spec(ROBOT)
    ecfg = estimator_config(OmegaConf.load(BTP_ROOT / "configs" / "estimator" / f"{ROBOT}.yaml"),
                            str(BTP_ROOT / "data" / "calib" / f"{ROBOT}.yaml"))
    hand = is_hand(spec)
    dyn = NominalDynamics(spec)
    for obj in objects:
        for s in seeds:
            src, dst = _path("raw", obj, s), _path("est", obj, s)
            if (dst.exists() and not force) or not src.exists():
                continue
            arrays, attrs = read_episode(src)
            est = SVCEstimator(spec, ecfg, attrs["dt"])
            out = run_estimator(spec, arrays, attrs, ecfg, est)
            m = score(out, arrays, est.surfaces, dt=attrs["dt"])
            W = site_wrench(dyn, arrays["q"], out["residual"])
            out["wrench"] = W
            out["wrench_tared"] = W - W[phase_window(arrays["phase"], "tare")].mean(0)
            if hand:          # per-finger force from that finger's own 4 motor currents (see finger_forces)
                out["finger_force"] = finger_forces(dyn, spec, arrays["q"], out["residual"])
            write_episode(dst, out, dict(source=str(src), git=git_hash(), estimator=vars(ecfg), metrics=m))
            print(dst.name, {g: (round(m[g].get("f1") or 0, 3), m[g].get("err_map_mm")) for g in est.surfaces},
                  flush=True)


def located_finger_forces(est: dict) -> np.ndarray:
    """(T, 4) per-finger force magnitude from the SVC estimator: the force fitted at the finger's estimated contact
    point (0 while it reports no contact). Better than finger_forces' fingertip assumption in a power grasp, where
    the inner links carry the load; still blind to forces right at a knuckle axis (torque / ~0 lever)."""
    return np.stack([np.linalg.norm(est[f"{f}/force"], axis=1) * (est[f"{f}/p_contact"] > 0.5) for f in FINGERS], 1)


def refresh_fingers(objects, seeds) -> None:
    """Recompute the per-finger forces of finished estimates from their stored residual (after a change to
    finger_forces), without rerunning the estimator."""
    spec = load_robot_spec(ROBOT)
    dyn = NominalDynamics(spec)
    for obj in objects:
        for s in seeds:
            src, dst = _path("raw", obj, s), _path("est", obj, s)
            if not dst.exists():
                continue
            arrays, _ = read_episode(src, keys=["q"])
            out, attrs = read_episode(dst)
            out["finger_force"] = finger_forces(dyn, spec, arrays["q"], out["residual"])
            write_episode(dst, out, attrs)
            print("refreshed", dst.name, flush=True)


FINGERS = {"index": "if", "middle": "mf", "ring": "rf", "thumb": "th"}
FINGER_TIP = {"index": "if_ds", "middle": "mf_ds", "ring": "rf_ds", "thumb": "th_ds"}


def finger_forces(dyn: NominalDynamics, spec, q: np.ndarray, tau: np.ndarray, lam: float = 3e-4) -> np.ndarray:
    """(T, 4) force magnitude per finger (index, middle, ring, thumb): each finger's external joint torques
    (estimator residual on its 4 joints) mapped through that finger's 3x4 Jacobian at the middle of its distal link,
    F = (J Jᵀ + λI)⁻¹ J τ. A finger is its own little force sensor: its 4 motors see only what touches it.
    λ = 3e-4: a straight finger cannot feel force along itself; λ caps that direction's noise gain (1/(2√λ))."""
    import mujoco
    m, d = dyn.model, dyn.data
    red = spec.reduced_joints
    cols = {f: [red.index(j) for j in red if j.startswith(p + "_")] for f, p in FINGERS.items()}
    bodies = {f: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for f, b in FINGER_TIP.items()}
    out = np.zeros((len(q), len(FINGERS)))
    jp = np.zeros((3, m.nv))
    for k in range(len(q)):
        dyn.idx.set_state(d, q[k])
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        for i, f in enumerate(FINGERS):
            mujoco.mj_jacBody(m, d, jp, None, bodies[f])
            J = jp[:, dyn.idx.dofs[cols[f]]]
            out[k, i] = np.linalg.norm(np.linalg.solve(J @ J.T + lam * np.eye(3), J @ tau[k, cols[f]]))
    return out


def episode_summary(obj: str, seed: int) -> dict:
    arrays, attrs = read_episode(_path("raw", obj, seed), keys=["phase", "wrench_true", "tau_ext", "current", "gt"])
    hand = "thumb" in attrs["groups"]
    est, eattrs = read_episode(_path("est", obj, seed), keys=["wrench", "wrench_tared", "residual"] +
                               ([f"{f}/{k}" for f in FINGERS for k in ("force", "p_contact")] if hand else []))
    hold = phase_window(arrays["phase"], "weigh")
    m = eattrs["metrics"]
    if hand:     # summed finger force (index..thumb) while held vs. true contact force
        grip_true = sum(np.linalg.norm(arrays[f"gt/{f}/force"][hold], axis=1) for f in FINGERS)
        grip_est = located_finger_forces(est)[hold].sum(1)
    else:
        grip_true = np.abs(arrays["tau_ext"][hold, -1]) / 2
        grip_est = np.abs(est["residual"][hold, -1]) / 2
    return dict(obj=obj, seed=seed, label=attrs["obj_label"], mass_true_g=1e3 * attrs["obj_mass"],
                placed=attrs["placed"],
                mass_est_g=float(-1e3 * np.mean(est["wrench_tared"][hold, 2]) / G),
                mass_est_raw_g=float(-1e3 * np.mean(est["wrench"][hold, 2]) / G),
                mass_wrist_true_g=float(-1e3 * np.mean(arrays["wrench_true"][hold, 2]) / G),
                grip_true_N=float(np.median(grip_true)), grip_est_N=float(np.median(grip_est)),
                f1={g: m[g].get("f1") for g in attrs["groups"]},
                err_map_mm={g: m[g].get("err_map_mm") for g in attrs["groups"]},
                latency_ms={g: m[g].get("latency_ms") for g in attrs["groups"]})


def summary() -> None:
    rows = [episode_summary(p.stem.rsplit("_s", 1)[0], int(p.stem.rsplit("_s", 1)[1]))
            for p in sorted((ROOT / "est").glob("*.h5"))]
    order = default_objects()
    rows.sort(key=lambda r: (order.index(r["obj"]), r["seed"]))
    per_obj = {}
    grip_groups = list(FINGERS) if is_hand(load_robot_spec(ROBOT)) else ["left_jaw", "right_jaw"]
    for o in order:
        rs = [r for r in rows if r["obj"] == o]
        if not rs:
            continue
        e = np.array([r["mass_est_g"] for r in rs])
        per_obj[o] = dict(label=rs[0]["label"], n=len(rs), placed=sum(r["placed"] for r in rs),
                          mass_true_g=rs[0]["mass_true_g"], mass_est_mean_g=float(e.mean()),
                          mass_est_std_g=float(e.std()), mass_abs_err_g=float(np.abs(e - rs[0]["mass_true_g"]).mean()),
                          mass_est_raw_mean_g=float(np.mean([r["mass_est_raw_g"] for r in rs])),
                          grip_true_N=float(np.mean([r["grip_true_N"] for r in rs])),
                          grip_est_N=float(np.mean([r["grip_est_N"] for r in rs])),
                          jaw_f1=float(np.mean([np.mean([r["f1"][g] or 0 for g in grip_groups]) for r in rs])),
                          jaw_err_mm=float(np.nanmean([np.nanmean([r["err_map_mm"][g] or np.nan for g in grip_groups])
                                                       for r in rs])))
    res = dict(robot=ROBOT, episodes=rows, objects=per_obj)
    (BTP_ROOT / "figures" / f"pick_place{suffix()}.json").write_text(json.dumps(res, indent=1))
    print(f"{'object':>14} {'n':>2} {'placed':>6} {'true g':>7} {'est g':>13} {'raw g':>7} {'grip N true/est':>16} "
          f"{'jaw F1':>6} {'err mm':>6}")
    for o, r in per_obj.items():
        print(f"{r['label']:>14} {r['n']:>2} {r['placed']:>6} {r['mass_true_g']:7.0f} "
              f"{r['mass_est_mean_g']:7.0f} ± {r['mass_est_std_g']:3.0f} {r['mass_est_raw_mean_g']:7.0f} "
              f"{r['grip_true_N']:7.2f}/{r['grip_est_N']:5.2f} {r['jaw_f1']:9.3f} {r['jaw_err_mm']:6.1f}")
    import sys
    sys.path.insert(0, str(BTP_ROOT))
    from analysis.pick_place_figure import make_figure
    make_figure(res, ROOT, {o: median_seed(o) for o in per_obj}, suffix())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sim", "calib", "est", "fingers", "summary", "video"])
    ap.add_argument("--robot", default="vx300s", help="vx300s (gripper) | ur5e_leap | vx300s_leap")
    ap.add_argument("--objects", nargs="*", default=None, help="default: the robot's object set")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3])
    ap.add_argument("--force", action="store_true", help="sim/est: redo episodes that already exist")
    ap.add_argument("--seed", type=int, default=-1, help="video: episode of each object (-1: median weight error)")
    ap.add_argument("--concat", action="store_true", help="video: also join the videos into all_objects.mp4")
    a = ap.parse_args()
    set_robot(a.robot)
    a.objects = a.objects or default_objects()
    if a.mode == "calib":
        calibrate()
    elif a.mode == "fingers":
        refresh_fingers(a.objects, a.seeds)
    elif a.mode == "sim":
        simulate(a.objects, a.seeds, a.force)
    elif a.mode == "est":
        estimate(a.objects, a.seeds, a.force)
    elif a.mode == "summary":
        summary()
    else:
        from svc.render.pick_place_video import concat_videos, make_video
        out = BTP_ROOT / "data" / "showcase" / f"pick_place{suffix()}"
        videos = []
        for obj in a.objects:
            seed = a.seed if a.seed >= 0 else median_seed(obj)
            videos.append(make_video(_path("raw", obj, seed), _path("est", obj, seed), out / obj))
        if a.concat:
            concat_videos(videos, out / "all_objects.mp4")


def median_seed(obj: str) -> int:
    """The episode whose weight error is the median of the object's episodes: typical, not best case."""
    seeds = sorted(int(p.stem.rsplit("_s", 1)[1]) for p in (ROOT / "est").glob(f"{obj}_s*.h5"))
    err = [abs(episode_summary(obj, s)["mass_est_g"] - OBJECTS[obj].mass * 1e3) for s in seeds]
    return seeds[int(np.argsort(err)[(len(err) - 1) // 2])]


if __name__ == "__main__":
    main()
