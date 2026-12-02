"""LIBERO harness (runs in the svc-libero env): replay official demos with SVC logging, then write one
copy of the demo HDF5 per policy-input condition with only the images (or the state) changed.

    python -m svc.data.libero_replay log    --suite libero_object --out data/libero_logs
    python -m svc.data.libero_replay calib  --suite libero_object --logs data/libero_logs
    python -m svc.data.libero_replay estimate --suite libero_object --logs data/libero_logs --out data/libero_estimates
    python -m svc.data.libero_replay render --suite libero_object --logs data/libero_logs \
                                            --estimates data/libero_estimates --condition svc_posterior

Demos are replayed by actions from their recorded initial state. Each log records whether the replay still
succeeds and its max position error against the recorded states (velocities are too noisy at contact to
compare); failed replays are excluded from every condition alike.
LIBERO's renderer returns images upside down; images are stored exactly as LIBERO stores them, and the
overlay is drawn on the flipped view and flipped back so it matches what the policy sees.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np

from omegaconf import OmegaConf

from svc.data.episode_store import read_episode, write_episode
from svc.data.robosuite_adapter import RobosuiteLogger, nominal_from_env
from svc.estimator.offline import residuals_only, run_estimator, score
from svc.estimator.svc_estimator import EstimatorConfig, SVCEstimator, calibrate_sigma_split
from svc.utils.paths import BTP_ROOT, git_hash
from svc.render.camera import PinholeCamera, mujoco_camera
from svc.render.conditions import render_condition
from svc.render.overlay import OverlayStyle
from svc.robots.spec import load_robot_spec

CAMERAS = {"agentview_rgb": "agentview", "eye_in_hand_rgb": "robot0_eye_in_hand"}


def osc_mismatch(rs) -> np.ndarray:
    """Command-to-execution mismatch for the ec2c condition. LIBERO's Panda runs operational-space control,
    so there is no joint target: use the controller's end-effector goal error (position, axis-angle)."""
    from robosuite.utils.control_utils import orientation_error
    c = rs.robots[0].controller
    return np.concatenate([c.goal_pos - c.ee_pos, orientation_error(c.goal_ori, c.ee_ori_mat)])


def _libero():
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    return benchmark, get_libero_path, OffScreenRenderEnv


def log_suite(suite: str, out: Path, max_demos: int | None = None, decimation: int = 1, img: int = 128,
              tasks: list[int] | None = None) -> None:
    benchmark, get_libero_path, OffScreenRenderEnv = _libero()
    spec = load_robot_spec("panda_libero")
    bench = benchmark.get_benchmark_dict()[suite]()
    for t in (tasks if tasks is not None else range(bench.n_tasks)):
        task = bench.get_task(t)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        demo_file = os.path.join(get_libero_path("datasets"), bench.get_task_demonstration(t))
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=img, camera_widths=img)
        with h5py.File(demo_file, "r") as f:
            demos = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[1]))[:max_demos]
            for d in demos:
                path = out / suite / f"task{t:02d}_{d}.h5"
                if path.exists():
                    continue
                states, actions = f[f"data/{d}/states"][()], f[f"data/{d}/actions"][()]
                env.reset()
                env.set_init_state(states[0])
                rs = env.env
                logger = RobosuiteLogger(rs, spec, np.random.default_rng(t * 1000 + int(d.split("_")[1])), decimation)
                logger.log.append(logger.read())   # step 0 = recorded initial state
                model, data = rs.sim.model._model, rs.sim.data._data
                cam_log = {k: {"K": None, "T_cam_world": [], "step": []} for k in CAMERAS}
                state_err, ec2c = [], []
                for a_i, a in enumerate(actions):
                    env.step(a)
                    for key, cname in CAMERAS.items():
                        cam = mujoco_camera(model, data, cname, img, img)
                        cam_log[key]["K"] = cam.K
                        cam_log[key]["T_cam_world"].append(cam.T_cam_world)
                        cam_log[key]["step"].append(len(logger.log) - 1)
                    ec2c.append(osc_mismatch(rs))
                    if a_i + 1 < len(states):
                        # flattened state is [time, qpos, qvel]: compare positions only
                        state_err.append(float(np.abs(rs.sim.get_state().flatten()[1:1 + model.nq]
                                                      - states[a_i + 1][1:1 + model.nq]).max()))
                success = bool(rs._check_success())
                logger.close()
                arrays = logger.arrays()
                arrays["cameras"] = {k: {kk: np.array(vv) for kk, vv in v.items()} for k, v in cam_log.items()}
                arrays["ec2c"] = np.array(ec2c)          # one row per camera frame (policy step)
                write_episode(path, arrays, dict(suite=suite, task=t, demo=d, demo_file=demo_file, dt=logger.dt,
                                                 groups=logger.groups, max_state_err=max(state_err or [0.0]),
                                                 replay_success=success,
                                                 language=task.language))
                print(path, f"success={success} max qpos err {max(state_err or [0.0]):.4f} steps={len(logger.log)}", flush=True)
        env.close()


# LIBERO: 500 Hz physics, 20 Hz policy. The residual runs every physics step; localisation once per policy step,
# so offline estimates (training data) and the online estimator used at evaluation are the same computation.
PHYSICS_PER_ACTION = 25


def libero_estimator_config(calib_file: Path, decimation: int = 1, **overrides) -> EstimatorConfig:
    """σ from the calibration file; detection settings from configs/estimator/panda_libero.yaml (tuned on
    held-out demos by tune mode), then explicit overrides."""
    c = OmegaConf.load(calib_file)
    tuned = BTP_ROOT / "configs" / "estimator" / "panda_libero.yaml"
    d = {k: v for k, v in OmegaConf.to_container(OmegaConf.load(tuned)).items() if k in EstimatorConfig.__annotations__
         and not k.startswith("sigma_r")} if tuned.exists() else {}
    d.update(sigma_r=[float(x) for x in c.sigma_r],
             sigma_r_still=[float(x) for x in c.sigma_r_still] if "sigma_r_still" in c else None,
             pf_every=PHYSICS_PER_ACTION // decimation)
    d.update(overrides)
    return EstimatorConfig(**d)


def _nominal_env(suite: str, t: int):
    """Camera-free env for task t (runs without GL); only its compiled model is used, as the nominal model."""
    benchmark, get_libero_path, _ = _libero()
    from libero.libero.envs.env_wrapper import ControlEnv
    task = benchmark.get_benchmark_dict()[suite]().get_task(t)
    env = ControlEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
                     has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    env.reset()
    return env


def _task_logs(logs: Path, suite: str, t: int) -> list[Path]:
    return sorted((logs / suite).glob(f"task{t:02d}_demo_*.h5"), key=lambda p: int(p.stem.split("_")[-1]))


def calibrate_suite(suite: str, logs: Path, calib_file: Path, demos_per_task: int = 3) -> None:
    """σ_r from contact-free steps of the first demos of every task (GT contact mask from the log)."""
    spec = load_robot_spec("panda_libero")
    benchmark, _, _ = _libero()
    free, free_qd, eps = [], [], None
    for t in range(benchmark.get_benchmark_dict()[suite]().n_tasks):
        files = _task_logs(logs, suite, t)[:demos_per_task]
        if not files:
            continue
        env = _nominal_env(suite, t)
        for f in files:
            arrays, attrs = read_episode(f, keys=["q", "qd", "current", "tau_ext"])
            dyn = nominal_from_env(spec, env.env)
            eps = dyn.vel_eps
            quiet = np.all(np.abs(arrays["tau_ext"]) < 1e-9, axis=1)
            r = residuals_only(spec, arrays, attrs, EstimatorConfig(), dynamics=dyn, free=quiet)
            quiet[: int(1.0 / attrs["dt"])] = False
            free.append(r[quiet]), free_qd.append(arrays["qd"][quiet])
        env.close()
    free, free_qd = np.concatenate(free), np.concatenate(free_qd)
    s_move, s_still = calibrate_sigma_split(free, free_qd, eps)
    calib_file.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create({"sigma_r": s_move.tolist(), "sigma_r_still": s_still.tolist(),
                                     "n_steps": int(len(free)), "suite": suite,
                                     "demos_per_task": demos_per_task}), calib_file)
    print({j: (round(a, 3), round(b, 3)) for j, a, b in zip(spec.reduced_joints, s_move, s_still)}, "->",
          calib_file, flush=True)


def estimate_suite(suite: str, logs: Path, out: Path, calib_file: Path, tasks: list[int] | None = None,
                   max_demos: int | None = None, demos: tuple[int, int] | None = None, vision: dict | None = None,
                   **overrides) -> None:
    """Run the SVC estimator on every replay log (or demos [a, b) of each task) and store its outputs +
    metrics (input to `render`). `vision`: VisionConfig fields for the camera free-space prior
    (svc/vision/free_space.py), with LIBERO's cameras (agentview, robot0_eye_in_hand) seeing the logged full
    scene state; one camera frame per policy step."""
    spec = load_robot_spec("panda_libero")
    cfg = libero_estimator_config(calib_file, **overrides)
    benchmark, _, _ = _libero()
    for t in (tasks if tasks is not None else range(benchmark.get_benchmark_dict()[suite]().n_tasks)):
        files = _task_logs(logs, suite, t)[:max_demos]
        if demos is not None:
            files = [f for f in files if demos[0] <= int(f.stem.split("_")[-1]) < demos[1]]
        files = [f for f in files if not (out / suite / f.name).exists()]
        if not files:
            continue
        env = _nominal_env(suite, t)
        prior = None
        if vision is not None:
            from svc.vision.free_space import FreeSpacePrior, VisionConfig, robot_geom_mask
            v = dict(dict(cameras=["agentview", "robot0_eye_in_hand"], every=PHYSICS_PER_ACTION), **vision)
            vcfg = VisionConfig(**dict(v, cameras=tuple(v["cameras"])))
            model = env.env.sim.model._model
            prior = FreeSpacePrior(model, robot_geom_mask(model, ("robot0_", "gripper0_", "mount0_")), vcfg)
        for f in files:
            arrays, attrs = read_episode(f, keys=["q", "qd", "current", "tau_ext", "gt"] + (["qpos"] if prior else []))
            est = SVCEstimator(spec, cfg, attrs["dt"], dynamics=nominal_from_env(spec, env.env))
            res = run_estimator(spec, arrays, attrs, cfg, est, vision=prior)
            m = score(res, arrays, est.surfaces)
            write_episode(out / suite / f.name, res, dict(source=str(f), git=git_hash(), estimator=vars(cfg),
                                                          vision=vars(prior.cfg) if prior else None, metrics=m))
            print(f.name, {g: (m[g].get("f1"), m[g].get("err_map_mm")) for g in est.surfaces}, flush=True)
        env.close()


def render_condition_dataset(suite: str, logs: Path, estimates: Path, condition: str, out: Path,
                             max_state_err: float = 0.25, style: OverlayStyle | None = None) -> None:
    """Copy each task's demo HDF5 and redraw its camera streams (or append state) for one condition."""
    benchmark, get_libero_path, _ = _libero()
    bench = benchmark.get_benchmark_dict()[suite]()
    for t in range(bench.n_tasks):
        src = os.path.join(get_libero_path("datasets"), bench.get_task_demonstration(t))
        dst = out / suite / condition / bench.get_task_demonstration(t)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(src, "r") as fi, h5py.File(dst, "w") as fo:
            for k, v in fi.attrs.items():
                fo.attrs[k] = v
            fi.copy("data", fo)
            for d in list(fo["data"].keys()):
                log_path = logs / suite / f"task{t:02d}_{d}.h5"
                arrays, attrs = read_episode(log_path)
                if not attrs["replay_success"] or attrs["max_state_err"] > max_state_err:
                    del fo[f"data/{d}"]          # failed or diverged replay: excluded for every condition alike
                    continue
                est, _ = read_episode(estimates / suite / log_path.name)
                extras = []
                for key in CAMERAS:
                    imgs = fo[f"data/{d}/obs/{key}"][()]
                    K, Ts, steps = (arrays[f"cameras/{key}/{x}"] for x in ("K", "T_cam_world", "step"))
                    new = np.empty_like(imgs)
                    for i, (im, T, k) in enumerate(zip(imgs, Ts, steps)):
                        cam = PinholeCamera(K, T, im.shape[1], im.shape[0])
                        frame = _frame(arrays, est, attrs["groups"], int(k))
                        frame["state"]["ec2c"] = arrays["ec2c"][i]
                        drawn, extra = render_condition(condition, im[::-1].copy(), cam, frame, style)
                        new[i] = drawn[::-1]
                        if key == "agentview_rgb":
                            extras.append(extra)
                    fo[f"data/{d}/obs/{key}"][...] = new
                if extras and len(extras[0]):
                    fo.create_dataset(f"data/{d}/obs/svc_state", data=np.array(extras, dtype=np.float32))
        print(dst, flush=True)


def _frame(arrays, est, groups, k):
    keys = ["p_contact", "mean", "cov", "cov_crlb", "map_point", "force"]
    return dict(est={g: {x: est[f"{g}/{x}"][k] for x in keys} for g in groups},
                gt={g: dict(active=bool(arrays[f"gt/{g}/active"][k]), pos=arrays[f"gt/{g}/pos"][k],
                            force=arrays[f"gt/{g}/force"][k]) for g in groups},
                ee={g: arrays[f"ee/{g}/xpos"][k] for g in groups},
                state=dict(current=arrays["current"][k], residual=est["residual"][k],
                           q_des=arrays["q"][k], q=arrays["q"][k]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["log", "calib", "estimate", "render"])
    ap.add_argument("--calib", default=None, help="σ_r file (default data/calib/panda_libero_<suite>.yaml)")
    ap.add_argument("--demos", type=int, nargs=2, default=None, help="estimate demos [a, b) of each task")
    ap.add_argument("--arrow-max-frac", type=float, default=None, help="cap force arrows to this image-width fraction")
    ap.add_argument("--set", nargs="*", default=[], help="EstimatorConfig overrides, e.g. detect_threshold=32")
    ap.add_argument("--suite", default="libero_object")
    ap.add_argument("--out", default="data/libero_logs")
    ap.add_argument("--logs", default="data/libero_logs")
    ap.add_argument("--estimates", default="data/libero_estimates")
    ap.add_argument("--condition", default="plain")
    ap.add_argument("--max-demos", type=int, default=None)
    ap.add_argument("--tasks", type=int, nargs="*", default=None, help="task indices (default: all)")
    ap.add_argument("--decimation", type=int, default=1, help="log every k-th physics step (sim runs at 500 Hz)")
    ap.add_argument("--vision", default=None, help='estimate with the camera prior, VisionConfig fields as JSON, '
                    'e.g. \'{"support_gain": 30}\' (cameras default to agentview + robot0_eye_in_hand)')
    a = ap.parse_args()
    calib = Path(a.calib or f"data/calib/panda_libero_{a.suite}.yaml")
    if a.mode == "log":
        log_suite(a.suite, Path(a.out), a.max_demos, a.decimation, tasks=a.tasks)
    elif a.mode == "calib":
        calibrate_suite(a.suite, Path(a.logs), calib)
    elif a.mode == "estimate":
        overrides = {k: float(v) for k, v in (x.split("=") for x in a.set)}
        estimate_suite(a.suite, Path(a.logs), Path(a.out if a.out != "data/libero_logs" else a.estimates), calib,
                       a.tasks, a.max_demos, tuple(a.demos) if a.demos else None,
                       vision=json.loads(a.vision) if a.vision else None, **overrides)
    else:
        render_condition_dataset(a.suite, Path(a.logs), Path(a.estimates), a.condition,
                                 Path(a.out if a.out != "data/libero_logs" else "data/policy_datasets"),
                                 style=OverlayStyle(arrow_max_frac=a.arrow_max_frac))


if __name__ == "__main__":
    main()
