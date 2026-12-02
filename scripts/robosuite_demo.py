"""Sensorless contact estimation on a robosuite task (Panda, Lift): scripted grasp-and-lift, logged at the
physics rate, estimator run offline, scored against MuJoCo ground truth. The LIBERO path uses the same
adapter inside the svc-libero env.

python scripts/robosuite_demo.py [--episodes 2] [--out data/robosuite/lift]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import robosuite as suite

from svc.data.episode_store import write_episode
from svc.data.robosuite_adapter import RobosuiteLogger, nominal_from_env
from svc.estimator.offline import run_estimator, score
from svc.estimator.svc_estimator import EstimatorConfig, SVCEstimator, calibrate_sigma
from svc.robots.spec import load_robot_spec


def scripted_lift(env, obs, rng):
    """Above the cube -> down -> close -> lift, with OSC_POSE deltas (actions are 7-D: dpos, drot, grip)."""
    def go(target, grip, steps, gain=8.0):
        nonlocal obs
        for _ in range(steps):
            a = np.zeros(7)
            a[:3] = np.clip(gain * (target - obs["robot0_eef_pos"]), -1, 1)
            a[6] = grip
            obs, *_ = env.step(a)
    cube = obs["cube_pos"].copy()
    off = rng.uniform(-0.01, 0.01, 3) * [1, 1, 0]
    go(cube + [0, 0, 0.10] + off, -1, 30)
    go(cube + [0, 0, 0.00] + off, -1, 30)
    go(cube + [0, 0, 0.00] + off, 1, 15)
    go(cube + [0, 0, 0.15] + off, 1, 30)
    return obs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--out", default="data/robosuite/lift")
    args = ap.parse_args()
    spec = load_robot_spec("panda_robosuite")
    rng = np.random.default_rng(0)
    env = suite.make("Lift", robots="Panda", has_renderer=False, has_offscreen_renderer=False,
                     use_camera_obs=False, control_freq=20)
    for ep in range(args.episodes):
        obs = env.reset()
        logger = RobosuiteLogger(env, spec, rng, decimation=2)
        obs = scripted_lift(env, obs, rng)
        logger.close()
        arrays = logger.arrays()
        attrs = dict(robot=spec.name, dt=logger.dt, groups=logger.groups, lifted=bool(obs["cube_pos"][2] > 0.85))
        write_episode(Path(args.out) / f"ep_{ep:05d}.h5", arrays, attrs)

        # σ_r from this episode's contact-free steps (fine for a demo; use calibrate_sigma.py for studies)
        cfg = EstimatorConfig()
        est = SVCEstimator(spec, cfg, attrs["dt"], dynamics=nominal_from_env(spec, env))
        est.reset(arrays["q"][0], arrays["qd"][0])
        r = np.array([est.residual(q, qd, i) for q, qd, i in zip(arrays["q"], arrays["qd"], arrays["current"])])
        quiet = np.all(np.abs(arrays["tau_ext"]) < 1e-9, axis=1)
        quiet[:50] = False
        cfg.sigma_r = calibrate_sigma(r[quiet]).tolist()

        flat = {k: v for k, v in arrays.items() if not isinstance(v, dict)}
        for g in spec.groups:
            for k, v in arrays["gt"][g].items():
                flat[f"gt/{g}/{k}"] = v
        est = SVCEstimator(spec, cfg, attrs["dt"], dynamics=nominal_from_env(spec, env))
        out = run_estimator(spec, flat, attrs, cfg, est)
        m = score(out, flat, est.surfaces)
        print(f"episode {ep}: lifted={attrs['lifted']} steps={len(arrays['q'])}",
              json.dumps({g: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m[g].items()}
                          for g in spec.groups}), flush=True)


if __name__ == "__main__":
    main()
