"""Calibrate the residual noise per joint from contact-free steps of logged episodes: σ while the joint moves
and σ inside the stiction band (|q̇| < ε), with the estimator's own observer filter and friction ID.

python scripts/calibrate_sigma.py robot=vx300s   (writes data/calib/<robot>.yaml)
"""

from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf

from svc.data.episode_store import read_episode
from svc.estimator.offline import residuals_only
from svc.estimator.dynamics import NominalDynamics
from svc.estimator.svc_estimator import calibrate_sigma_split
from svc.robots.spec import load_robot_spec
from svc.utils.config import estimator_config


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg):
    spec = load_robot_spec(cfg.robot)
    ecfg = estimator_config(cfg.estimator)
    files = sorted(Path(cfg.probe_dir).glob("ep_*.h5"))[: cfg.n_episodes]
    free, free_qd = [], []
    for f in files:
        arrays, attrs = read_episode(f, keys=["q", "qd", "current", "tau_ext"])
        quiet = np.all(np.abs(arrays["tau_ext"]) < 1e-9, axis=1)
        r = residuals_only(spec, arrays, attrs, ecfg, free=quiet)
        quiet[: int(1.0 / attrs["dt"])] = False   # observer start-up and friction-ID warm-up
        free.append(r[quiet]), free_qd.append(arrays["qd"][quiet])
    free, free_qd = np.concatenate(free), np.concatenate(free_qd)
    s_move, s_still = calibrate_sigma_split(free, free_qd, NominalDynamics(spec).vel_eps)
    Path(cfg.calib_file).parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create({"sigma_r": s_move.tolist(), "sigma_r_still": s_still.tolist(),
                                     "n_steps": int(len(free)), "episodes": [f.name for f in files],
                                     "filter_tau": ecfg.filter_tau, "friction_id": ecfg.friction_id}),
                   cfg.calib_file)
    for name, a, b in zip(spec.reduced_joints, s_move, s_still):
        print(f"{name:>24} moving {a:.4f}  still {b:.4f}")
    print("->", cfg.calib_file)


if __name__ == "__main__":
    main()
