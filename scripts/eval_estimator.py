"""Estimator job: run the sensorless estimator on logged episodes, save its outputs, report metrics.

python scripts/eval_estimator.py robot=vx300s n_episodes=10
python scripts/eval_estimator.py ... 'vision={cameras:[front,side,wrist],eps:0.05}'   # with the camera free-space prior
"""

import json
from pathlib import Path

import hydra
import numpy as np

from svc.data.episode_store import read_episode, write_episode
from svc.estimator.learned import LearnedLikelihood
from svc.estimator.offline import run_estimator, score
from svc.estimator.svc_estimator import SVCEstimator
from svc.robots.spec import load_robot_spec
from svc.utils.config import estimator_config
from svc.utils.paths import git_hash
from svc.vision.free_space import VisionConfig, episode_prior


def _mean_metrics(ms: list[dict]) -> dict:
    out = {}
    for k in ms[0]:
        if isinstance(ms[0][k], dict):
            out[k] = _mean_metrics([m[k] for m in ms if k in m])
        elif k == "latency_ms":        # per-onset list: pool, don't average
            out[k] = [x for m in ms for x in (m.get(k) or [])]
        else:
            vals = [m[k] for m in ms if m.get(k) is not None]
            out[k] = np.mean(vals, axis=0).tolist() if vals else None
    return out


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg):
    spec = load_robot_spec(cfg.robot)
    ecfg = estimator_config(cfg.estimator, cfg.calib_file)
    files = sorted(Path(cfg.probe_dir).glob("ep_*.h5"))[cfg.episode_offset: cfg.episode_offset + cfg.n_episodes]
    learned = LearnedLikelihood(cfg.learned_model) if ecfg.learned_weight > 0 else None
    if learned is not None:
        seen = {Path(p).resolve() for p in learned.meta.get("train_sources", []) + learned.meta.get("val_sources", [])}
        overlap = [f.name for f in files if f.resolve() in seen]
        if overlap:
            raise SystemExit(f"learned model was trained on {len(overlap)} of these episodes ({overlap[:3]}...); "
                             "evaluate on others with episode_offset")
    vcfg = None
    if cfg.get("vision"):
        v = dict(cfg.vision)
        vcfg = VisionConfig(**{k: tuple(x) if k == "cameras" else x for k, x in v.items()})
    metrics = []
    for f in files:
        done = Path(cfg.est_dir) / f.name
        if cfg.skip_existing and done.exists():
            try:                       # resumable shards (10-min CPU jobs): keep finished episodes
                metrics.append(read_episode(done, keys=[])[1]["metrics"])
                continue
            except Exception:
                pass                   # a job killed mid-write leaves a broken file: redo it
        arrays, attrs = read_episode(f, keys=["q", "qd", "current", "tau_ext", "gt"] + (["qpos"] if vcfg else []))
        est = SVCEstimator(spec, ecfg, attrs["dt"], learned=learned)
        vision = episode_prior(attrs, vcfg) if vcfg else None
        out = run_estimator(spec, arrays, attrs, ecfg, est, vision=vision)
        m = score(out, arrays, est.surfaces, dt=attrs["dt"])
        metrics.append(m)
        write_episode(Path(cfg.est_dir) / f.name, out, dict(source=str(f), git=git_hash(), estimator=vars(ecfg),
                                                            vision=vars(vcfg) if vcfg else None, metrics=m))
        print(f.name, json.dumps({g: {k: round(v, 3) for k, v in m[g].items() if isinstance(v, float)}
                                  for g in est.surfaces}), flush=True)
    summary = _mean_metrics(metrics)
    Path(cfg.est_dir).mkdir(parents=True, exist_ok=True)
    (Path(cfg.est_dir) / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
