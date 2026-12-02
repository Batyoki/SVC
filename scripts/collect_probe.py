"""Dataset job: simulate probe episodes and write one HDF5 per episode.

python scripts/collect_probe.py robot=vx300s task=probe_vx300s n_episodes=50 episode_offset=0
"""

import time
from pathlib import Path

import hydra

from svc.data.episode_store import write_episode
from svc.robots.spec import load_robot_spec
from svc.sim.probe import run_probe_episode
from svc.utils.config import probe_config
from svc.utils.paths import git_hash


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg):
    spec = load_robot_spec(cfg.robot)
    pcfg = probe_config(cfg.task)
    out = Path(cfg.probe_dir)
    for i in range(cfg.n_episodes):
        ep = cfg.episode_offset + i
        path = out / f"ep_{ep:05d}.h5"
        if path.exists():
            continue
        t = time.time()
        arrays, attrs = run_probe_episode(spec, pcfg, seed=cfg.seed * 1_000_003 + ep)
        attrs.update(git=git_hash(), episode=ep)
        write_episode(path, arrays, attrs)
        print(f"{path}  steps={len(arrays['q'])}  {time.time() - t:.1f}s", flush=True)


if __name__ == "__main__":
    main()
