"""Write one shell command per line for slurm/parallel.sbatch (one shard of episodes per line).

python slurm/make_cmds.py collect  vx300s probe_vx300s 200 [per_shard] [extra hydra overrides...]
python slurm/make_cmds.py estimate vx300s probe_vx300s 200 [per_shard] [extra hydra overrides...]
"""

import sys

mode, robot, task, n = sys.argv[1:5]
per = int(sys.argv[5]) if len(sys.argv) > 5 else 4
extra = " ".join(sys.argv[6:])
for k, off in enumerate(range(0, int(n), per)):
    if mode == "collect":
        print(f"python scripts/collect_probe.py robot={robot} task={task} n_episodes={per} episode_offset={off} "
              f"hydra.run.dir=outputs/hydra/collect_{robot}_{k} {extra}")
    elif mode == "estimate":
        print(f"python scripts/eval_estimator.py robot={robot} task={task} n_episodes={per} episode_offset={off} "
              f"est_dir=data/estimates/{robot}/shard_{k:03d} hydra.run.dir=outputs/hydra/est_{robot}_{k} {extra}")
    else:
        raise SystemExit(f"unknown mode {mode}")
