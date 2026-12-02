"""Force-channel ablation over every evaluated grasp run with a force channel (svc/rl/ablate_force.py).

python slurm/ablate_gen.py pending   # commands still to run (read by slurm/cpu_pack.sbatch, 36 at a time)
python slurm/ablate_gen.py status

Each command evaluates episodes until its time budget, appending to <run>/ablate_force.jsonl, so back-to-back
10-minute CPU jobs finish the set:  for i in $(seq 8); do sbatch --dependency=singleton -J svc-ablate \
    slurm/cpu_pack.sbatch slurm/ablate_gen.py; done
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
N = 150
ROBOTS = ("vx300s", "ur5e_leap", "vx300s_leap")
OBS = ("svc", "svc_basic", "oracle", "current")


def runs():
    for robot in ROBOTS:
        for ev in sorted((ROOT / "data" / "rl" / robot).glob("*/eval.json")):
            a = json.loads((ev.parent / "args.json").read_text())
            if a["task"] == "grasp" and a["obs"] in OBS:
                f = ev.parent / "ablate_force.jsonl"
                done = len([l for l in f.read_text().splitlines() if l.strip()]) if f.exists() else 0
                yield ev.parent, done


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "status"
    rs = list(runs())
    if what == "pending":
        for d, done in rs:
            if done < N:   # cpu_pack kills at its own budget; stop starting episodes 60 s before
                print(f"python -m svc.rl.ablate_force {d.relative_to(ROOT)} --n {N} --budget 420")
    else:
        print(f"{sum(d >= N for _, d in rs)}/{len(rs)} runs done, {sum(d for _, d in rs)}/{N * len(rs)} episodes")


if __name__ == "__main__":
    main()
