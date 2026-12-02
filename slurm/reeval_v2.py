"""Generator for slurm/cpu_pack.sbatch: re-evaluate every finished RL run with the deterministic-reset env
(svc/rl/eval_v2.py), 25 episodes per command, resumable. Also the from-scratch evaluation (--scratch) of the same runs.

    python slurm/reeval_v2.py pending | status
    sbatch slurm/cpu_pack.sbatch slurm/reeval_v2.py         (repeat until status says all done)
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
N, CHUNK = 150, 25
PY = "python"
RUNS = sorted(p.parent for root in ("data/rl", "data/rl_tasks/weight_sort") for p in (ROOT / root).glob("*/*/eval.json"))


def _have(run: Path, tag: str) -> set:
    f = run / f"{tag}.jsonl"
    if not f.exists():
        return set()
    return {json.loads(l)["seed"] for l in f.read_text().splitlines() if l.strip()}


def pending() -> list[str]:
    cmds = []
    for run in RUNS:
        if not (run / "args.json").exists():
            continue
        for tag, flag in (("eval_v2", ""), ("eval_v2_scratch", " --scratch")):
            if (run / f"{tag}.json").exists():
                continue
            have = _have(run, tag)
            for off in range(0, N, CHUNK):
                if any(10_000 + s not in have for s in range(off, off + CHUNK)):
                    cmds.append(f"{PY} -m svc.rl.eval_v2 {run.relative_to(ROOT)} --n {N} --offset {off} --count {CHUNK} "
                                f"--chunk {CHUNK} --workers 1{flag}")
    return cmds


def status() -> None:
    for run in RUNS:
        print(f"{str(run.relative_to(ROOT)):70s} v2 {len(_have(run, 'eval_v2')):3d}/{N}  scratch {len(_have(run, 'eval_v2_scratch')):3d}/{N}")
    print("pending commands:", len(pending()))


if __name__ == "__main__":
    if sys.argv[1:] == ["pending"]:
        print("\n".join(pending()))
    elif sys.argv[1:] == ["status"]:
        status()
    else:
        raise SystemExit(__doc__)
