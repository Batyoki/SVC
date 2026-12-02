"""svc.cross_eval for policies trained on the oracle control conditions (svc/render/conditions_v2.py), and for testing
any policy on one of those conditions: the trainer module is swapped to svc.libero_train_v2, which knows them.

    python -m svc.cross_eval_v2 sweep=libero_controls sweep_index=0 test_condition=svc_point stage=data/xeval_stage
    python -m svc.cross_eval_v2 sweep=libero_svc sweep_index=15 test_condition=oracle_fingers stage=data/xeval_stage
"""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path

from omegaconf import OmegaConf

from svc.cross_eval import OVERLAY_CONDITIONS, TRAIN_ONLY_CONDITIONS
from svc.render.conditions_v2 import CONTROLS
from svc.train import backend_command, eval_only_overrides, sweep_cell
from svc.utils.paths import DATA_DIR, git_hash

ALLOWED = OVERLAY_CONDITIONS | TRAIN_ONLY_CONDITIONS | set(CONTROLS)


def main(argv: list[str]) -> None:
    args = OmegaConf.from_cli(argv)
    cell = sweep_cell(args.sweep, int(args.sweep_index))
    cell.update({k: args[k] for k in ("epochs", "n_eval", "num_procs", "eval_epoch") if k in args})
    test = str(args.test_condition)
    assert cell["condition"] in ALLOWED and test in OVERLAY_CONDITIONS | set(CONTROLS), (cell["condition"], test)
    cell.update(git=git_hash(), test_condition=test)
    e = cell.get("eval_epoch", cell.get("epochs", 50))
    cmd = backend_command(cell)
    if args.get("stage"):
        stage = str(Path(args.stage).resolve())
        cell["run_dir"] = cell["run_dir"].replace(str(DATA_DIR), stage, 1)
        cmd = [c.replace(f"folder={DATA_DIR}", f"folder={stage}", 1) for c in cmd]
    cmd = [f"SVC_CONDITION={test}" if c.startswith("SVC_CONDITION=") else c for c in cmd]
    cmd = ["svc.libero_train_v2" if c == "svc.libero_train" else c for c in cmd]
    cmd = [c for c in cmd if not c.startswith(("train.n_epochs=", "hydra.run.dir="))]
    cmd += eval_only_overrides(cell)
    run_dir = Path(cell["run_dir"]) / (f"xeval_{test}" + ("" if e == cell.get("epochs", 50) else f"_ep{e}"))
    cmd += [f"hydra.run.dir={run_dir}"]
    print(json.dumps(dict(cell, xeval_dir=str(run_dir)), indent=1))
    print(shlex.join(cmd), flush=True)
    if not args.get("dry_run", False):
        run_dir.mkdir(parents=True, exist_ok=True)
        p = subprocess.Popen(cmd, cwd=run_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line)
            if "cannot load pretrained model" in line:
                p.kill()
                raise SystemExit(f"checkpoint failed to load, aborted: {line.strip()}")
        if p.wait() != 0:
            raise SystemExit(f"LIBERO exited with {p.returncode}")


if __name__ == "__main__":
    main(sys.argv[1:])
