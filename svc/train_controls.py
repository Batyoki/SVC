"""Train a LIBERO policy on an oracle control condition (svc/render/conditions_v2.py) and evaluate it live on the
same condition, through the v2 evaluation env.

    python -m svc.train_controls sweep=libero_controls sweep_index=0 stage=data/xeval_stage [deploy_condition=...]

Like svc/train_xsensor.py: the dataset and the run live under <stage>/ (shared disk); the only change to the backend
command is the trainer module (svc.libero_train_v2, which knows the control conditions). Afterwards
`python -m svc.cross_eval_v2 sweep=libero_controls sweep_index=0 test_condition=svc_point stage=data/xeval_stage`
tests the same weights on the current overlay.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path

from omegaconf import OmegaConf

from svc.cross_eval import OVERLAY_CONDITIONS
from svc.render.conditions_v2 import CONTROLS
from svc.train import backend_command, sweep_cell
from svc.utils.paths import DATA_DIR, git_hash


def main(argv: list[str]) -> None:
    args = OmegaConf.from_cli(argv)
    cell = sweep_cell(args.sweep, int(args.sweep_index))
    cell.update({k: args[k] for k in ("epochs", "n_eval", "num_procs") if k in args})
    deploy = str(args.get("deploy_condition", cell["condition"]))
    assert deploy in OVERLAY_CONDITIONS | set(CONTROLS), deploy
    stage = str(Path(args.stage).resolve())
    cell["run_dir"] = cell["run_dir"].replace(str(DATA_DIR), stage, 1)
    cmd = backend_command(cell)
    cmd = [c.replace(f"folder={DATA_DIR}", f"folder={stage}", 1) for c in cmd]
    cmd = [f"SVC_CONDITION={deploy}" if c.startswith("SVC_CONDITION=") else c for c in cmd]
    cmd = ["svc.libero_train_v2" if c == "svc.libero_train" else c for c in cmd]
    folder = next(c.split("=", 1)[1] for c in cmd if c.startswith("folder="))
    assert Path(folder).is_dir(), f"dataset not found: {folder} (render it with svc.data.render_controls)"
    cell.update(git=git_hash(), deploy_condition=deploy)
    print(json.dumps(cell, indent=1))
    print(shlex.join(cmd), flush=True)
    if not args.get("dry_run", False):
        Path(cell["run_dir"]).mkdir(parents=True, exist_ok=True)
        subprocess.run(cmd, check=True, cwd=cell["run_dir"])


if __name__ == "__main__":
    main(sys.argv[1:])
