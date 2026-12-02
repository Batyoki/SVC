"""Train a LIBERO policy on one contact source and evaluate it (LIBERO's own final evaluation) on another.

Used for the noise-matched test (novelty roadmap D1, svc/data/noise_matched.py): train on perfect contact drawn
through the current-based estimator's error model (`oracle_nm`), deploy on the live current overlay (`svc_point`).

    python -m svc.train_xsensor sweep=libero_nm sweep_index=0 deploy_condition=svc_point stage=data/xeval_stage

Reads the dataset and writes the run under <stage>/ (shared disk; data/policy_datasets_v2 is on the login node's
local NVMe). The training condition only selects the dataset; the live evaluation env draws `deploy_condition`.
Afterwards `svc.cross_eval ... stage=<stage>` can test the same weights on any other condition.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path

from omegaconf import OmegaConf

from svc.cross_eval import OVERLAY_CONDITIONS
from svc.train import backend_command, sweep_cell
from svc.utils.paths import DATA_DIR, git_hash


def main(argv: list[str]) -> None:
    args = OmegaConf.from_cli(argv)
    cell = sweep_cell(args.sweep, int(args.sweep_index))
    cell.update({k: args[k] for k in ("epochs", "n_eval", "num_procs") if k in args})
    deploy = str(args.deploy_condition)
    assert deploy in OVERLAY_CONDITIONS, deploy
    stage = str(Path(args.stage).resolve())
    cell["run_dir"] = cell["run_dir"].replace(str(DATA_DIR), stage, 1)
    cmd = backend_command(cell)
    cmd = [c.replace(f"folder={DATA_DIR}", f"folder={stage}", 1) for c in cmd]
    cmd = [f"SVC_CONDITION={deploy}" if c.startswith("SVC_CONDITION=") else c for c in cmd]
    folder = next(c.split("=", 1)[1] for c in cmd if c.startswith("folder="))
    assert Path(folder).is_dir(), f"dataset not found: {folder}"
    cell.update(git=git_hash(), deploy_condition=deploy)
    print(json.dumps(cell, indent=1))
    print(shlex.join(cmd), flush=True)
    if not args.get("dry_run", False):
        Path(cell["run_dir"]).mkdir(parents=True, exist_ok=True)
        subprocess.run(cmd, check=True, cwd=cell["run_dir"])


if __name__ == "__main__":
    main(sys.argv[1:])
