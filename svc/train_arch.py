"""A second imitation architecture on the same rendered datasets (audit 2026-11-16 §4.3): LIBERO's other policies
(bc_rnn_policy, bc_vilt_policy) instead of bc_transformer_policy, everything else as svc.train.

    python -m svc.train_arch sweep=libero_arch sweep_index=0 arch=bc_vilt_policy stage=data/xeval_stage

Runs go to <run_dir>_<arch>/ so they never collide with the BC-Transformer runs of the same sweep cell.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path

from omegaconf import OmegaConf

from svc.train import backend_command, sweep_cell
from svc.utils.paths import DATA_DIR, git_hash

ARCHS = ("bc_rnn_policy", "bc_vilt_policy", "bc_transformer_policy")


def main(argv: list[str]) -> None:
    args = OmegaConf.from_cli(argv)
    cell = sweep_cell(args.sweep, int(args.sweep_index))
    cell.update({k: args[k] for k in ("epochs", "n_eval", "num_procs") if k in args})
    arch = str(args.get("arch", "bc_vilt_policy"))
    assert arch in ARCHS, arch
    if args.get("stage"):
        stage = str(Path(args.stage).resolve())
        cell["run_dir"] = cell["run_dir"].replace(str(DATA_DIR), stage, 1)
    cell["run_dir"] = cell["run_dir"] + f"_{arch}"
    cmd = backend_command(cell)
    if args.get("stage"):
        cmd = [c.replace(f"folder={DATA_DIR}", f"folder={stage}", 1) for c in cmd]
    cmd = [f"policy={arch}" if c == "policy=bc_transformer_policy" else c for c in cmd]
    cell.update(git=git_hash(), arch=arch)
    print(json.dumps(cell, indent=1))
    print(shlex.join(cmd), flush=True)
    if not args.get("dry_run", False):
        Path(cell["run_dir"]).mkdir(parents=True, exist_ok=True)
        subprocess.run(cmd, check=True, cwd=cell["run_dir"])


if __name__ == "__main__":
    main(sys.argv[1:])
