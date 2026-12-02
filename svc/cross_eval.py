"""Cross-sensor evaluation: a LIBERO policy trained with one contact source, tested with another (no retraining).

The SVC overlay lives on the robot's surface, so any contact source draws the same picture: true contact
(`oracle`), the current-based posterior (`svc_point`), or nothing (`plain`). If a policy trained on one source keeps
its success when tested on another, the contact image is a sensor-agnostic interface (novelty roadmap D1,
report/review/novelty_roadmap_2026-11-14.md). Train on perfect simulator contact, deploy on motor current.

    python -m svc.cross_eval sweep=libero_svc sweep_index=21 test_condition=svc_point [eval_epoch=50] [dry_run=true]

Loads <run_dir>/experiments/.../multitask_model_ep<E>.pth exactly as `svc.train eval_only=true` does, but the live
evaluation env draws `test_condition` (SVC_CONDITION) instead of the training condition. Outputs go to
<run_dir>/xeval_<test_condition>[_ep<E>]/, so the original run is untouched.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path

from omegaconf import OmegaConf

from svc.train import backend_command, eval_only_overrides, sweep_cell
from svc.utils.paths import DATA_DIR, git_hash

OVERLAY_CONDITIONS = {"plain", "markers", "binary", "svc_point", "svc_posterior", "oracle"}   # image-only conditions
TRAIN_ONLY_CONDITIONS = {"oracle_nm"}   # image-only, but rendered offline only (svc/data/noise_matched.py)


def main(argv: list[str]) -> None:
    args = OmegaConf.from_cli(argv)
    cell = sweep_cell(args.sweep, int(args.sweep_index))
    cell.update({k: args[k] for k in ("epochs", "n_eval", "num_procs", "eval_epoch") if k in args})
    test = str(args.test_condition)
    # state-vector conditions change the policy's inputs, so only image conditions can be swapped
    assert cell["condition"] in OVERLAY_CONDITIONS | TRAIN_ONLY_CONDITIONS and test in OVERLAY_CONDITIONS, \
        (cell["condition"], test)
    cell.update(git=git_hash(), test_condition=test)
    e = cell.get("eval_epoch", cell.get("epochs", 50))
    cmd = backend_command(cell)
    if args.get("stage"):
        # the trained runs and datasets were archived to the login node's local NVMe (invisible to compute nodes):
        # read a staged copy under <stage>/ (same layout as data/) instead
        stage = str(Path(args.stage).resolve())
        cell["run_dir"] = cell["run_dir"].replace(str(DATA_DIR), stage, 1)
        cmd = [c.replace(f"folder={DATA_DIR}", f"folder={stage}", 1) for c in cmd]
    cmd = [f"SVC_CONDITION={test}" if c.startswith("SVC_CONDITION=") else c for c in cmd]
    cmd = [c for c in cmd if not c.startswith(("train.n_epochs=", "hydra.run.dir="))]
    cmd += eval_only_overrides(cell)
    run_dir = Path(cell["run_dir"]) / (f"xeval_{test}" + ("" if e == cell.get("epochs", 50) else f"_ep{e}"))
    cmd += [f"hydra.run.dir={run_dir}"]
    print(json.dumps(dict(cell, xeval_dir=str(run_dir)), indent=1))
    print(shlex.join(cmd), flush=True)
    if not args.get("dry_run", False):
        run_dir.mkdir(parents=True, exist_ok=True)
        # LIBERO prints "[error] cannot load pretrained model" and then evaluates the *untrained* policy anyway:
        # stream its output and abort on that line, so a failed load can never pass for a result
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
