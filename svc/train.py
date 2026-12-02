"""Policy-training entry point for SLURM arrays: sweep index -> (condition, seed, task) -> backend.

python -m svc.train sweep=libero_main sweep_index=17 [dry_run=true]
python -m svc.train sweep=libero_svc sweep_index=17 eval_only=true   # re-evaluate the saved final weights
python -m svc.train sweep=libero_svc sweep_index=17 eval_only=true eval_epoch=40   # an earlier checkpoint

Policies are used unchanged (LIBERO BC-Transformer, LeRobot ACT / Diffusion Policy); only the rendered
observations differ between conditions. Backends live in separate environments (environment/*.sh)
because LIBERO pins an old robosuite.
"""

from __future__ import annotations

import itertools
import json
import os
import shlex
import subprocess
import sys

from pathlib import Path

from omegaconf import OmegaConf

from svc.utils.paths import BTP_ROOT, CONFIG_DIR, DATA_DIR, git_hash


def sweep_cell(sweep: str, index: int) -> dict:
    s = OmegaConf.load(CONFIG_DIR / "sweep" / f"{sweep}.yaml")
    cells = list(itertools.product(s.tasks, s.conditions, s.seeds))
    task, cond, seed = cells[index]
    return dict(sweep=sweep, index=index, n_cells=len(cells), backend=s.backend, task=task, condition=cond,
                seed=seed, run_dir=str(DATA_DIR / "policies" / sweep / f"{task}__{cond}__s{seed}"),
                dataset_tag=s.get("dataset_tag", ""), arrow_max_frac=s.get("arrow_max_frac", None))


def backend_command(cell: dict) -> list[str]:
    """Command for the backend's own trainer, reading the condition-specific rendered dataset."""
    # tagged sweeps (other overlay style) read their own copy, so re-rendering never touches a running sweep's data
    tag = f"_{cell['dataset_tag']}" if cell.get("dataset_tag") else ""
    data = DATA_DIR / f"policy_datasets{tag}" / cell["task"] / cell["condition"]
    if cell["backend"] == "libero_bct":
        # LIBERO's own trainer, multitask BC-Transformer over the suite's tasks, wrapped by svc.libero_train
        # (live condition rendering at evaluation; condition set by SVC_CONDITION). `folder` is the
        # condition's re-rendered copy of the official demos (svc/data/libero_replay.py render).
        suite = {"libero_object": "LIBERO_OBJECT", "libero_10": "LIBERO_10", "libero_spatial": "LIBERO_SPATIAL",
                 "libero_goal": "LIBERO_GOAL"}[cell["task"]]
        py = os.environ.get("LIBERO_PYTHON", str(Path.home() / ".conda/envs/svc-libero/bin/python"))
        style = [f"SVC_ARROW_MAX_FRAC={cell['arrow_max_frac']}"] if cell.get("arrow_max_frac") else []
        return ["env", f"SVC_CONDITION={cell['condition']}", f"SVC_SEED={cell['seed']}", *style, py, "-m", "svc.libero_train",
                f"benchmark_name={suite}", "policy=bc_transformer_policy", "lifelong=multitask",
                f"seed={cell['seed']}", f"folder={data}", f"hydra.run.dir={cell['run_dir']}",
                f"train.n_epochs={cell.get('epochs', 50)}", f"eval.n_eval={cell.get('n_eval', 20)}",
                f"eval.num_procs={cell.get('num_procs', 10)}", "eval.eval=true",
                # with lifelong.eval_in_train=false (multitask default) eval_every only sets how often weights are
                # saved (multitask_model_ep<E>.pth, ~21 MB); success rollouts run once, on the final in-memory
                # policy. G0 used epochs+1, which saved only the untrained epoch-0 weights.
                # multitask_model.pth stays the epoch-0 copy: LIBERO overwrites it only when in-train success improves.
                f"eval.eval_every={cell.get('save_every', 10)}"]
    if cell["backend"] in ("lerobot_act", "lerobot_dp"):
        policy = "act" if cell["backend"] == "lerobot_act" else "diffusion"
        return [str(Path.home() / ".conda/envs/svc-lerobot/bin/lerobot-train"), f"--policy.type={policy}",
                f"--dataset.repo_id=local/{cell['task']}_{cell['condition']}", f"--dataset.root={data}",
                f"--seed={cell['seed']}", f"--output_dir={cell['run_dir']}", "--wandb.enable=true",
                "--wandb.mode=offline"]
    raise KeyError(cell["backend"])


def eval_only_overrides(cell: dict) -> list[str]:
    """Evaluation without training (a cell whose rollouts crashed after training): LIBERO loads the saved
    final weights, runs epoch 0 (loss only, no update) and then its usual final success evaluation. Its outputs
    go to <run_dir>/eval/ (eval_ep<E>/ for an earlier checkpoint), so the original run is left untouched."""
    e = cell.get("eval_epoch", cell.get("epochs", 50))
    ckpts = sorted(Path(cell["run_dir"]).glob(f"experiments/*/*/*/run_*/multitask_model_ep{e}.pth"))
    if not ckpts:
        raise FileNotFoundError(f"no multitask_model_ep{e}.pth under {cell['run_dir']}/experiments")
    return [f"pretrain_model_path={ckpts[-1]}", "train.n_epochs=0"]


def main(argv: list[str]) -> None:
    args = OmegaConf.from_cli(argv)
    cell = sweep_cell(args.sweep, int(args.sweep_index))
    cell.update({k: args[k] for k in ("epochs", "n_eval", "num_procs", "eval_epoch") if k in args})
    cell["git"] = git_hash()
    cmd = backend_command(cell)
    if args.get("eval_only", False):
        e = cell.get("eval_epoch", cell.get("epochs", 50))
        cell["run_dir"] = str(Path(cell["run_dir"]) / ("eval" if e == cell.get("epochs", 50) else f"eval_ep{e}"))
        cmd = [c for c in cmd if not c.startswith(("train.n_epochs=", "hydra.run.dir="))]
        cmd += eval_only_overrides(dict(cell, run_dir=str(Path(cell["run_dir"]).parent)))
        cmd += [f"hydra.run.dir={cell['run_dir']}"]
    print(json.dumps(cell, indent=1))
    print(shlex.join(cmd), flush=True)
    if not args.get("dry_run", False):
        Path(cell["run_dir"]).mkdir(parents=True, exist_ok=True)
        # LIBERO writes ./experiments/... under the working directory: keep it inside the run directory
        subprocess.run(cmd, check=True, cwd=cell["run_dir"])


if __name__ == "__main__":
    main(sys.argv[1:])
