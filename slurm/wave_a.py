"""Wave A (docs/ROADMAP_SIM.md): CPU-only robustness and new-scenario study of the estimator.

python slurm/wave_a.py pending   # the commands still to run, in dependency order (read by slurm/cpu_pack.sbatch)
python slurm/wave_a.py status    # progress per variant

Every command is idempotent (collection skips existing episodes, estimation runs with skip_existing=true),
so any number of 10-minute CPU jobs can chew through the list: each job asks for what is still pending.
Layout: data/wave_a/<variant>/{probe,est}/ep_*.h5, figures from analysis/wave_a_report.py.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "wave_a"
TEST = range(100, 160)          # same seeds as the H1 test split (episodes 100-159), so "clean" matches it
CALIB = range(0, 50)            # σ calibration episodes, only for a robot without a calibration yet
PY = "python"

R = "++task.realism."
# effects at magnitudes a real XM430/XM540 bus plausibly shows; "all" stacks them
LADDER = {
    "clean": [],
    "lag": [R + "current_lag_tau=0.005"],
    "stale": [R + "stale_prob=0.02"],
    "bias": [R + "current_bias_std=0.005", R + "current_bias_walk=0.001"],
    "kt_drift": [R + "kt_drift_per_min=0.2"],
    "load_friction": [R + "load_friction=0.1"],
    "zero_offset": [R + "q_offset_std=0.0087"],
    "gripper_limit": [R + "gripper_force_limit=10"],   # never binds: probe squeezes peak at 7.6 N (median 2.3 N)
    "gripper_limit_2n": [R + "gripper_force_limit=2"],  # binds in most presses
}
LADDER["all"] = [x for k, v in LADDER.items() if k != "gripper_limit_2n" for x in v]   # "all" stays as run

# variant -> (robot, task, estimator, calib file, probe overrides, episodes per estimation command)
VARIANTS = {f"vx_{k}": ("vx300s", "probe_vx300s", "vx300s", "data/calib/vx300s.yaml", v, 2) for k, v in LADDER.items()}
VARIANTS.update({
    "vx_impact": ("vx300s", "probe_vx300s", "vx300s", "data/calib/vx300s.yaml", ["++task.scenario=impact"], 2),
    "vx_push": ("vx300s", "probe_vx300s", "vx300s", "data/calib/vx300s.yaml", ["++task.scenario=push"], 2),
    "arm_press": ("vx300s_arm", "probe_vx300s", "vx300s_arm", "data/calib/vx300s.yaml", [], 1),
    "arm_push": ("vx300s_arm", "probe_vx300s", "vx300s_arm", "data/calib/vx300s.yaml", ["++task.scenario=push"], 1),
    "wx250s": ("wx250s", "probe_wx250s", "wx250s", "data/wave_a/wx250s/calib.yaml", [], 3),
})


def _have(d: Path, eps) -> list[int]:
    return [e for e in eps if not (d / f"ep_{e:05d}.h5").exists()]


def pending() -> list[str]:
    cmds = []
    for name, (robot, task, est, calib, extra, per) in VARIANTS.items():
        base = OUT / name
        probe, estd = base / "probe", base / "est"
        common = f"robot={robot} task={task} probe_dir={probe} hydra.run.dir=outputs/hydra/wave_a/{name}"
        need_calib = not (ROOT / calib).exists()
        eps = list(TEST) + (list(CALIB) if need_calib else [])
        missing = _have(probe, eps)
        for i in range(0, len(missing), 20):
            chunk = missing[i:i + 20]
            cmds.append(f"{PY} scripts/collect_probe.py {common} {' '.join(extra)} n_episodes={len(chunk)} "
                        f"episode_offset={chunk[0]}")
        if missing:
            continue
        if need_calib:
            cmds.append(f"{PY} scripts/calibrate_sigma.py {common} estimator={est} n_episodes={len(CALIB)} "
                        f"calib_file={ROOT / calib}")
            continue
        # files are sorted by name, so the test episodes start after the calibration ones when both exist
        offset = len(CALIB) if (probe / f"ep_{CALIB[0]:05d}.h5").exists() else 0
        todo = _have(estd, TEST)
        for i, e in enumerate(TEST):
            if i % per == 0 and any(x in todo for x in TEST[i:i + per]):
                cmds.append(f"{PY} scripts/eval_estimator.py {common} estimator={est} calib_file={ROOT / calib} "
                            f"est_dir={estd} skip_existing=true n_episodes={per} episode_offset={offset + i}")
    # collection is seconds per episode and estimation minutes: run collection first, then the long jobs
    return sorted(cmds, key=lambda c: ("eval_estimator" in c, "calibrate" in c))


def status() -> None:
    for name, (robot, *_) in VARIANTS.items():
        p = len(list((OUT / name / "probe").glob("ep_*.h5")))
        e = len(list((OUT / name / "est").glob("ep_*.h5")))
        print(f"{name:>18}  {robot:>10}  probe {p:3d}  estimated {e:3d}/{len(TEST)}")
    n = len(pending())
    print(f"pending commands: {n}" + ("" if n else "  -> all done; python analysis/wave_a_report.py"))


if __name__ == "__main__":
    if sys.argv[1:] == ["pending"]:
        print("\n".join(pending()))
    elif sys.argv[1:] == ["status"]:
        status()
    else:
        raise SystemExit(__doc__)
