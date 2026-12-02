"""Wave B (audit 2026-11-16, §4.1): a severity sweep of the sensor-realism effects, "where does it break?", on the
ViperX test episodes. Same machinery as slurm/wave_a.py (idempotent commands for slurm/cpu_pack.sbatch), new
variants and a new output folder.

    python slurm/wave_b.py pending | status
    sbatch slurm/cpu_pack.sbatch slurm/wave_b.py          (repeat until status says all done)
    python analysis/wave_a_report.py   # reads figures/wave_a.json; extend it to data/wave_b when the runs are in

Ladder (each effect at 2-3 magnitudes beyond Wave A's single point; "stack_mid" / "stack_high" combine them):
  noise x2, x4 (DR noise_scale range shifted)      lag 10, 20 ms       stale 5, 10 %
  bias 10, 20 mA (+ walk)                           k_t drift 10, 30 %/min    load friction 0.2, 0.4 /N m
  encoder zero offset 1, 2 deg
"""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("wave_a", ROOT / "slurm" / "wave_a.py")
wave_a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wave_a)

R = "++task.realism."
D = "++task.dr."
LADDER = {
    "noise_x2": [D + "noise_scale=[1.0,4.0]"],
    "noise_x4": [D + "noise_scale=[2.0,8.0]"],
    "lag10": [R + "current_lag_tau=0.010"],
    "lag20": [R + "current_lag_tau=0.020"],
    "stale5": [R + "stale_prob=0.05"],
    "stale10": [R + "stale_prob=0.10"],
    "bias10": [R + "current_bias_std=0.010", R + "current_bias_walk=0.002"],
    "bias20": [R + "current_bias_std=0.020", R + "current_bias_walk=0.004"],
    "kt_drift10": [R + "kt_drift_per_min=1.0"],
    "kt_drift30": [R + "kt_drift_per_min=3.0"],
    "load_friction2": [R + "load_friction=0.2"],
    "load_friction4": [R + "load_friction=0.4"],
    "zero_offset1": [R + "q_offset_std=0.0175"],
    "zero_offset2": [R + "q_offset_std=0.035"],
}
LADDER["stack_mid"] = [x for k in ("noise_x2", "lag10", "stale5", "bias10", "kt_drift10", "load_friction2", "zero_offset1") for x in LADDER[k]]
LADDER["stack_high"] = [x for k in ("noise_x4", "lag20", "stale10", "bias20", "kt_drift30", "load_friction4", "zero_offset2") for x in LADDER[k]]

wave_a.OUT = ROOT / "data" / "wave_b"
wave_a.VARIANTS = {f"vx_{k}": ("vx300s", "probe_vx300s", "vx300s", "data/calib/vx300s.yaml", v, 2) for k, v in LADDER.items()}

if __name__ == "__main__":
    if sys.argv[1:] == ["pending"]:
        print("\n".join(wave_a.pending()))
    elif sys.argv[1:] == ["status"]:
        wave_a.status()
    else:
        raise SystemExit(__doc__)
