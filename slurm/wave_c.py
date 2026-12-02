"""Wave C (2026-11-28): the effects the technical manual lists as unmodelled -- gear backlash, the servo's internal
position-PID limit cycle ("hunting"), and friction that grows as the gearbox warms -- on the ViperX test episodes.
Same machinery as slurm/wave_a.py / wave_b.py (idempotent commands), new variants, new folder data/wave_c.

    python slurm/wave_c.py pending | status
    bash slurm/wave_c_login.sh          (login node, 6 processes at nice 15)

Ladder (svc/sim/current.py RealismConfig, Wave C fields):
  backlash 10, 30 ms      PID hunting 5, 15 mA at 8 Hz      gearbox warm-up friction +100, +300 %/min
  stack_c = mid level of all three + every Wave A effect at its Wave A level
"""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("wave_a", ROOT / "slurm" / "wave_a.py")
wave_a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wave_a)

R = "++task.realism."
LADDER = {
    "backlash10": [R + "backlash_ms=10"],
    "backlash30": [R + "backlash_ms=30"],
    "hunt5": [R + "pid_hunt_amp=0.005"],
    "hunt15": [R + "pid_hunt_amp=0.015"],
    "temp_fric1": [R + "friction_temp_per_min=1.0"],
    "temp_fric3": [R + "friction_temp_per_min=3.0"],
}
LADDER["stack_c"] = [x for k in ("backlash10", "hunt5", "temp_fric1") for x in LADDER[k]] + \
    [x for x in wave_a.LADDER["all"]]

wave_a.OUT = ROOT / "data" / "wave_c"
wave_a.VARIANTS = {f"vx_{k}": ("vx300s", "probe_vx300s", "vx300s", "data/calib/vx300s.yaml", v, 2) for k, v in LADDER.items()}

if __name__ == "__main__":
    if sys.argv[1:] == ["pending"]:
        print("\n".join(wave_a.pending()))
    elif sys.argv[1:] == ["status"]:
        wave_a.status()
    else:
        raise SystemExit(__doc__)
