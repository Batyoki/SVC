"""analysis/svc_channel_report.py for the guarded channel (svc/rl/svc_channel_v2.py): basic vs plus vs guarded
variants on the same scripted replays, same seeds, same metrics.

    python analysis/svc_channel_report_v2.py --robot ur5e_leap --episodes 12
    -> data/svc_plus/<robot>_v2.json
"""

from __future__ import annotations

import argparse
import json

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run as a script from anywhere
import analysis.svc_channel_report as v1  # noqa: E402
import svc.rl.grasp_env as ge
from svc.rl.svc_channel_v2 import SVCPlusConfigV2, SVCPlusV2
from svc.utils.paths import BTP_ROOT

VARIANTS = {
    "basic": None,
    "plus": dict(gate=None, bias_cap=np.inf, reset_above=np.inf),      # = v1 plus
    "guard": {},                                                        # gate 4, cap 8, reset 20
    "guard_cap4": dict(bias_cap=4.0),
    "guard_nogate": dict(gate=None),
    "guard_noreset": dict(reset_above=np.inf),
}


def episode(robot: str, variant, seed: int):
    """v1.episode with SVCPlusV2 / SVCPlusConfigV2 in place of the v1 classes."""
    ge.SVCPlus = SVCPlusV2
    import svc.rl.svc_channel as sc
    orig = sc.SVCPlusConfig
    sc.SVCPlusConfig = SVCPlusConfigV2          # v1.episode builds SVCPlusConfig(**variant) from this name
    try:
        return v1.episode(robot, variant, seed)
    finally:
        sc.SVCPlusConfig = orig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="ur5e_leap")
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    a = ap.parse_args()
    res = {}
    for name in a.variants.split(","):
        per, guards = [], []
        for e in range(a.episodes):
            env, rows = episode(a.robot, VARIANTS[name], 40_000 + e)
            per.append(v1.score(env, rows))
            if env.svcp is not None and hasattr(env.svcp, "n_gated"):
                guards.append(dict(gated=env.svcp.n_gated, resets=env.svcp.n_reset, fits=env.svcp.n_fit))
        keys = sorted({k for p in per for k in p})
        res[name] = {k: float(np.nanmedian([p.get(k, np.nan) for p in per])) for k in keys}
        res[name]["blown_share"] = float(np.mean([p.get("wrench_med_free", 0) > 20 for p in per]))
        res[name]["max_wrench_med_free"] = float(np.max([p.get("wrench_med_free", 0) for p in per]))
        res[name]["guards"] = guards
        res[name]["episodes"] = per
        print(a.robot, name, {k: round(v, 3) for k, v in res[name].items() if k not in ("episodes", "guards")}, flush=True)
    out = BTP_ROOT / "data" / "svc_plus" / f"{a.robot}_v2.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(robot=a.robot, episodes=a.episodes, results=res), indent=1, default=float))
    print("wrote", out)


if __name__ == "__main__":
    main()
