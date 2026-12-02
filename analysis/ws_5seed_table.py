"""ViperX weight-sort PPO table over every finished seed (0-4), from each run's eval_v2.json (2026-11-25).

    python analysis/ws_5seed_table.py            # markdown table + data/rl_tasks/weight_sort/vx300s/ws_5seed.json
p: one-sided exact permutation over seeds (svc > row), on placed and on right-tray accuracy (collapsed seeds count 0).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from svc.il.report_il_v2 import perm_p

ROOT = Path(__file__).resolve().parents[1] / "data/rl_tasks/weight_sort/vx300s"
OBS = ["blind", "current", "cat", "oracle", "svc", "svc_h10", "oracle_plus", "svc_basic"]
LABEL = {"blind": "No force (blind)", "current": "Raw motor current", "cat": "Current as Touch",
         "oracle": "Real F/T + tactile sensor", "svc": "**SVC (ours)**", "svc_h10": "**SVC (ours), 10-step history**",
         "oracle_plus": "Privileged: true force + true mass", "svc_basic": "SVC basic (contact flag + force only)"}


def runs(o):
    out = {}
    for s in range(5):
        f = ROOT / f"{o}-residualgripperTrue_s{s}" / "eval_v2.json"
        if f.exists():
            d = json.loads(f.read_text())
            out[s] = (d["placed"], d.get("tray_acc") or 0.0)
    return out


def ms(x):
    return "–" if not x else f"{np.mean(x):.2f} ± {np.std(x, ddof=1) if len(x) > 1 else 0:.2f}"


def main():
    R = {o: runs(o) for o in OBS}
    sp = [v[0] for v in R["svc"].values()]
    st = [v[1] for v in R["svc"].values()]
    print("| Sensor | seeds | placed per seed | placed | right tray | p svc > it (placed) | p svc > it (tray) |")
    print("|---|---|---|---|---|---|---|")
    js = {}
    for o in OBS:
        r = R[o]
        pl, tr = [v[0] for v in r.values()], [v[1] for v in r.values()]
        p1 = perm_p(sp, pl) if o != "svc" and len(pl) > 1 else None
        p2 = perm_p(st, tr) if o != "svc" and len(tr) > 1 else None
        f = lambda p: "–" if p is None else f"{p:.3f}"
        print(f"| {LABEL[o]} | {','.join(map(str, r))} | {' '.join(f'{x:.2f}' for x in pl)} | {ms(pl)} | {ms(tr)} | "
              f"{f(p1)} | {f(p2)} |")
        js[o] = dict(seeds=list(r), placed=pl, tray=tr, p_placed=p1, p_tray=p2)
    (ROOT / "ws_5seed.json").write_text(json.dumps(js, indent=1))


if __name__ == "__main__":
    main()
