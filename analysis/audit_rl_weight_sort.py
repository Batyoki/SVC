"""Audit re-analysis (2026-11-16) of the weight-sorting result: separate "did the seed learn at all" from "can the
policy tell light from heavy", which the headline placed-rate mixes.

For every run under data/rl_tasks/weight_sort/vx300s: placed rate, share of episodes that reached a tray (placed or
wrong_bin), tray accuracy = placed / (placed + wrong_bin) with a Wilson 95 % interval and an exact binomial test against
chance (0.5), and whether the seed collapsed (never left the start pose: timeout >= 0.9). Then the obs-set summary over
learned seeds only. CPU, seconds.

    python analysis/audit_rl_weight_sort.py   -> report/review/audit_rl_weight_sort.json
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from svc.utils.paths import BTP_ROOT

ROOT = BTP_ROOT / "data" / "rl_tasks" / "weight_sort" / "vx300s"
OUT = BTP_ROOT / "report" / "review" / "audit_rl_weight_sort.json"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))


def main():
    rows = []
    for ev in sorted(ROOT.glob("*/eval.json")):
        e = json.loads(ev.read_text())
        full = [x for x in e["episodes"] if x["case"] == "full"]
        n = len(full)
        placed = sum(x["outcome"] == "placed" for x in full)
        wrong = sum(x["outcome"] == "wrong_bin" for x in full)
        timeout = sum(x["outcome"] == "timeout" for x in full)
        decided = placed + wrong
        # tray accuracy split by class: a policy that always picks tray A scores 50 % overall but 100 % / 0 %
        acc_light = [x["outcome"] == "placed" for x in full if x["outcome"] in ("placed", "wrong_bin") and not x.get("heavy")]
        acc_heavy = [x["outcome"] == "placed" for x in full if x["outcome"] in ("placed", "wrong_bin") and x.get("heavy")]
        rows.append(dict(run=ev.parent.name, obs=e["obs"], seed=e["seed"], n=n, placed=placed / n, wrong_bin=wrong / n,
                         timeout=timeout / n, reached_tray=decided / n,
                         tray_acc=placed / decided if decided else None, tray_acc_ci=wilson(placed, decided),
                         p_vs_chance=float(binomtest(placed, decided, 0.5, alternative="greater").pvalue) if decided else None,
                         acc_light=float(np.mean(acc_light)) if acc_light else None,
                         acc_heavy=float(np.mean(acc_heavy)) if acc_heavy else None,
                         collapsed=timeout / n >= 0.9))
    by = defaultdict(list)
    for r in rows:
        by[r["obs"]].append(r)
    summary = {}
    print(f"{'obs':12s} {'seed':>4s} {'placed':>7s} {'reached':>8s} {'tray acc':>9s} {'95% CI':>15s} {'p>0.5':>8s} {'light':>6s} {'heavy':>6s} collapsed")
    for obs, rs in sorted(by.items()):
        for r in rs:
            ci = "   -   " if r["tray_acc"] is None else f"[{r['tray_acc_ci'][0]:.2f}, {r['tray_acc_ci'][1]:.2f}]"
            acc = "  -  " if r["tray_acc"] is None else f"{r['tray_acc']:.3f}"
            p = "  -  " if r["p_vs_chance"] is None else f"{r['p_vs_chance']:.1e}"
            fl = lambda x: "  -  " if x is None else f"{x:.2f}"
            print(f"{obs:12s} {r['seed']:4d} {r['placed']:7.3f} {r['reached_tray']:8.3f} {acc:>9s} {ci:>15s} {p:>8s} {fl(r['acc_light']):>6s} {fl(r['acc_heavy']):>6s} {r['collapsed']}")
        learned = [r for r in rs if not r["collapsed"]]
        summary[obs] = dict(n_seeds=len(rs), n_learned=len(learned),
                            placed_all=float(np.mean([r["placed"] for r in rs])),
                            placed_learned=float(np.mean([r["placed"] for r in learned])) if learned else None,
                            tray_acc_learned=float(np.mean([r["tray_acc"] for r in learned if r["tray_acc"] is not None])) if learned else None,
                            reached_learned=float(np.mean([r["reached_tray"] for r in learned])) if learned else None)
        s = summary[obs]
        pl = "-" if s["placed_learned"] is None else f"{s['placed_learned']:.3f}"
        ta = "-" if s["tray_acc_learned"] is None else f"{s['tray_acc_learned']:.3f}"
        print(f"{'':12s} {'all':>4s} {s['placed_all']:7.3f}   learned seeds {s['n_learned']}/{s['n_seeds']}: "
              f"placed {pl}  tray acc {ta}")
    OUT.write_text(json.dumps(dict(runs=rows, summary=summary), indent=1, default=float))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
