"""One table: each sensor under imitation (behaviour cloning, svc/il/bc.py) and under PPO (report/review/
reeval_v2_table.json), ViperX weight sorting, same 150 evaluation episodes (seeds 10000-10149). (2026-11-20)

    python -m svc.il.report_il [--data data/il/weight_sort_vx300s]
Writes <data>/il_table.json and prints a markdown table plus exact permutation tests of svc vs every other set.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

BTP = Path(__file__).resolve().parents[2]
LABEL = {
    "blind": "No force (blind)",
    "current": "Raw motor current",
    "cat": "Current as Touch (current + q history)",
    "oracle": "Real F/T + tactile sensor",
    "oracle_h10": "Real F/T + tactile, 10-step history",
    "svc": "SVC, ours (sensorless contact estimate)",
    "svc_h10": "SVC, ours, 10-step history",
    "oracle_plus": "Privileged: true force + true mass (teacher)",
}
PPO_KEY = {"blind": "blind", "current": "current", "cat": "cat", "oracle": "oracle", "svc": "svc",
           "svc_h10": "svc_h10", "oracle_plus": "oracle_plus"}


def perm_p(a, b) -> float:
    """One-sided exact permutation p of mean(a) > mean(b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pool, n = np.concatenate([a, b]), len(a)
    obs = a.mean() - b.mean()
    cnt = tot = 0
    for idx in itertools.combinations(range(len(pool)), n):
        m = np.zeros(len(pool), bool)
        m[list(idx)] = True
        cnt += pool[m].mean() - pool[~m].mean() >= obs - 1e-12
        tot += 1
    return cnt / tot


def bc_results(data: Path) -> dict:
    res = {}
    for d in sorted((data / "students").glob("*_s*")):
        obs, seed = d.name.rsplit("_s", 1)
        rows = []
        for f in sorted(d.glob("eval_*.json")):
            rows += json.loads(f.read_text())["rows"]
        if len(rows) < 150:
            continue
        oc = [r["outcome"] for r in rows]
        pl, wb = oc.count("placed"), oc.count("wrong_bin")
        res.setdefault(obs, []).append(dict(seed=int(seed), placed=pl / len(oc), tray=pl / max(1, pl + wb)))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(BTP / "data/il/weight_sort_vx300s"))
    a = p.parse_args()
    data = Path(a.data)
    bc = bc_results(data)
    ppo = json.loads((BTP / "report/review/reeval_v2_table.json").read_text())
    rows, out = [], {}
    for obs in LABEL:
        b = bc.get(obs, [])
        pk = PPO_KEY.get(obs)
        pr = ppo.get(f"weight_sort/vx300s/{pk}") if pk else None
        e = dict(label=LABEL[obs],
                 bc_placed=[r["placed"] for r in b], bc_tray=[r["tray"] for r in b],
                 ppo_placed=[r["v2"] for r in pr["runs"]] if pr else [],
                 ppo_tray=[r["tray_v2"] or 0.0 for r in pr["runs"]] if pr else [])
        out[obs] = e
    ref = out["svc"]
    for obs, e in out.items():
        e["p_bc_svc_gt"] = perm_p(ref["bc_placed"], e["bc_placed"]) if obs != "svc" and e["bc_placed"] else None
        e["p_ppo_svc_gt"] = perm_p(ref["ppo_placed"], e["ppo_placed"]) if obs != "svc" and e["ppo_placed"] else None
    (data / "il_table.json").write_text(json.dumps(out, indent=1))

    def ms(x):
        return f"{np.mean(x):.2f} ± {np.std(x, ddof=1) if len(x) > 1 else 0:.2f} (n={len(x)})" if x else "–"

    print("| Sensor | BC placed | BC right tray | p (svc > it, BC) | PPO placed | PPO right tray | p (svc > it, PPO) |")
    print("|---|---|---|---|---|---|---|")
    for obs, e in out.items():
        pb = "–" if e["p_bc_svc_gt"] is None else f"{e['p_bc_svc_gt']:.3f}"
        pp = "–" if e["p_ppo_svc_gt"] is None else f"{e['p_ppo_svc_gt']:.3f}"
        print(f"| {e['label']} | {ms(e['bc_placed'])} | {ms(e['bc_tray'])} | {pb} | {ms(e['ppo_placed'])} | "
              f"{ms(e['ppo_tray'])} | {pp} |")


if __name__ == "__main__":
    main()
