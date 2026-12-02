"""All imitation results of 2026-11-20..22 in one markdown file (svc/il/; report_il.py untouched).

    python -m svc.il.report_il_v2 > data/il/RESULTS_v2.md
Sections: A main BC vs PPO (weight sort), B demo-count sweep, C unseen masses, D servo imperfections,
E hand grasp imitation vs PPO. p: one-sided exact permutation (svc > row) on placed, over seeds.
"""

from __future__ import annotations

import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

BTP = Path(__file__).resolve().parents[2]
IL = BTP / "data/il"
LABEL = {"blind": "No force (blind)", "current": "Raw motor current", "cat": "Current as Touch",
         "oracle": "Real F/T + tactile sensor", "oracle_h10": "Real F/T + tactile, 10-step history",
         "svc": "**SVC (ours)**", "svc_h10": "**SVC (ours), 10-step history**",
         "oracle_plus": "Privileged: true force + true mass"}
PPO = json.loads((BTP / "report/review/reeval_v2_table.json").read_text())


def perm_p(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return None
    pool, n, obs = np.concatenate([a, b]), len(a), a.mean() - b.mean()
    cnt = tot = 0
    for idx in itertools.combinations(range(len(pool)), n):
        m = np.zeros(len(pool), bool)
        m[list(idx)] = True
        cnt += pool[m].mean() - pool[~m].mean() >= obs - 1e-12
        tot += 1
    return cnt / tot


def collect(root: Path, tag: str = "", need: int = 150) -> dict:
    """{student dir name: (placed, tray)} from eval files with this tag (''= untagged main evals)."""
    out = {}
    for d in sorted(root.glob("*_s*")):
        rows = []
        for f in sorted(d.glob("eval_*.json")):
            parts = f.stem.split("_")
            ftag = "_".join(parts[1:-2])
            if ftag == tag:
                rows += json.loads(f.read_text())["rows"]
        if len(rows) >= need:
            oc = [r["outcome"] for r in rows]
            pl, wb = oc.count("placed"), oc.count("wrong_bin")
            out[d.name] = (pl / len(oc), pl / max(1, pl + wb))
    return out


def by_obs(res: dict, suffix_re=None) -> dict:
    g = defaultdict(list)
    for name, v in res.items():
        stem, _ = name.rsplit("_s", 1)
        g[stem].append(v)
    return g


def ms(x):
    return "–" if not x else f"{np.mean(x):.2f} ± {np.std(x, ddof=1) if len(x) > 1 else 0:.2f}"


def ppo_runs(key):
    r = PPO.get(key)
    return ([x["v2"] for x in r["runs"]], [x["tray_v2"] or 0.0 for x in r["runs"]]) if r else ([], [])


def table(g: dict, order, ppo_prefix=None, tray=True):
    svc_pl = [v[0] for v in g.get("svc", [])]
    svc_ppo = ppo_runs(f"{ppo_prefix}/svc")[0] if ppo_prefix else []
    head = "| Sensor | n | BC placed |" + (" BC right tray |" if tray else "") + " p svc > it (BC) |"
    if ppo_prefix:
        head += " PPO placed |" + (" PPO right tray |" if tray else "") + " p svc > it (PPO) |"
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for o in order:
        v = g.get(o, [])
        pl, tr = [x[0] for x in v], [x[1] for x in v]
        p = perm_p(svc_pl, pl) if o != "svc" else None
        row = f"| {LABEL[o]} | {len(v)} | {ms(pl)} |" + (f" {ms(tr)} |" if tray else "") + \
              f" {'–' if p is None else f'{p:.3f}'} |"
        if ppo_prefix:
            pp, pt = ppo_runs(f"{ppo_prefix}/{o}")
            q = perm_p(svc_ppo, pp) if o != "svc" and pp else None
            row += f" {ms(pp)} |" + (f" {ms(pt)} |" if tray else "") + f" {'–' if q is None else f'{q:.3f}'} |"
        lines.append(row)
    return "\n".join(lines)


def main():
    ws = IL / "weight_sort_vx300s"
    order = list(LABEL)
    print("# Imitation results, 2026-11-20..22\n")
    print("Same demos for every student (privileged PPO teacher, successful episodes only), same 3x256 MLP; "
          "evaluated on the PPO eval_v2 episodes. PPO columns: report/review/reeval_v2_table.json (3 seeds).\n")
    print("## A. ViperX weight sorting, all 1284 demos\n")
    print(table(by_obs(collect(ws / "students")), order, "weight_sort/vx300s"))

    print("\n## B. Fewer demos (ViperX weight sorting, 3 seeds, placed / right tray)\n")
    de = by_obs(collect(ws / "students_v2"))
    sizes = [25, 50, 100, 200, 400]
    obs_de = ["blind", "cat", "oracle", "svc", "svc_h10", "oracle_plus"]
    print("| Sensor | " + " | ".join(f"{n} demos" for n in sizes) + " | 1284 demos |")
    print("|---|" + "---|" * (len(sizes) + 1))
    full = by_obs(collect(ws / "students"))
    for o in obs_de:
        cells = []
        for n in sizes:
            v = de.get(f"{o}_n{n}", [])
            cells.append("–" if not v else f"{np.mean([x[0] for x in v]):.2f} / {np.mean([x[1] for x in v]):.2f}")
        v = full.get(o, [])
        cells.append("–" if not v else f"{np.mean([x[0] for x in v]):.2f} / {np.mean([x[1] for x in v]):.2f}")
        print(f"| {LABEL[o]} | " + " | ".join(cells) + " |")
    print("\np (svc > it, placed) per demo count:\n")
    for o in obs_de:
        if o == "svc":
            continue
        ps = []
        for n in sizes:
            a = [x[0] for x in de.get(f"svc_n{n}", [])]
            b = [x[0] for x in de.get(f"{o}_n{n}", [])]
            p = perm_p(a, b)
            ps.append("–" if p is None else f"{p:.2f}")
        print(f"- {LABEL[o]}: " + ", ".join(f"{n}: {p}" for n, p in zip(sizes, ps)))

    print("\n## C. Unseen masses (full-data students, 100 episodes from seed 20000, placed / right tray)\n")
    tags = ["light_lighter", "heavy_heavier", "gap_narrow"]
    obs_c = ["blind", "current", "cat", "oracle", "svc", "svc_h10", "oracle_plus"]
    print("| Sensor | " + " | ".join(tags) + " |")
    print("|---|" + "---|" * len(tags))
    res_c = {t: by_obs(collect(ws / "students", t, 100)) for t in tags}
    for o in obs_c:
        cells = []
        for t in tags:
            v = res_c[t].get(o, [])
            cells.append("–" if not v else f"{np.mean([x[0] for x in v]):.2f} / {np.mean([x[1] for x in v]):.2f}")
        print(f"| {LABEL[o]} | " + " | ".join(cells) + " |")

    print("\n## D. Real-servo current imperfections at test time (full-data students, seeds 10000-10099)\n")
    rt = ["", "lag_stale", "bias", "bias_x3", "kt_drift", "all_sensor"]
    obs_d = ["current", "cat", "svc", "svc_h10"]
    res_d = {t: by_obs(collect(ws / "students", t, 100 if t else 150)) for t in rt}
    print("| Sensor | clean | " + " | ".join(rt[1:]) + " |")
    print("|---|" + "---|" * len(rt))
    for o in obs_d:
        cells = []
        for t in rt:
            v = res_d[t].get(o, [])
            cells.append("–" if not v else f"{np.mean([x[0] for x in v]):.2f} / {np.mean([x[1] for x in v]):.2f}")
        print(f"| {LABEL[o]} | " + " | ".join(cells) + " |")
    print("\n(F/T sensor students are unaffected by current imperfections by construction.)")

    for name, key in (("grasp_vx300s_leap", "grasp/vx300s_leap"), ("grasp_ur5e_leap", "grasp/ur5e_leap")):
        d = IL / name
        if not (d / "students_v2").exists():
            continue
        meta = json.loads((d / "meta.json").read_text())
        print(f"\n## E. {name}: imitation vs PPO (teacher {Path(meta['teacher']).name}, obs {meta['teacher_obs']})\n")
        print(table(by_obs(collect(d / "students_v2")), order, key, tray=False))


if __name__ == "__main__":
    main()
