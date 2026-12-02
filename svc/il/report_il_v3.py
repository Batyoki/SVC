"""report_il_v2 plus F (real F/T sensor imperfections) and G (hand weight sorting by imitation). (2026-11-23)

    python -m svc.il.report_il_v3 > data/il/RESULTS_v3.md
"""

from __future__ import annotations

import json

import numpy as np

from svc.il import report_il_v2 as r2


def cell(v):
    return "–" if not v else f"{np.mean([x[0] for x in v]):.2f} / {np.mean([x[1] for x in v]):.2f}"


def main():
    r2.main()
    ws = r2.IL / "weight_sort_vx300s"
    print("\n## F. Real F/T + tactile sensor imperfections at test time (seeds 10000-10099, placed / right tray)\n")
    tags = [("", "ideal"), ("ftn0.3", "noise 0.3 N"), ("ftn1", "noise 1 N"), ("ftb0.5", "offset 0.5 N"),
            ("ftb1", "offset 1 N"), ("ftb2", "offset 2 N"), ("ftnb1", "noise 0.5 + offset 1 N")]
    res = {t: r2.by_obs(r2.collect(ws / "students", t, 150 if not t else 100)) for t, _ in tags}
    print("| Sensor | " + " | ".join(lbl for _, lbl in tags) + " |")
    print("|---|" + "---|" * len(tags))
    for o in ("oracle", "oracle_h10"):
        print(f"| {r2.LABEL[o]} | " + " | ".join(cell(res[t].get(o, [])) for t, _ in tags) + " |")
    for o in ("svc", "svc_h10"):
        print(f"| {r2.LABEL[o]} (own estimation noise, unchanged) | " +
              " | ".join(cell(res[""].get(o, [])) for _ in tags) + " |")
    print("\nOffset = per-episode error after taring (drift); noise = white noise per reading. Forces in N; the weight "
          "classes differ by 1.3-3.0 N.")

    d = r2.IL / "weight_sort_vx300s_leap"
    if (d / "students_v2").exists():
        meta = json.loads((d / "meta.json").read_text())
        print(f"\n## G. Hand weight sorting (ViperX + LEAP) by imitation; teacher {meta.get('hybrid')} "
              f"({r2.Path(meta['teacher']).name}); PPO: every set 0\n")
        print(r2.table(r2.by_obs(r2.collect(d / "students_v2")), list(r2.LABEL), "weight_sort/vx300s_leap"))


if __name__ == "__main__":
    main()
