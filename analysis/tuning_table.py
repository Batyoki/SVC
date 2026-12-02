"""Pick likelihood temperature + detection threshold per robot from the validation episodes (50-99).

python analysis/tuning_table.py data/tuning/<robot>           (probe episodes)
python analysis/tuning_table.py data/libero_tuning --groups  (LIBERO demos; also per-group rows)
Rule: highest mean F1 among settings with a false-alarm rate <= 5% (ties: lower localisation error).
Coverage is reported, not optimised: temperature barely moves it (wrong-mode errors dominate).
"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from svc.data.episode_store import read_episode


def main(root: str, *flags: str) -> None:
    rows = defaultdict(lambda: defaultdict(list))
    per_group = defaultdict(lambda: defaultdict(list))
    for f in Path(root).rglob("*.h5"):
        tag = f.relative_to(root).parts[0]
        _, a = read_episode(f, keys=[])
        for g, m in a["metrics"].items():
            if isinstance(m, dict) and m.get("n_contact_steps", 0) > 0:
                for k in ("f1", "false_alarm_rate", "err_map_mm", "coverage_90"):
                    if m.get(k) is not None:
                        rows[tag][k].append(m[k])
                        per_group[(tag, g)][k].append(m[k])
    table = {t: {k: float(np.mean(v)) for k, v in d.items()} | {"n": len(d["f1"])} for t, d in rows.items()}
    print(f"{'setting':<12}{'n':>5}{'F1':>8}{'false al.':>11}{'err mm':>9}{'cov90':>8}")
    for t, m in sorted(table.items()):
        print(f"{t:<12}{m['n']:>5}{m['f1']:>8.3f}{m['false_alarm_rate']:>11.4f}{m['err_map_mm']:>9.1f}{m['coverage_90']:>8.3f}")
    ok = {t: m for t, m in table.items() if m["false_alarm_rate"] <= 0.05} or table
    pick = max(ok, key=lambda t: (round(ok[t]["f1"], 3), -ok[t]["err_map_mm"]))
    print("pick:", pick)
    if "--groups" in flags:
        print(f"\n{'setting':<12}{'group':<14}{'n':>5}{'F1':>8}{'false al.':>11}{'err mm':>9}{'cov90':>8}")
        for (t, g), d in sorted(per_group.items()):
            m = {k: float(np.mean(v)) for k, v in d.items()}
            print(f"{t:<12}{g:<14}{len(d['f1']):>5}{m['f1']:>8.3f}{m['false_alarm_rate']:>11.4f}"
                  f"{m.get('err_map_mm', np.nan):>9.1f}{m.get('coverage_90', np.nan):>8.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
