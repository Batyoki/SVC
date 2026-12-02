"""Table: estimator metrics per robot and contact group, from every eval_estimator.py output found.

python analysis/estimator_table.py [data/estimates]
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from svc.data.episode_store import read_episode

KEYS = ["f1", "precision", "recall", "false_alarm_rate", "err_map_mm", "geodesic_map_mm", "force_angle_deg",
        "coverage_90"]


def main(root: str = "data/estimates") -> None:
    rows = defaultdict(lambda: defaultdict(list))
    for f in Path(root).rglob("*.h5"):
        _, attrs = read_episode(f, keys=[])
        robot = f.relative_to(root).parts[0]
        for g, m in attrs["metrics"].items():
            if isinstance(m, dict) and m.get("n_contact_steps", 0) > 0:
                for k in KEYS:
                    if m.get(k) is not None:
                        rows[(robot, g)][k].append(m[k])
    print(f"{'robot':<16}{'group':<14}{'n_ep':>5}" + "".join(f"{k:>18}" for k in KEYS))
    for (robot, g), d in sorted(rows.items()):
        n = max(len(v) for v in d.values())
        cells = "".join(f"{np.mean(d[k]):>11.3f}±{np.std(d[k]):<6.3f}" if d[k] else f"{'-':>18}" for k in KEYS)
        print(f"{robot:<16}{g:<14}{n:>5}{cells}")


if __name__ == "__main__":
    main(*sys.argv[1:])
