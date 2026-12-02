"""Compare estimator runs with and without the camera free-space prior (svc/vision/free_space.py).

python analysis/fusion_report.py data/probe/vx300s base=DIR fused=DIR [more=DIR ...] [--labels fused] [--out NAME]
python analysis/fusion_report.py data/libero_logs/libero_object base=DIR/libero_object fused=... # LIBERO replays

Pooled over the episodes all runs share (per step, not per episode):
* per group: F1, false-alarm rate, median location error while truly in contact and detected;
* cross-group confusion: among steps where exactly one group is touched, the share where another group is
  also reported (P > 0.5) -- the jaw-symmetry failure the camera is meant to fix;
* location error split by what the camera saw at the true contact (SUPPORT: object seen there; UNKNOWN: hidden,
  e.g. behind the object; FREE: wrongly seen as empty), using the labels stored by the run named in --labels,
  so the baseline is split on exactly the same steps.
Writes figures/<out>.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from svc.utils.paths import BTP_ROOT

LABEL = {0: "FREE", 1: "SUPPORT", 2: "UNKNOWN"}


def load(run: Path, probe: Path, ep: str, groups):
    with h5py.File(run / ep) as f, h5py.File(probe / ep) as p:
        out = {g: dict(p=f[f"{g}/p_contact"][:], map=f[f"{g}/map_point"][:],
                       vis=f[f"{g}/vis_gt"][:] if f"{g}/vis_gt" in f else None,
                       on=p[f"gt/{g}/active"][:], pos=p[f"gt/{g}/pos"][:]) for g in groups}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("probe")
    ap.add_argument("runs", nargs="+", help="name=dir")
    ap.add_argument("--labels", default=None, help="run whose stored camera labels split the error")
    ap.add_argument("--out", default="fusion_report")
    a = ap.parse_args()
    runs = dict(r.split("=", 1) for r in a.runs)
    runs = {k: Path(v) for k, v in runs.items()}
    eps = sorted(set.intersection(*[{f.name for f in d.glob("*.h5")} for d in runs.values()]))
    with h5py.File(next(iter(runs.values())) / eps[0]) as f:
        groups = [g for g in f if g != "residual"]
    lab_run = a.labels or next((k for k in runs if k != "base"), None)
    acc = {k: {g: dict(tp=0, fp=0, fn=0, neg=0, err=[], err_lab={v: [] for v in LABEL.values()}) for g in groups}
           | {"_conf": [0, 0]} for k in runs}
    for ep in eps:
        data = {k: load(d, Path(a.probe), ep, groups) for k, d in runs.items()}
        labels = data[lab_run] if lab_run in data else None
        for k, D in data.items():
            on = np.stack([D[g]["on"] for g in groups])           # (G,T)
            pred = np.stack([D[g]["p"] > 0.5 for g in groups])
            for gi, g in enumerate(groups):
                A = acc[k][g]
                A["tp"] += int((pred[gi] & on[gi]).sum())
                A["fp"] += int((pred[gi] & ~on[gi]).sum())
                A["fn"] += int((~pred[gi] & on[gi]).sum())
                A["neg"] += int((~on[gi]).sum())
                both = pred[gi] & on[gi]
                e = np.linalg.norm(D[g]["map"][both] - D[g]["pos"][both], axis=1) * 1e3
                A["err"] += e.tolist()
                if labels is not None and labels[g]["vis"] is not None:
                    for lv, name in LABEL.items():
                        A["err_lab"][name] += e[labels[g]["vis"][both] == lv].tolist()
            single = on.sum(0) == 1
            other = np.array([(pred[:, t] & ~on[:, t]).any() for t in np.flatnonzero(single)])
            acc[k]["_conf"][0] += int(other.sum())
            acc[k]["_conf"][1] += int(single.sum())
    res = {"episodes": [eps[0], eps[-1], len(eps)], "labels_from": lab_run}
    for k in runs:
        r = {}
        for g in groups:
            A = acc[k][g]
            p = A["tp"] / max(A["tp"] + A["fp"], 1)
            rc = A["tp"] / max(A["tp"] + A["fn"], 1)
            r[g] = dict(f1=2 * p * rc / max(p + rc, 1e-9), false_alarm=A["fp"] / max(A["neg"], 1),
                        err_median_mm=float(np.median(A["err"])) if A["err"] else None,
                        err_by_camera={n: (float(np.median(v)) if v else None, len(v)) for n, v in A["err_lab"].items()})
        c = acc[k]["_conf"]
        r["confusion_other_group"] = c[0] / max(c[1], 1)
        res[k] = r
    print(f"episodes {eps[0]}..{eps[-1]} ({len(eps)}); camera labels from '{lab_run}'")
    print(f"{'run':>12} {'group':>10} {'F1':>6} {'FA%':>6} {'err mm':>7}  err by camera label [median mm (steps)]")
    for k in runs:
        for g in groups:
            x = res[k][g]
            eb = "  ".join(f"{n} {v[0]:.1f} ({v[1]})" for n, v in x["err_by_camera"].items() if v[0] is not None)
            print(f"{k:>12} {g:>10} {x['f1']:6.3f} {100 * x['false_alarm']:6.2f} {x['err_median_mm'] or float('nan'):7.1f}  {eb}")
        print(f"{k:>12} {'confusion':>10} {100 * res[k]['confusion_other_group']:6.2f}% of single-contact steps report another group")
    path = BTP_ROOT / "figures" / f"{a.out}.json"
    path.write_text(json.dumps(res, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
