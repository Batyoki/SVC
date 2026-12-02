"""Do estimator errors behave as the physics says? Per contact group, over held-out estimates:
- recall binned by true contact force |f| (weak contacts should be missed first),
- localisation error vs the CRLB position std at the estimate (error should sit at or above the bound),
- error vs |f| (stronger contacts → better conditioned → smaller error).

python analysis/error_vs_physics.py data/estimates/leap_right/test
"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from svc.data.episode_store import read_episode

root = Path(sys.argv[1])
acc = defaultdict(lambda: defaultdict(list))
for ef in sorted(root.rglob("*.h5")):
    est, ea = read_episode(ef)
    arr, aa = read_episode(ea["source"], keys=["gt"])
    for g in aa["groups"]:
        act = arr[f"gt/{g}/active"].astype(bool)
        if not act.any():
            continue
        f = np.linalg.norm(arr[f"gt/{g}/force"], axis=1)
        det = est[f"{g}/p_contact"] > 0.5
        err = np.linalg.norm(est[f"{g}/map_point"] - arr[f"gt/{g}/pos"], axis=1) * 1e3
        crlb = np.sqrt(np.trace(est[f"{g}/cov_crlb"], axis1=1, axis2=2)) * 1e3
        acc[g]["f"].append(f[act]), acc[g]["det"].append(det[act])
        both = act & det
        acc[g]["err"].append(err[both]), acc[g]["crlb"].append(crlb[both]), acc[g]["f_det"].append(f[both])
bins = [0, 1, 2, 5, 10, 20, 1e9]
for g, d in sorted(acc.items()):
    f, det = np.concatenate(d["f"]), np.concatenate(d["det"])
    err, crlb, fd = np.concatenate(d["err"]), np.concatenate(d["crlb"]), np.concatenate(d["f_det"])
    print(f"== {g}: {len(f)} contact steps, {len(err)} detected")
    print("  |f| bin [N]      share   recall   median err mm   median CRLB mm")
    for lo, hi in zip(bins[:-1], bins[1:]):
        m, md = (f >= lo) & (f < hi), (fd >= lo) & (fd < hi)
        if m.sum() < 20:
            continue
        print(f"  {lo:>4g}-{hi if hi < 1e9 else 'inf':<6}  {m.mean():>8.2f} {det[m].mean():>8.2f} "
              f"{np.median(err[md]) if md.sum() else np.nan:>15.1f} {np.median(crlb[md]) if md.sum() else np.nan:>16.1f}")
    ratio = err / np.maximum(crlb, 1e-6)
    print(f"  err/CRLB: median {np.median(ratio):.2f}, share below 1: {np.mean(ratio < 1):.2f}")
