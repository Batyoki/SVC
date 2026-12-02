"""How much could the camera's view of the scene narrow down *where* a contact is? Feasibility of visuo-
proprioceptive fusion (report/sections/novelty.tex).

Motor current says *whether* and *how hard* a group is touched, but localises only to ~2-3 cm and confuses the two
jaws. A depth camera sees the objects (even when the contact itself is hidden behind them): a contact can only be
where the robot's surface is within the depth noise d of an object surface. This script measures that geometric
prior on held-out probe episodes, from the obstacles' true geometry blurred by d (an upper bound for a real depth
sensor, which also has occlusion holes):

* support radius: distance from the true contact to the farthest robot-surface point the prior still allows
  (median over contact steps; current-only localisation error is ~25 mm on these jaws);
* rule-out rate: when exactly one group is touched, how often the prior allows *no* point on another group
  (the jaw-confusion fix).

python analysis/vision_prior_feasibility.py vx300s 100 40     -> figures/vision_prior_feasibility.json
"""

from __future__ import annotations

import json
import sys

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from svc.estimator.dynamics import NominalDynamics
from svc.robots.spec import load_robot_spec
from svc.robots.surface import build_surfaces
from svc.utils.paths import BTP_ROOT, DATA_DIR

NOISE_MM = (2, 5, 10)
EVERY = 25          # contact steps sampled every EVERY log steps


def sdf(p: np.ndarray, ob: dict) -> np.ndarray:
    """Signed distance of points p (N,3) to a box / sphere / cylinder obstacle record (MuJoCo half-sizes)."""
    R = Rotation.from_quat(np.roll(ob["quat"], -1)).as_matrix() if "quat" in ob else np.eye(3)
    x = (p - np.asarray(ob["pos"])) @ R          # obstacle frame
    s = ob["size"]
    if ob["shape"] == "sphere":
        return np.linalg.norm(x, axis=1) - s[0]
    if ob["shape"] == "box":
        q = np.abs(x) - np.asarray(s)
        return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)
    d = np.stack([np.linalg.norm(x[:, :2], axis=1) - s[0], np.abs(x[:, 2]) - s[1]], 1)   # cylinder along z
    return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0)


def main(robot: str, first: int, n: int) -> dict:
    spec = load_robot_spec(robot)
    dyn = NominalDynamics(spec)
    surfaces = build_surfaces(dyn.model, dyn.data, dyn.idx)
    radius = {d: [] for d in NOISE_MM}
    ruled = {d: [] for d in NOISE_MM}
    for ep in range(first, first + n):
        with h5py.File(DATA_DIR / "probe" / robot / f"ep_{ep:05d}.h5") as f:
            meta = json.loads(f.attrs["meta"])
            obs = [t["obstacle"] for t in meta["targets"]]
            q = f["q"][:]
            act = {g: f[f"gt/{g}/active"][:] for g in surfaces if f"gt/{g}/active" in f}
            pos = {g: f[f"gt/{g}/pos"][:] for g in act}
        for t in range(0, len(q), EVERY):
            on = [g for g in act if act[g][t]]
            if len(on) != 1:
                continue
            g = on[0]
            dyn.update(q[t], np.zeros(dyn.n))
            world = {h: s.to_world(dyn.data, dyn.idx)[0] for h, s in surfaces.items()}
            dist = {h: np.min([sdf(world[h], o) for o in obs], axis=0) for h in world}
            for d in NOISE_MM:
                ok = dist[g] < d * 1e-3
                if ok.any():
                    radius[d].append(1e3 * np.linalg.norm(world[g][ok] - pos[g][t], axis=1).max())
                others = [h for h in world if h != g]
                ruled[d].append(np.mean([not (dist[h] < d * 1e-3).any() for h in others]))
    return {f"{d}mm": dict(support_radius_mm_median=float(np.median(radius[d])),
                           support_radius_mm_p90=float(np.percentile(radius[d], 90)),
                           other_groups_ruled_out=float(np.mean(ruled[d])), n_steps=len(ruled[d]))
            for d in NOISE_MM}


if __name__ == "__main__":
    robot, first, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    res = main(robot, first, n)
    print(json.dumps(res, indent=1))
    path = BTP_ROOT / "figures" / "vision_prior_feasibility.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old[robot] = dict(res, episodes=[first, first + n - 1])
    path.write_text(json.dumps(old, indent=1))
