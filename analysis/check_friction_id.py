"""Check online friction identification against the true domain-randomised friction, and size the remaining
error terms on contact-free steps (k_t mismatch, which nothing identifies).

python analysis/check_friction_id.py vx300s probe_vx300s 100 20
"""

import sys
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from svc.data.episode_store import read_episode
from svc.estimator.dynamics import NominalDynamics
from svc.estimator.svc_estimator import SVCEstimator
from svc.robots.spec import load_robot_spec
from svc.utils.config import estimator_config
from svc.utils.paths import CONFIG_DIR, DATA_DIR

robot, task, off, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
spec = load_robot_spec(robot)
cfg = estimator_config(OmegaConf.load(CONFIG_DIR / "estimator" / f"{robot}.yaml"), DATA_DIR / "calib" / f"{robot}.yaml")
dyn = NominalDynamics(spec)
A, dofs, m = dyn.idx.A, dyn.idx.dofs, dyn.model
# reduced-coordinate friction of coupled joints (VX300s jaws: right = -left): Coulomb sums |A|, viscous sums A²
def reduce_fc(fc):
    return np.abs(A).T @ fc


def reduce_b(b):
    return (A ** 2).T @ b


fc_nom, b_nom = reduce_fc(m.dof_frictionloss[dofs]), reduce_b(m.dof_damping[dofs])
kt_nom = np.asarray(spec.current.kt, float)
rows = []
for f in sorted(Path(DATA_DIR / "probe" / robot).glob("ep_*.h5"))[off:off + n]:
    a, at = read_episode(f, keys=["q", "qd", "current", "tau_ext", "tau_motor"])
    dr = at["dr"]
    fc_true = reduce_fc(m.dof_frictionloss[dofs] * np.array(dr["frictionloss"]))
    b_true = reduce_b(m.dof_damping[dofs] * np.array(dr["damping"]))
    quiet = np.all(np.abs(a["tau_ext"]) < 1e-9, 1)
    est = SVCEstimator(spec, cfg, at["dt"], dynamics=dyn)
    est.reset(a["q"][0], a["qd"][0])
    for q, qd, i, fr in zip(a["q"], a["qd"], a["current"], quiet):
        est.residual(q, qd, i, bool(fr))
    th = est.friction.theta
    kt_err = np.abs(a["tau_motor"][quiet] * (kt_nom / np.array(dr["kt_true"]) - 1)).std(0)
    rows.append(dict(dfc_true=fc_true - fc_nom, dfc_id=th[:, 0], db_true=b_true - b_nom, db_id=th[:, 1],
                     n_upd=est.friction.n_updates, kt_err=kt_err))
J = spec.reduced_joints
R = {k: np.array([r[k] for r in rows]) for k in rows[0]}
print(f"{'joint':<16}{'fc_nom':>8}{'b_nom':>8}  {'corr(dfc)':>9}{'rmse dfc':>9}{'|dfc| true':>11}  "
      f"{'corr(db)':>9}{'rmse db':>8}{'|db| true':>10}  {'kt err std':>11}{'updates':>9}")
for j, name in enumerate(J):
    def c(x, y):
        return np.corrcoef(x, y)[0, 1] if x.std() > 1e-9 and y.std() > 1e-9 else float("nan")
    print(f"{name:<16}{fc_nom[j]:>8.3f}{b_nom[j]:>8.3f}  {c(R['dfc_true'][:, j], R['dfc_id'][:, j]):>9.2f}"
          f"{np.sqrt(np.mean((R['dfc_true'][:, j] - R['dfc_id'][:, j]) ** 2)):>9.3f}{np.abs(R['dfc_true'][:, j]).mean():>11.3f}  "
          f"{c(R['db_true'][:, j], R['db_id'][:, j]):>9.2f}{np.sqrt(np.mean((R['db_true'][:, j] - R['db_id'][:, j]) ** 2)):>8.3f}"
          f"{np.abs(R['db_true'][:, j]).mean():>10.3f}  {R['kt_err'][:, j].mean():>11.3f}{int(R['n_upd'][:, j].mean()):>9}")
print("sigma_r moving (calib):", np.round(cfg.sigma_r, 3))
