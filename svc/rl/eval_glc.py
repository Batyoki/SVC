"""Scripted pick-and-place episodes with different grip controllers (ViperX gripper, CPU, eval only): does sensorless
grip-load coupling (svc/rl/glc.py) cut crushing and slipping?

Controllers (the arm always follows the same scripted plan, svc/sim/pick_place.plan; only the jaw command differs):
  pos_oracle   the env's scripted gentle grasp: jaw position set for 1.5 x m g / (2 μ) with the TRUE mass and friction
               (the reference the fragility model is built on; an oracle-tuned position grip)
  pos_fixed    the same position grasp tuned for the task's prior (heaviest class, lowest friction): what a fixed grip
               without force sensing has to do
  glc          grip-load coupling from motor current (svc channel), full: feedforward, risk-optimal, relaxation, reflex
  glc_oracle   the same controller on true grip force, mass and friction (upper bound)
  glc_noff, glc_norisk, glc_norelax, glc_noreflex     ablations

Pouring (--pour R): from the start of the carry the object's mass grows at R x its initial mass per second, up to
--pour-max x (the analogue of Current as Touch's bottle-holding test: water poured into a held bottle).

    python -m svc.rl.eval_glc --ctrl glc --task weight_sort --realism clean --range train --n 100
    python -m svc.rl.eval_glc --summary                 # table over every file in data/glc/

Outcomes: crushed (grip above the break threshold), lost (slipped / fell en route), held (carried to the release:
placed, wrong_bin, dropped -- the release height is the plan's, not the grip's), timeout.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
from collections import Counter

import numpy as np

from svc.utils.paths import BTP_ROOT

OUT = BTP_ROOT / "data" / "glc"
CTRLS = ("pos_oracle", "pos_fixed", "glc", "glc_oracle", "glc_noff", "glc_norisk", "glc_norelax", "glc_noreflex",
         "glc_prior")


def make_env(ctrl: str, task: str, realism: str, rng_name: str, seed: int = 0, robot: str = "vx300s"):
    from svc.rl import glc as G_, tasks
    from svc.rl.eval_lockin import LADDER
    from svc.rl.eval_ood_mass import RANGES
    from svc.sim.current import RealismConfig
    Env, Cfg = tasks.classes(task)
    kw = dict(demo_reuse=0.0, realism=RealismConfig(**LADDER[realism]))
    if robot == "vx300s":
        kw["residual_gripper"] = True
    if task == "weight_sort":
        kw.update(RANGES[rng_name] or {})
    if ctrl.startswith("pos"):
        return tasks.make(task, robot, "svc", seed, **kw)
    over = {"glc": {}, "glc_oracle": dict(source="oracle"), "glc_noff": dict(feedforward=False),
            "glc_norisk": dict(risk=False), "glc_norelax": dict(relax=False), "glc_noreflex": dict(reflex=False),
            "glc_prior": dict(load_phase=False)}[ctrl]
    m_prior = 0.35 if task == "weight_sort" else 0.56     # heaviest expected object (grasp: soda can x 1.6)
    if task == "weight_sort" and rng_name == "heavy_heavier":
        m_prior = 0.35                                    # the prior stays the training one: OOD is the test
    cfg = G_.GLCConfig(m_prior=m_prior, **over)
    return G_.make(Env, Cfg, robot, seed, obs="svc", glc=cfg, **kw)


def fixed_close(env, m_prior: float, mu_lo: float) -> float:
    from svc.rl.grip_ref import FULL_JAW, GENTLE_JAW
    from svc.sim.pick_place import G
    o = env.obj
    f = GENTLE_JAW * m_prior * G / (2 * mu_lo)
    half = (o.size[1] if o.shape == "box" else o.size[0]) * getattr(env, "width", 1.0)
    return float(np.clip(half - f / env.kp[-1], FULL_JAW, 0.057))


def episode(env, ctrl: str, seed: int, pour: float, pour_max: float, m_prior: float, hold: float = 0.0) -> dict:
    from svc.sim.pick_place import PHASES
    env.reset(seed=seed, options=dict(demo=False))
    col = int(env.grip_cols[0])
    b = env.obj_body[env.k_obj]
    m0, inertia0 = float(env.model.body_mass[b]), env.model.body_inertia[b].copy()
    close = fixed_close(env, m_prior, 0.5) if ctrl == "pos_fixed" else None
    info, grips, poured = {}, [], False
    ks = list(range(int(env.plan_k) + 1, len(env.plan_q)))
    if hold > 0:                       # hold test: stop at the first weigh step, hold still there for `hold` seconds
        kw = next((k for k in ks if PHASES[int(env.plan_phase[k])] == "weigh"), ks[-1])
        ks = [k for k in ks if k < kw] + [kw] * int(hold * env.cfg.ctrl_hz)
    held_through = None
    for j, kk in enumerate(ks):
        ph = PHASES[int(env.plan_phase[kk])]
        q = env.plan_q[kk].copy()
        if close is not None and q[col] < env.grip_open[0] - 1e-3:
            q[col] = close
        if hasattr(env, "glc"):
            env.glc_phase, env.glc_k = ph, kk
        if pour > 0 and ph in (("weigh",) if hold > 0 else ("carry", "weigh", "lower")):
            fac = min(pour_max, env.model.body_mass[b] / m0 + pour / env.cfg.ctrl_hz)
            env.model.body_mass[b] = m0 * fac
            env.model.body_inertia[b] = inertia0 * fac
            env.mass, poured = m0 * fac, True
        _, _, te, tr, info = env.step(None, q_des=q)
        if ph in ("carry", "weigh"):
            grips.append(float(env.grip_ema))
        if te or tr:
            break
    end_phase = ph
    out = info.get("outcome", "timeout")
    if hold > 0 and out == "timeout" or (hold > 0 and not (te or tr)):
        pos, _ = env._obj_state()
        out = "held" if pos[2] > env.z_rest_pick + 0.02 else "lost"   # still up in the hand after the hold
    return dict(seed=seed, outcome=out, held=out in ("placed", "wrong_bin", "dropped", "held"),
                mass0=m0, mass=float(env.mass), mu=float(env.mu), f_break=float(env.f_break),
                f_min=float(env.mass * 9.81 / (2 * env.mu)), grip_carry=float(np.median(grips)) if grips else np.nan,
                slips=int(getattr(env, "glc_slips", 0)), mu_hat=float(getattr(env, "glc_mu", np.nan)), poured=poured, end_phase=end_phase,
                max_grip=float(info.get("max_grip", np.nan)))


def run(a) -> None:
    env = make_env(a.ctrl, a.task, a.realism, a.range, robot=a.robot)
    m_prior = 0.35 if a.task == "weight_sort" else 0.56
    rows = []
    for k in range(a.seed0, a.seed0 + a.n):
        r = episode(env, a.ctrl, k, a.pour, a.pour_max, m_prior, a.hold)
        rows.append(r)
        print(a.ctrl, k, r["outcome"], f"m={r['mass']:.3f} mu={r['mu']:.2f} grip={r['grip_carry']:.2f} "
              f"fmin={r['f_min']:.2f} break={r['f_break']:.2f} slips={r['slips']} mu_hat={r['mu_hat']:.2f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = ("" if a.robot == "vx300s" else a.robot + "_") + f"{a.task}_{a.ctrl}_{a.realism}_{a.range}_pour{a.pour:g}" + (f"_hold{a.hold:g}" if a.hold else "") + f"_{a.seed0}"
    (OUT / f"{tag}.json").write_text(json.dumps(rows, indent=1))


def summary() -> None:
    import glob
    print(f"{'file':62s} {'n':>4s} {'held':>5s} {'crush':>6s} {'lost':>5s} {'tmo':>5s} {'grip/brk':>8s}")
    for f in sorted(glob.glob(str(OUT / "*.json"))):
        rows = json.load(open(f))
        c = Counter(r["outcome"] for r in rows)
        n = len(rows)
        held = sum(r["held"] for r in rows) / n
        gb = np.nanmedian([r["grip_carry"] / r["f_break"] for r in rows])
        print(f"{os.path.basename(f)[:-5]:62s} {n:4d} {held:5.2f} {c['crushed'] / n:6.2f} {c['lost'] / n:5.2f} "
              f"{c['timeout'] / n:5.2f} {gb:8.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctrl", default="glc", choices=CTRLS)
    ap.add_argument("--task", default="weight_sort", choices=["weight_sort", "grasp"])
    ap.add_argument("--realism", default="clean")
    ap.add_argument("--range", default="train")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=20000)
    ap.add_argument("--pour", type=float, default=0.0)
    ap.add_argument("--pour-max", type=float, default=2.0)
    ap.add_argument("--robot", default="vx300s")
    ap.add_argument("--hold", type=float, default=0.0, help="hold test: seconds held still at the weigh pose")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    summary() if a.summary else run(a)


if __name__ == "__main__":
    main()
