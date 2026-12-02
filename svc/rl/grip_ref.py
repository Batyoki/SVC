"""Reference grip forces for the RL fragility model (svc/rl/grasp_env.py): per robot and object, the summed grip force
(oracle contact forces, 0.1 s EMA, median over the carry) of the gentlest scripted grasp that reliably holds, and of a
full squeeze. The object breaks above k x the gentle reference, k ~ U(break_factor) per episode, so a working grasp
is safe and squeezing harder than needed is not. The physics minimum m g / (2 mu) is no reference: a position-controlled
gripper or hand cannot hold at it (measured 5-18x above it at the gentlest closing that still lifts).

    python -m svc.rl.grip_ref --robot ur5e_leap --episodes 6       # writes data/rl/grip_ref_<robot>.json
"""

from __future__ import annotations

import argparse
import json

import mujoco
import numpy as np

from svc.utils.paths import BTP_ROOT

GENTLE_JAW = 1.5      # gripper: commanded squeeze = this x the minimum per-jaw holding force
FULL_HAND = 1.0       # hand: synergy fully closed (HAND_CLOSED)
FULL_JAW = 0.012      # gripper: jaws commanded fully shut


def path(robot: str):
    return BTP_ROOT / "data" / "rl" / f"grip_ref_{robot}.json"


def load(robot: str) -> dict:
    return json.loads(path(robot).read_text())


def scripted_kw(env, gentle: bool) -> dict:
    """Plan overrides for the scripted grasp on env's current object: gentle (the reference) or a full squeeze."""
    from svc.sim.pick_place import G
    o = env.obj
    if env.hand:
        return dict(hand_s_close=o.hand_close if gentle else max(o.hand_close, FULL_HAND))
    if not gentle:
        return dict(gripper_close=FULL_JAW)
    f = GENTLE_JAW * env.mass * G / (2 * env.mu)
    half = o.size[1] if o.shape == "box" else o.size[0]
    return dict(gripper_close=float(np.clip(half - f / env.kp[-1], FULL_JAW, 0.057)))


def carry_grip(env, ep: int, obj: int, gentle: bool) -> tuple[float, str]:
    from svc.sim.pick_place import PHASES, config_for, plan
    env.reset(seed=ep, options=dict(obj=obj, demo=False, replay=False))
    env.f_break = np.inf
    d, m = env.data, env.model
    pos, _ = env._obj_state()
    cfg = config_for(env.cfg.robot, env.objects[env.k_obj], t_free=0.1, t_weigh=0.1, **scripted_kw(env, gentle))
    qpos, qvel = d.qpos.copy(), d.qvel.copy()
    q_des, phase, _ = plan(cfg, m, d, env.idx, pos[:2], 1.0 / env.cfg.ctrl_hz)
    d.qpos[:], d.qvel[:] = qpos, qvel
    env.idx.set_state(d, q_des[0], np.zeros(env.idx.n))
    mujoco.mj_forward(m, d)
    carry, outcome = [], "plan_end"
    for k in range(len(q_des)):
        _, _, term, trunc, info = env.step(None, q_des=q_des[k])
        if PHASES[phase[k]] == "carry":
            carry.append(env.grip_ema)
        if term or trunc:
            outcome = info.get("outcome", "timeout")
            break
    return (float(np.median(carry)) if carry else 0.0), outcome


def main():
    from svc.rl.grasp_env import GraspEnv, GraspEnvConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="vx300s")
    ap.add_argument("--episodes", type=int, default=6)
    a = ap.parse_args()
    env = GraspEnv(GraspEnvConfig(robot=a.robot, obs="oracle", demo_reset=0.0, horizon_s=30.0), seed=0, grip_ref={})
    out = {}
    for i, k in enumerate(env.objects):
        row = {}
        for gentle in (True, False):
            res = [carry_grip(env, 500 + e, i, gentle) for e in range(a.episodes)]
            held = [f for f, o in res if f > 0.5]          # carried at all (not a few contact flickers)
            row["gentle" if gentle else "full"] = float(np.median(held)) if held else 0.0
            row["placed_" + ("gentle" if gentle else "full")] = sum(o == "placed" for _, o in res) / len(res)
        out[k] = row
        print(a.robot, k, {x: round(v, 2) for x, v in row.items()}, flush=True)
    path(a.robot).parent.mkdir(parents=True, exist_ok=True)
    path(a.robot).write_text(json.dumps(out, indent=1))
    print("wrote", path(a.robot))


if __name__ == "__main__":
    main()
