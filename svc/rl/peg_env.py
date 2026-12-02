"""Peg-in-hole insertion with the ViperX 300 s gripper (the classic wrist-F/T task).

The scripted pick (svc/sim/pick_place.plan) grasps a cylinder peg (r = 22 mm, 8 cm long) and carries it over the
hole; the policy takes over there (always holding the peg) and must insert it 2 cm deep. The hole is square with
1.5 mm side clearance in a 3 cm block; its position is uncertain by ±5 mm and the camera reports it with 3 mm noise,
so the peg usually lands on the rim. Feeling that (the wrist force tilts and rises; the peg's contact moments point
toward the hole) and sliding in without jamming is where force sensing helps; a blind policy can only search.
Fine Cartesian steps (4 mm per control step). Jamming (peg-block contact force above 25 N, 0.5 s average) breaks the
episode, as does dropping the peg.

Outcomes: inserted, jammed, lost, timeout. Metrics: steps to insert, peak contact force.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from svc.rl.grasp_env import GraspEnv, GraspEnvConfig
from svc.sim.pick_place import G, OBJECTS, PickObject
from svc.sim.scenes import Obstacle

# r = 22 mm: the jaws close to 12 mm half-width at most and squeeze with the servo's 300 N/m, so the grip is
# 300 N/m x (r - 12 mm): 22 mm gives ~3 N per jaw like the other gripper objects (12 mm: 0.65 N, slipped; 9 mm: no
# contact at all)
OBJECTS.setdefault("peg", PickObject("peg (cylinder)", "cylinder", [0.022, 0.04], 0.08, 1.0, [0.9, 0.75, 0.3, 1]))


@dataclass
class PegInsertConfig(GraspEnvConfig):
    objects: tuple[str, ...] | None = ("peg",)
    clearance: float = 0.0015       # [m] hole half-width - peg radius
    block_h: float = 0.03           # [m] hole depth / block height
    block_half: float = 0.05        # [m] block half-size
    hole_jitter: float = 0.005      # [m] uniform ± on the hole position
    hole_vision_noise: float = 0.003
    insert_depth: float = 0.02      # [m] peg bottom this far below the block top = inserted
    jam_force: float = 25.0         # [N] peg-block contact force (0.5 s average) above this = jammed
    step_pos: float = 0.004
    horizon_s: float = 12.0
    width_jitter: float = 0.0
    mass_scale: tuple[float, float] = (1.0, 1.0)
    friction: tuple[float, float] = (0.6, 1.0)
    tray_dz: float = 0.0
    tray_vision_noise: float = 0.0


class PegInsertEnv(GraspEnv):
    OUTCOMES = ("inserted", "jammed", "lost", "timeout", "unstable")
    SUCCESS = "inserted"
    _STATE = GraspEnv._STATE + ("hole_xy", "hole_est", "jam_ema", "peak_f", "rel0")

    def __init__(self, cfg: PegInsertConfig | None = None, seed: int = 0, grip_ref=None):
        cfg = cfg or PegInsertConfig()
        assert "leap" not in cfg.robot, "peg insertion is a gripper task (vx300s)"
        self.hole_xy = np.zeros(2)
        super().__init__(cfg, seed, grip_ref if grip_ref is not None else {})
        m = self.model
        self.wall_bodies = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"obstacle_{k}") for k in self.k_walls]
        self.wall_geoms = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"obstacle_{k}_geom") for k in self.k_walls}

    def _extra_obstacles(self) -> list:
        c, cfg = self.scene_cfg, self.cfg
        cx, cy = c["place_xy"]
        hw = OBJECTS["peg"].size[0] + cfg.clearance
        H, B = cfg.block_h, cfg.block_half
        t = (B - hw) / 2
        col = [0.45, 0.45, 0.5, 1]
        walls = [Obstacle("box", [t, B, H / 2], [cx + hw + t, cy, H / 2], rgba=col),
                 Obstacle("box", [t, B, H / 2], [cx - hw - t, cy, H / 2], rgba=col),
                 Obstacle("box", [hw, t, H / 2], [cx, cy + hw + t, H / 2], rgba=col),
                 Obstacle("box", [hw, t, H / 2], [cx, cy - hw - t, H / 2], rgba=col)]
        n0 = 1 + (2 if c["stand_h"] > 0 else 0)
        self.k_walls = list(range(n0, n0 + 4))
        return walls

    def _set_goal(self) -> None:
        cfg, rng, m = self.cfg, self.rng, self.model
        m.body_pos[self.tray_body, :2] = [2.5, -2.5]               # no tray in this task
        shift = rng.uniform(-cfg.hole_jitter, cfg.hole_jitter, 2)
        for b in getattr(self, "wall_bodies", []):
            m.body_pos[b, :2] = self.nominal["body_pos"][b, :2] + shift
        self.hole_xy = np.asarray(self.scene_cfg["place_xy"], float) + shift
        self.hole_est = self.hole_xy + rng.normal(0, cfg.hole_vision_noise, 2)
        self.goal_xy, self.goal_geom = self.hole_xy, -1
        self.jam_ema, self.peak_f, self.rel0 = 0.0, 0.0, None
        self.f_break = np.inf

    def _goal_obs(self) -> np.ndarray:
        return np.array([*self.hole_est, self.cfg.block_h])

    def _handover_k(self, after_tare: int, lower: int, after_tare_only: bool, rng, lift=None) -> int:
        return lower - 1                                           # always holding the peg, above the hole

    def _peg_bottom(self):
        b = self.obj_body[self.k_obj]
        R = self.data.xmat[b].reshape(3, 3)
        return self.data.xpos[b] - OBJECTS["peg"].size[1] * R[:, 2], R[:, 2]

    def _block_force(self) -> float:
        m, d, f6, gid, tot = self.model, self.data, np.zeros(6), self.obj_geom[self.k_obj], 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if (c.geom1 == gid and c.geom2 in self.wall_geoms) or (c.geom2 == gid and c.geom1 in self.wall_geoms):
                mujoco.mj_contactForce(m, d, i, f6)
                tot += abs(f6[0])
        return tot

    def _reward_done(self, objf: dict):
        cfg, rw = self.cfg, self.rw
        r, done, info = -rw.time_cost, False, {}
        if self.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > self.n_bad:
            info.update(outcome="unstable", obj="peg", mass=self.mass)
            return self._obs(), 0.0, False, True, info
        bottom, axis = self._peg_bottom()
        d_xy = float(np.linalg.norm(bottom[:2] - self.hole_xy))
        hw = OBJECTS["peg"].size[0] + cfg.clearance
        depth = cfg.block_h - bottom[2]                            # > 0: below the block top
        F = self._block_force()
        self.jam_ema = 0.9 * self.jam_ema + 0.1 * F
        self.peak_f = max(self.peak_f, self.jam_ema)
        # held: the peg stays where the jaws took it (within 3 cm); a one-step contact flicker is not a drop
        rel = self._obj_state()[0] - self.data.site_xpos[self.site]
        if self.rel0 is None:
            self.rel0 = rel.copy()
        held = float(np.linalg.norm(rel - self.rel0)) < 0.03
        # potential: over the hole, then down into it
        phi = 1.0 - np.tanh(20 * d_xy) + (2.0 * np.clip(depth / cfg.insert_depth, 0, 1) if d_xy < hw else 0.0)
        if self.prev_phi is not None:
            r += rw.shaping * (rw.gamma * phi - self.prev_phi)
        self.prev_phi = phi
        if rw.dense_dist:
            r -= rw.dense_dist * (d_xy + max(0.0, cfg.insert_depth - depth))
        if rw.impact:
            r -= rw.impact * min(F, 50.0) / 10.0
        if d_xy < hw and depth > cfg.insert_depth:
            r, done, info["outcome"] = r + rw.place, True, "inserted"
        elif self.jam_ema > cfg.jam_force and self.grace == 0:
            r, done, info["outcome"] = r - rw.crush, True, "jammed"
        elif not held and not (d_xy < hw and depth > 0):
            r, done, info["outcome"] = r - rw.lost, True, "lost"
        self.grace = max(0, self.grace - 1)
        truncated = (not done) and self.t >= cfg.horizon_s * cfg.ctrl_hz
        if truncated:
            info["outcome"] = "timeout"
        if done or truncated:
            info.update(obj="peg", mass=self.mass, max_grip=self.peak_f, f_break=cfg.jam_force,
                        metrics=dict(peak_force=self.peak_f, steps=float(self.t),
                                     inserted=float(info["outcome"] == "inserted"),
                                     hole_err_mm=1000 * float(np.linalg.norm(self.hole_est - self.hole_xy))))
        return self._obs(), float(r), done, truncated, info

    def step(self, action, q_des=None, check: bool = True):
        """The peg stays held: the yaw and grip actions are ignored (grip held closed)."""
        if action is not None:
            action = np.array(action, float, copy=True)
            action[3], action[4] = 0.0, 1.0
        return super().step(action, q_des=q_des, check=check)
