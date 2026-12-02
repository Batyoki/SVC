"""Force-controlled wiping: press on a plate at a target normal force F* (5-15 N, given) while sweeping 18 cm
along it. The plate's height (±3 cm) and tilt (±5°) are unknown (camera: 2 cm noise on the height), so only the
felt contact force tells how hard the tool presses; vision and joint positions alone cannot hold the force band.

ViperX with the gripper (closed jaws, top-down) or the LEAP hand (palm down, closed); not the UR5e (see __init__). The policy moves the tool freely (Cartesian steps,
no residual plan). Coverage = share of 1 cm strips along the sweep passed while the force was within ±25 % of F*.
Outcomes: wiped (coverage >= 80 %), pressed_hard (contact force > max(3 F*, 40 N) over 0.25 s: damage), timeout
(coverage < 80 % when time is up). Metrics: coverage, relative force RMS error in contact, contact share.
"""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import mujoco
import numpy as np

from svc.rl.grasp_env import PARK, GraspEnv, GraspEnvConfig, _down_frame
from svc.sim.pick_place import OBJECTS
from svc.sim.scenes import Obstacle

N_STRIPS = 18


@dataclass
class WipeConfig(GraspEnvConfig):
    plate_dz: float = 0.03
    plate_tilt: float = np.deg2rad(5.0)
    plate_vision_noise: float = 0.02
    force_range: tuple[float, float] = (5.0, 15.0)
    band: float = 0.25
    sweep: float = 0.18
    step_pos: float = 0.006
    horizon_s: float = 10.0
    demo_reset: float = 0.0
    residual_hand: bool = False
    width_jitter: float = 0.0
    width_jitter_hand: float = 0.0
    objects: tuple[str, ...] | None = ("foam_cube",)            # unused (parked); the base env needs one


def _quat_xy(ax: float, ay: float) -> np.ndarray:
    qx = np.array([np.cos(ax / 2), np.sin(ax / 2), 0, 0])
    qy = np.array([np.cos(ay / 2), 0, np.sin(ay / 2), 0])
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, qy, qx)
    return out


class WipeEnv(GraspEnv):
    OUTCOMES = ("wiped", "pressed_hard", "timeout", "unstable")
    SUCCESS = "wiped"
    _STATE = GraspEnv._STATE + ("f_target", "plate_top", "plate_est", "strips", "f_ema", "n_contact", "err2",
                                "peak_f", "plate_n")

    def __init__(self, cfg: WipeConfig | None = None, seed: int = 0, grip_ref=None):
        cfg = cfg or WipeConfig()
        # the UR5e's stiff position servos give ~37 N within 1 mm of contact (0.1-0.2 x gains: 37-82 mm tracking
        # error, erratic force): a 5-15 N band is not holdable at 20 Hz without impedance control, so no UR5e here
        assert cfg.robot != "ur5e_leap", "wipe: ViperX only (vx300s, vx300s_leap)"
        self.f_target = 10.0
        super().__init__(cfg, seed, grip_ref if grip_ref is not None else {})
        m = self.model
        self.plate_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"obstacle_{self.k_plate}")
        self.plate_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"obstacle_{self.k_plate}_geom")
        self.robot_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in self.idx.robot_bodies}
        self.n_obs += 1                                            # + target force
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (self.n_obs,), np.float32)

    def _center(self) -> np.ndarray:
        # ViperX (gripper or LEAP): the sweep x = 0.27..0.45 stays well inside its reach (0.55 +- 0.09 did not)
        return np.array([0.36 if self.cfg.robot == "vx300s" else 0.40, 0.0])

    def _extra_obstacles(self) -> list:
        n0 = 1 + (2 if self.scene_cfg["stand_h"] > 0 else 0)
        self.k_plate = n0
        c = self._center()
        return [Obstacle("box", [0.14, 0.08, 0.01], [*c, self._plate_h0() - 0.01], rgba=[0.75, 0.75, 0.7, 1],
                         friction=0.4)]

    def _plate_h0(self) -> float:
        return self.scene_cfg["stand_h"] + 0.06

    def _frame(self, yaw: float) -> np.ndarray:
        if self.hand:                                              # palm down, fingers along the sweep
            t = np.array([1.0, 0.0, 0.0])
            z = np.array([0.0, 0.0, 1.0])
            return np.stack([t, np.cross(z, t), z], axis=1)
        return _down_frame((1.0, 0.0))

    def _set_goal(self) -> None:
        self.goal_xy, self.goal_geom = self._center(), getattr(self, "plate_geom", -1)

    def reset(self, *, seed=None, options=None):
        options = dict(options or {})
        options["replay"] = False
        super().reset(seed=seed, options=options)
        cfg, rng, m, d = self.cfg, self.rng, self.model, self.data
        qa = self.obj_qadr[self.k_obj]                             # the base env's object: out of the way
        d.qpos[qa:qa + 3] = [PARK[0], PARK[1] + 1.0, 0.05]
        self.plate_top = self._plate_h0() + rng.uniform(-cfg.plate_dz, cfg.plate_dz)
        ax, ay = rng.uniform(-cfg.plate_tilt, cfg.plate_tilt, 2)
        m.body_pos[self.plate_body] = [*self._center(), self.plate_top - 0.01]
        m.body_quat[self.plate_body] = _quat_xy(ax, ay)
        self.plate_n = np.array([np.sin(ay), -np.sin(ax), np.cos(ax) * np.cos(ay)])
        self.plate_est = self.plate_top + rng.normal(0, cfg.plate_vision_noise)
        self.f_target = float(rng.uniform(*cfg.force_range))
        # start above the sweep's start, 4-7 cm over the estimated plate
        c = self._center()
        start = np.array([c[0] - cfg.sweep / 2, c[1], self.plate_est + rng.uniform(0.04, 0.07)])
        q = self.q_des.copy()
        q[self.grip_cols] = self.grip_closed
        self.grip_cmd = 1.0
        for _ in range(80):
            q = self._ik(q, start, self._frame(0.0), iters=5)
        self.q_des = q
        self.idx.set_state(d, q, np.zeros(self.idx.n))
        mujoco.mj_forward(m, d)
        self.target = self._ee(q)
        self._ctrl(self.q_des)
        self.est.reset(self.idx.q(d), np.zeros(self.idx.n))
        if self.svcp is not None:
            self.svcp.reset()
        self.t, self.tare, self.tare_n = 0, np.zeros(6), 0
        self._settle(20)                                           # 1 s: settle and tare in the start pose
        self.n_bad = d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
        self.strips = np.zeros(N_STRIPS, bool)
        self.f_ema, self.n_contact, self.err2, self.peak_f = 0.0, 0, 0.0, 0.0
        self.prev_phi, self.grace = None, 0
        return self._obs(), {}

    def _goal_obs(self) -> np.ndarray:
        return np.array([*self._center(), getattr(self, "plate_est", 0.0)])

    def _obs(self) -> np.ndarray:
        return np.concatenate([super()._obs(), [self.f_target / 10.0]]).astype(np.float32)

    def _plate_force(self) -> float:
        m, d, f6, tot = self.model, self.data, np.zeros(6), 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if (c.geom1 == self.plate_geom and c.geom2 in self.robot_geoms) or \
                    (c.geom2 == self.plate_geom and c.geom1 in self.robot_geoms):
                mujoco.mj_contactForce(m, d, i, f6)
                tot += abs(f6[0])
        return tot

    def _reward_done(self, objf: dict):
        cfg, rw = self.cfg, self.rw
        r, done, info = -rw.time_cost, False, {}
        if self.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > self.n_bad:
            info.update(outcome="unstable", obj="plate")
            return self._obs(), 0.0, False, True, info
        F, Ft = self._plate_force(), self.f_target
        self.f_ema = 0.8 * self.f_ema + 0.2 * F
        self.peak_f = max(self.peak_f, self.f_ema)
        ee = self.data.site_xpos[self.site]
        c = self._center()
        # height of the tool over the (tilted) plate surface below it
        p0 = np.array([*c, self.plate_top])
        gap = float((ee - p0) @ self.plate_n)
        phi = 1.0 - np.tanh(20 * max(gap, 0.0))                    # approach the surface
        if self.prev_phi is not None:
            r += rw.shaping * (rw.gamma * phi - self.prev_phi)
        self.prev_phi = phi
        contact = F > 0.5
        if contact:
            e = (F - Ft) / Ft
            self.n_contact += 1
            self.err2 += e * e
            r -= 0.5 * min(abs(e), 2.0) * (2.0 if rw.impact else 1.0)
            if abs(e) < cfg.band:
                k = int((ee[0] - (c[0] - cfg.sweep / 2)) / cfg.sweep * N_STRIPS)
                if 0 <= k < N_STRIPS and not self.strips[k]:
                    self.strips[k] = True
                    r += rw.place / N_STRIPS
        if rw.dense_dist:
            r -= rw.dense_dist * abs(gap)
        cover = float(self.strips.mean())
        if self.f_ema > max(3 * Ft, 40.0):
            r, done, info["outcome"] = r - rw.crush, True, "pressed_hard"
        elif cover >= 1.0:
            done, info["outcome"] = True, "wiped"
        truncated = (not done) and self.t >= cfg.horizon_s * cfg.ctrl_hz
        if truncated:
            info["outcome"] = "wiped" if cover >= 0.8 else "timeout"
        if done or truncated:
            info.update(obj="plate", mass=0.0, max_grip=self.peak_f, f_break=max(3 * Ft, 40.0),
                        metrics=dict(coverage=cover, contact_share=self.n_contact / max(1, self.t),
                                     force_rel_rmse=float(np.sqrt(self.err2 / max(1, self.n_contact))),
                                     f_target=Ft, peak_force=self.peak_f))
        return self._obs(), float(r), done, truncated, info
