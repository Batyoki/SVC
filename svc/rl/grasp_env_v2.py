"""GraspEnv / WeightSortEnv with a deterministic reset (audit 2026-11-16, flaw F4).

v1 `GraspEnv.reset` draws its handover-reuse random number only once the handover bank holds eight states, so the
scene sampled for a given reset seed depends on how many episodes the env object has already run. Every v1
evaluation uses the same chunking, so comparisons across observation sets are paired, but a different `--envs` would
silently change the episodes. v2 draws that number on every reset, so the scene is a function of the seed alone.

Everything else is inherited. Scenes differ from v1's for the same seed, so v2 evaluations (svc/rl/eval_v2.py) are
comparable with each other, not with eval.json.
"""

from __future__ import annotations

import mujoco
import numpy as np

from svc.rl.grasp_env import OBJECTS, PARK, G, GraspEnv
from svc.rl.weight_sort_env import WeightSortEnv
from svc.sim.current import ServoSensors
from svc.sim.domain_rand import apply_dr


class DeterministicResetMixin:
    """GraspEnv.reset with the reuse draw made unconditional (one line changed, marked v2)."""

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        cfg, rng, m = self.cfg, self.rng, self.model
        options = options or {}
        demo = options.get("demo", rng.random() < cfg.demo_reset)
        self.case = "handover" if demo else "full"
        bank = self.bank[bool(demo)]
        u = rng.random()                                       # v2: always drawn, whatever the bank holds
        if options.get("replay", True) and "obj" not in options and len(bank) >= 8 and u < cfg.demo_reuse:
            self._restore_snapshot(bank[int(rng.integers(len(bank)))])
            return self._obs(), {}
        self._restore()
        self.dr = apply_dr(m, self.idx, cfg.dr, rng)
        self.k_obj = int(options["obj"]) if "obj" in options else int(rng.integers(len(self.objects)))
        o = OBJECTS[self.objects[self.k_obj]]
        self.obj = o
        b, gid = self.obj_body[self.k_obj], self.obj_geom[self.k_obj]
        self.mass = self._sample_mass(o, rng)
        m.body_mass[b] = self.mass
        m.body_inertia[b] = self.nominal["body_inertia"][b] * self.mass / self.nominal["body_mass"][b]
        self.mu = rng.uniform(*cfg.friction)
        m.geom_friction[gid, 0] = self.mu
        jit = cfg.width_jitter_hand if self.hand else cfg.width_jitter
        self.width = float(options.get("width", 1 + jit * rng.uniform(-1, 1)))
        if o.shape != "sphere":
            m.geom_size[gid, :2 if o.shape == "box" else 1] *= self.width
            m.geom_rbound[gid] *= max(self.width, 1.0)
        h = self.scene_cfg["stand_h"]
        self.tray_top = h + 0.012 + rng.uniform(-cfg.tray_dz, cfg.tray_dz)
        m.body_pos[self.tray_body, 2] = self.tray_top - 0.006
        self.tray_est = self.tray_top + rng.normal(0, cfg.tray_vision_noise)
        self._set_goal()
        f_min = self.mass * G / (2 * self.mu)
        k_break = rng.uniform(*(cfg.break_factor_hand if self.hand else cfg.break_factor))
        ref = self.grip_ref.get(self.objects[self.k_obj], {}).get("gentle", 0.0)
        if ref > 0.5:
            self.f_break = k_break * ref
        else:
            self.f_break = k_break * max(2 * f_min, cfg.hand_break_floor) if self.hand else max(1.5, k_break * f_min)

        d = self.data
        mujoco.mj_resetData(m, d)
        for i, (qa, da) in enumerate(zip(self.obj_qadr, self.obj_dadr)):
            oo = OBJECTS[self.objects[i]]
            d.qpos[qa:qa + 3] = [PARK[0] + 0.3 * i, PARK[1], oo.half_height]
            d.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
        xy = np.asarray(self.scene_cfg["pick_xy"]) + rng.uniform(-cfg.xy_jitter, cfg.xy_jitter, 2)
        yaw = rng.uniform(-0.5, 0.5) if o.shape == "box" else 0.0
        qa = self.obj_qadr[self.k_obj]
        d.qpos[qa:qa + 3] = [xy[0], xy[1], h + o.half_height + 1e-4]
        d.qpos[qa + 3:qa + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.z_rest_pick = h + o.half_height
        from svc.sim.pick_place import _side_frame
        self.R_side = _side_frame(self.scene_cfg["pick_xy"])
        q = self.idx.home_q()
        q[self.grip_cols] = self.grip_open
        self.yaw = 0.0
        radial = np.array([*xy / np.linalg.norm(xy), 0.0])
        start = np.array([*xy, h + 0.17]) if not self.hand else np.array([*xy, h + 0.1]) - 0.15 * radial
        start = start + rng.uniform(-0.02, 0.02, 3)
        for _ in range(60):
            q = self._ik(q, start, self._frame(self.yaw), iters=5)
        self.q_des = q
        self.idx.set_state(d, q, np.zeros(self.idx.n))
        mujoco.mj_forward(m, d)
        self.target = self._ee(q)
        self.grip_cmd = 0.0
        self.sensors = ServoSensors(self.idx, self.dr["kt_true"], rng, self.dr["noise_scale"], realism=cfg.realism,
                                    dt=self.dt)
        self._ctrl(self.q_des)
        self.est.reset(self.idx.q(d), np.zeros(self.idx.n))
        self.t, self.tare, self.tare_n = 0, np.zeros(6), 0
        nf = 6 + (4 if self.hand else 1)
        from svc.rl.svc_channel import N_EXTRA
        self.f_svc_raw, self.f_true = np.zeros(nf), np.zeros(nf)
        self.f_svc = np.zeros(nf + (N_EXTRA if self.svcp is not None else 0))
        if self.svcp is not None:
            self.svcp.reset()
        self.lifted, self.released_on_tray, self.max_grip, self.grip_ema = False, False, 0.0, 0.0
        self.prev_phi = None
        self.grace = 0
        self.taring = False
        self.cam_last = self._obj_state()[0] + rng.normal(0, cfg.vision_noise, 3)
        self._settle(10)
        self.n_bad = d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
        if options.get("replay", True):
            self._demo_prefix(xy, after_tare_only=not demo)
            if "obj" not in options:
                snap = self._snapshot()
                if len(bank) < cfg.demo_bank:
                    bank.append(snap)
                else:
                    bank[int(rng.integers(cfg.demo_bank))] = snap
        return self._obs(), {}


class GraspEnvV2(DeterministicResetMixin, GraspEnv):
    pass


class WeightSortEnvV2(DeterministicResetMixin, WeightSortEnv):
    pass
