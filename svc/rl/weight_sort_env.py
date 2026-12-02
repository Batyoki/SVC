"""Weight sorting: same-looking objects, light or heavy; light ones go on tray A, heavy ones on tray B, 12 cm
further along the carry direction. The camera reports the same (nominal) size and look for both classes, so only
the felt weight tells which tray is right -- the payload estimate of the svc channel, the true wrench of the oracle,
or (for blind / current) a guess, at best 50 %.

Everything else is the grasp task (svc/rl/grasp_env.py): fragile objects of unseen width, uncertain shelf height,
in-hand occlusion; the residual hands may shift their path by up to 12 cm + 7 cm toward tray B. Both trays sit on
the same shelf (same uncertain height). Outcomes: placed (right tray), wrong_bin, crushed, dropped, lost, timeout.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from svc.rl.grasp_env import GraspEnv, GraspEnvConfig
from svc.sim.scenes import Obstacle


@dataclass
class WeightSortConfig(GraspEnvConfig):
    # absolute classes [kg], whatever the object: the gap (2-4 N of weight) is above the svc wrench noise
    # (~1.5 N RMS carried), a relative split (x0.5-0.8 vs x1.5-2) was not on light objects (foam: 0.3 N)
    light: tuple[float, float] = (0.05, 0.12)
    heavy: tuple[float, float] = (0.25, 0.35)          # gripper: its 2-4 N jaws (x mu 0.5-1) slip above ~0.4 kg
    light_hand: tuple[float, float] = (0.10, 0.25)
    heavy_hand: tuple[float, float] = (0.60, 0.90)
    p_heavy: float = 0.5
    bin_gap: float = 0.12                      # [m] tray B centre beyond tray A along pick -> place


class WeightSortEnv(GraspEnv):
    OUTCOMES = ("placed", "wrong_bin", "crushed", "dropped", "lost", "timeout", "unstable")
    SUCCESS = "placed"
    _STATE = GraspEnv._STATE + ("heavy",)

    def __init__(self, cfg: WeightSortConfig | None = None, seed: int = 0, grip_ref=None):
        self.heavy = False
        super().__init__(cfg or WeightSortConfig(), seed, grip_ref)
        c = self.scene_cfg
        self.tray_b_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obstacle_{self.k_tray_b}")
        self.tray_b_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"obstacle_{self.k_tray_b}_geom")
        self.res_bound = self.res_bound + self.cfg.bin_gap * np.abs([*self._dir(), 0.0])

    def _dir(self) -> np.ndarray:
        c = self.scene_cfg
        d = np.asarray(c["place_xy"], float) - np.asarray(c["pick_xy"], float)
        return d / np.linalg.norm(d)

    def _tray_b_xy(self) -> np.ndarray:
        return np.asarray(self.scene_cfg["place_xy"], float) + self.cfg.bin_gap * self._dir()

    def _extra_obstacles(self) -> list:
        c, h = self.scene_cfg, self.scene_cfg["stand_h"]
        xy = self._tray_b_xy()
        n_before = 1 + (2 if h > 0 else 0)
        self.k_tray_b = n_before
        out = [Obstacle("box", [0.06, 0.06, 0.006], [*xy, h + 0.006], rgba=[0.85, 0.45, 0.25, 1])]
        if h > 0:
            out.append(Obstacle("box", [0.045, 0.045, h / 2], [*xy, h / 2], rgba=[0.55, 0.53, 0.5, 1]))
        return out

    def _sample_mass(self, o, rng) -> float:
        self.heavy = bool(rng.random() < self.cfg.p_heavy)
        c = self.cfg
        lo_hi = ((c.heavy_hand if self.heavy else c.light_hand) if self.hand else (c.heavy if self.heavy else c.light))
        return float(rng.uniform(*lo_hi))

    def _set_goal(self) -> None:
        # tray B on the same (uncertain-height) shelf as tray A
        self.model.body_pos[self.tray_b_body, 2] = self.model.body_pos[self.tray_body, 2] \
            if hasattr(self, "tray_b_body") else self.model.body_pos[self.tray_body, 2]
        if self.heavy:
            self.goal_xy, self.goal_geom = self._tray_b_xy(), self.tray_b_geom
        else:
            self.goal_xy, self.goal_geom = np.asarray(self.scene_cfg["place_xy"], float), self.tray_geom

    def _reward_done(self, objf: dict):
        obs, r, done, trunc, info = super()._reward_done(objf)
        if info.get("outcome") == "lost":
            # released over the other tray, low enough to stand on it: the wrong bin, not a drop en route
            pos, _ = self._obj_state()
            other = (np.asarray(self.scene_cfg["place_xy"], float) if self.heavy else self._tray_b_xy())
            if np.linalg.norm(pos[:2] - other) < 0.06 and pos[2] - (self.tray_top + self.obj.half_height) < 0.03:
                info["outcome"] = "wrong_bin"
        if done or trunc:
            info["metrics"] = dict(heavy=float(self.heavy), sorted=float(info.get("outcome") == "placed"))
        return obs, r, done, trunc, info
