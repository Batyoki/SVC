"""Online SVC for LIBERO evaluation rollouts (svc-libero env).

LIBERO evaluates a policy by running it in OffScreenRenderEnv, so a policy trained on a condition's
re-rendered demos must see the same condition live. SVCRenderEnv logs the servo signals at every physics
step, runs the estimator exactly as `libero_replay estimate` does offline (residual every physics step,
localisation once per policy step), and draws the condition into the camera images (or appends its state).

    SVC_CONDITION=svc_posterior SVC_CALIB=data/calib/panda_libero_libero_object.yaml python -m svc.libero_train ...
"""

from __future__ import annotations

import os

import numpy as np
from libero.libero.envs import OffScreenRenderEnv

from svc.data.libero_replay import CAMERAS, libero_estimator_config, osc_mismatch
from svc.data.robosuite_adapter import RobosuiteLogger, nominal_from_env
from svc.estimator.svc_estimator import SVCEstimator
from svc.render.camera import mujoco_camera
from svc.render.conditions import render_condition
from svc.render.overlay import OverlayStyle
from svc.robots.spec import load_robot_spec

OBS_KEYS = {"agentview_rgb": "agentview_image", "eye_in_hand_rgb": "robot0_eye_in_hand_image"}


class SVCRenderEnv(OffScreenRenderEnv):
    def __init__(self, condition: str | None = None, calib: str | None = None, **kwargs):
        super().__init__(**kwargs)
        self.condition = condition or os.environ.get("SVC_CONDITION", "plain")
        self.spec = load_robot_spec("panda_libero")
        self.cfg = libero_estimator_config(calib or os.environ["SVC_CALIB"])
        self._est, self._logger = None, None
        self.rng = np.random.default_rng(int(os.environ.get("SVC_SEED", "0")))
        # must match the style the condition's training images were rendered with (render --arrow-max-frac)
        frac = os.environ.get("SVC_ARROW_MAX_FRAC")
        self.style = OverlayStyle(arrow_max_frac=float(frac) if frac else None)

    # ---------------------------------------------------------------- episode start
    def _start(self) -> None:
        rs = self.env
        if self._logger is not None:
            self._logger.close()
        self._logger = RobosuiteLogger(rs, self.spec, self.rng, decimation=1)
        if self._est is None:  # the robot model does not change between episodes: build surfaces once
            self._est = SVCEstimator(self.spec, self.cfg, self._logger.dt, dynamics=nominal_from_env(self.spec, rs))
        first = self._logger.read()
        self._est.reset(first["q"], first["qd"])
        self._last = first
        self._consume([first])

    def _consume(self, rows) -> None:
        for row in rows:
            self._est.step(row["q"], row["qd"], row["current"])
            self._last = row

    def reset(self):
        obs = super().reset()
        self._start()
        return self._render(obs)

    def set_init_state(self, init_state):
        obs = super().set_init_state(init_state)
        self._start()
        return self._render(obs)

    def step(self, action):
        obs, reward, done, info = super().step(action)
        rows, self._logger.log = self._logger.log, []
        self._consume(rows)
        return self._render(obs), reward, done, info

    def close(self):
        if self._logger is not None:
            self._logger.close()
        super().close()

    # ---------------------------------------------------------------- drawing
    def _frame(self) -> dict:
        row, est = self._last, self._est
        keys = ["p_contact", "mean", "cov", "cov_crlb", "map_point", "force"]
        return dict(est={g: {k: np.copy(getattr(e, k)) for k in keys} for g, e in est.est.items()},
                    gt={g: dict(active=bool(row["gt"][g]["active"]), pos=row["gt"][g]["pos"],
                                force=row["gt"][g]["force"]) for g in est.est},
                    ee=row["ee"],
                    state=dict(current=row["current"], residual=est.observer.out.copy(), q_des=row["q"], q=row["q"],
                               ec2c=osc_mismatch(self.env)))

    def _render(self, obs: dict) -> dict:
        if self.condition == "plain":
            return obs
        rs = self.env
        model, data = rs.sim.model._model, rs.sim.data._data
        frame = self._frame()
        for key, cname in CAMERAS.items():
            img = obs[OBS_KEYS[key]]
            cam = mujoco_camera(model, data, cname, img.shape[1], img.shape[0])
            drawn, extra = render_condition(self.condition, img[::-1].copy(), cam, frame, self.style)  # flipped
            obs[OBS_KEYS[key]] = drawn[::-1].copy()
            if key == "agentview_rgb" and len(extra):
                obs["svc_state"] = extra.astype(np.float32)
        return obs
