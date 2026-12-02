"""SVCRenderEnv that also knows the oracle control conditions of svc/render/conditions_v2.py (live evaluation).

    SVC_CONDITION=oracle_fingers SVC_CALIB=... python -m svc.libero_train_v2 ...

Everything else (logging, estimator, drawing of the v1 conditions) is inherited from svc/data/libero_online.py.
"""

from __future__ import annotations

from svc.data.libero_online import OBS_KEYS, SVCRenderEnv
from svc.data.libero_replay import CAMERAS
from svc.render.camera import mujoco_camera
from svc.render.conditions_v2 import CONTROLS, render_condition


class SVCRenderEnvV2(SVCRenderEnv):
    def _start(self) -> None:
        super()._start()
        self._smooth = {k: {} for k in CAMERAS}      # per-camera EMA state of oracle_smooth

    def _render(self, obs: dict) -> dict:
        if self.condition not in CONTROLS:
            return super()._render(obs)
        rs = self.env
        model, data = rs.sim.model._model, rs.sim.data._data
        frame = self._frame()
        for key, cname in CAMERAS.items():
            img = obs[OBS_KEYS[key]]
            cam = mujoco_camera(model, data, cname, img.shape[1], img.shape[0])
            drawn, _ = render_condition(self.condition, img[::-1].copy(), cam, frame, self.style, state=self._smooth[key])
            obs[OBS_KEYS[key]] = drawn[::-1].copy()
        return obs
