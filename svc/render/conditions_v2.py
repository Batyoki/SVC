"""Control conditions for the imitation study (audit 2026-11-16, flaw F3): the oracle overlay drawn the way the
estimator's overlay is drawn, one difference at a time, so "current beats perfect contact" can be taken apart.

  oracle_fingers   true contact on the finger groups only; the hand / palm group is never drawn. The estimator detects
                   the Panda hand in 6 % of frames, the oracle draws it in 22 %: this removes that difference.
  oracle_a85       true contact at the estimator's opacity (0.85 instead of 1.0), everything else as `oracle`.
  oracle_smooth    true contact with the force low-passed (EMA over policy steps, as the observer's 25 ms filter
                   smooths the estimate) and at opacity 0.85: no spiking arrows.
  oracle_fingers_a85   fingers only and opacity 0.85 (the two together).

Any other name falls through to svc.render.conditions.render_condition, so this module is a drop-in superset.
The force EMA needs state across frames: pass `state` (a dict kept per episode) or get a per-call reset.
"""

from __future__ import annotations

import numpy as np

from svc.render.camera import PinholeCamera
from svc.render.conditions import CONDITIONS as CONDITIONS_V1, _fixed_cov, render_condition as render_v1
from svc.render.overlay import OverlayStyle, draw_posterior, group_color

HAND_GROUPS = ("hand", "palm")
CONTROLS = {
    "oracle_fingers": dict(fingers_only=True, alpha=1.0, smooth=0.0),
    "oracle_a85": dict(fingers_only=False, alpha=0.85, smooth=0.0),
    "oracle_smooth": dict(fingers_only=False, alpha=0.85, smooth=0.5),
    "oracle_fingers_a85": dict(fingers_only=True, alpha=0.85, smooth=0.0),
}
CONDITIONS = CONDITIONS_V1 + list(CONTROLS)


def render_condition(name: str, image: np.ndarray, cam: PinholeCamera, frame: dict,
                     style: OverlayStyle | None = None, state: dict | None = None, **kw):
    if name not in CONTROLS:
        return render_v1(name, image, cam, frame, style, **kw)
    c = CONTROLS[name]
    style = style or OverlayStyle()
    img = image.copy()
    groups = list(frame["ee"])
    for i, g in enumerate(groups):
        if c["fingers_only"] and g in HAND_GROUPS:
            continue
        o = frame["gt"][g]
        if not o["active"]:
            if state is not None:
                state.pop(g, None)          # the EMA restarts at the next contact onset
            continue
        force = np.asarray(o["force"], float)
        if c["smooth"] > 0 and state is not None:
            prev = state.get(g)
            force = force if prev is None else prev + c["smooth"] * (force - prev)
            state[g] = force
        draw_posterior(img, cam, o["pos"], _fixed_cov(cam, o["pos"], style.fixed_sigma_px), c["alpha"], force,
                       group_color(i), style)
    return img, np.zeros(0)
