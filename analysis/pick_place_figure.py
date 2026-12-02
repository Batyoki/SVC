"""Figure for the pick-and-place force/torque demo (scripts/pick_place_demo.py summary writes figures/pick_place.json).

(a) object weight from motor current vs. true mass, every episode; (b) software-F/T vertical load over one episode
per object, aligned on the grasp; (c) grip force per jaw, estimated vs. true.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from svc.data.episode_store import read_episode
from svc.sim.pick_place import G, OBJECTS, PHASES
from svc.utils.paths import BTP_ROOT

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]   # categorical slots 1-5, fixed order
INK, MUTED = "#0b0b0b", "#52514e"
SHORT = {"foam_cube": "foam", "tennis_ball": "ball", "wood_block": "wood", "soda_can": "can", "steel_weight": "weight",
         "foam_box": "foam", "tea_box": "tea box", "wood_cylinder": "wood", "water_bottle": "bottle"}


def _smooth(x, n):
    return np.convolve(np.pad(x, (n // 2, n - 1 - n // 2), mode="edge"), np.ones(n) / n, mode="valid")


def make_figure(res: dict, root, typical: dict, suffix: str = "") -> None:
    """root: data/pick_place[_<robot>]; typical: object -> seed of its median-error episode (shown in panel b);
    suffix: "" for the ViperX gripper, "_<robot>" for a hand robot (figures/fig_pick_place<suffix>.png)."""
    hand = res["robot"] != "vx300s"
    objs = [o for o in OBJECTS if o in res["objects"]]
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED})
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw=dict(width_ratios=[1, 1.5, 1.1], wspace=0.34))

    ax = axs[0]
    top = max(r["mass_true_g"] for r in res["objects"].values()) * 1.25
    ax.plot([0, top], [0, top], color=MUTED, lw=0.8, ls="--", zorder=0)
    for c, o in zip(COLORS, objs):
        rs = [e for e in res["episodes"] if e["obj"] == o]
        ax.scatter([e["mass_true_g"] for e in rs], [e["mass_est_g"] for e in rs], s=26, color=c,
                   edgecolor="white", linewidth=0.8, label=res["objects"][o]["label"], zorder=3)
    ax.set_xlim(0, top), ax.set_ylim(0, top)
    ax.set_xlabel("true mass [g]"), ax.set_ylabel("weight from motor current [g]")
    ax.set_title("(a) weighing, every episode", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = axs[1]
    for c, o in zip(COLORS, objs):
        s = typical[o]
        a, at = read_episode(root / "raw" / f"{o}_s{s}.h5", keys=["phase", "wrench_true"])
        e, _ = read_episode(root / "est" / f"{o}_s{s}.h5", keys=["wrench_tared"])
        dt = at["dt"]
        k0 = np.flatnonzero(a["phase"] == PHASES.index("close"))[0]
        t = (np.arange(len(a["phase"])) - k0) * dt
        n = int(0.05 / dt)
        ax.plot(t, -1e3 * _smooth(e["wrench_tared"][:, 2], n) / G, color=c, lw=1.4)
        ax.plot(t, -1e3 * _smooth(a["wrench_true"][:, 2], n) / G, color=c, lw=0.9, ls="--", alpha=0.9)
        w = np.flatnonzero(a["phase"] == PHASES.index("weigh"))
    ax.axvspan(t[w[0]], t[w[-1]], color="#eda100", alpha=0.12, lw=0)
    ax.set_xlim(-1.5, 8.5), ax.set_ylim(-350, max(900, 1.6 * top / 1.25))
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xlabel("time from gripper closing [s]"), ax.set_ylabel("vertical load at the gripper [g]")
    ax.set_title("(b) software F/T load (solid: estimated, dashed: true)", loc="left", fontsize=10)
    ax.text(t[w[0]] + 0.05, ax.get_ylim()[1] * 0.96, "weigh", color=MUTED, fontsize=8, va="top")

    ax = axs[2]
    x = np.arange(len(objs))
    g_t = [res["objects"][o]["grip_true_N"] for o in objs]
    g_e = [res["objects"][o]["grip_est_N"] for o in objs]
    ax.bar(x - 0.19, g_t, 0.36, color="#c3c2b7", label="true")
    ax.bar(x + 0.19, g_e, 0.36, color=COLORS, label="from finger currents" if hand else "from gripper current")
    ax.set_xticks(x, [SHORT.get(o, res["objects"][o]["label"].split()[-1]) for o in objs], fontsize=8)
    ax.set_ylabel("finger force, sum of 4 fingers [N]" if hand else "grip force per jaw [N]")
    ax.set_title("(c) grip force while held", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_ylim(0, max(g_t + g_e) * 1.3)
    for a_ in axs:
        a_.spines[["top", "right"]].set_visible(False)
    for ext in ("pdf", "png"):
        fig.savefig(BTP_ROOT / "figures" / f"fig_pick_place{suffix}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote figures/fig_pick_place{suffix}.{{pdf,png}}")
