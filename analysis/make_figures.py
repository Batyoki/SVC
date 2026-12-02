"""Every paper / presentation figure from the saved results (svc env, CPU, ~2 min).

python analysis/make_figures.py [--only process,estimator,...]

Writes figures/<name>.pdf (vector, for the paper) and figures/<name>.png (300 dpi, for slides), plus
figures/numbers.json with every number the figures show. Images rendered on a GPU come from
analysis/render_condition_figure.py and scripts/make_showcase.py; this script only reads them.

Colour use: contact groups keep the overlay palette (svc/render/overlay.py), so a group has the same colour in
plots and rendered frames; policy conditions are grey (baselines), blue (SVC) and orange (oracle).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from svc.data.episode_store import read_episode
from svc.render.overlay import PALETTE
from svc.utils.paths import BTP_ROOT, DATA_DIR

OUT = BTP_ROOT / "figures"
NUMBERS: dict = {}

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#a3a29c"
ROBOT_COLOR = ["#2a78d6", "#6250d6", "#1baf7a"]   # ViperX, LEAP, Panda
GROUP_RGB = lambda i: tuple(c / 255 for c in PALETTE[i % len(PALETTE)])
GROUP_LABEL = {"left_jaw": "left jaw", "right_jaw": "right jaw", "palm": "palm", "left_finger": "left finger",
               "right_finger": "right finger", "hand": "hand", "index": "index", "middle": "middle",
               "ring": "ring", "thumb": "thumb"}
COND_LABEL = {"plain": "plain", "markers": "link markers", "current_in_state": "current in state",
              "ec2c": "cmd–exec mismatch", "binary": "binary contact", "svc_point": "SVC point",
              "svc_posterior": "SVC posterior", "oracle": "oracle"}
COND_COLOR = {"plain": GREY, "markers": GREY, "current_in_state": GREY, "ec2c": GREY, "binary": BLUE,
              "svc_point": BLUE, "svc_posterior": BLUE, "oracle": ORANGE}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 7.5,
    "lines.linewidth": 1.4, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def save(fig, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png", flush=True)


def ci95(x) -> float:
    x = np.asarray(x, float)
    return float(1.96 * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def episode_metrics(files) -> dict[str, dict[str, list[float]]]:
    """group -> metric -> per-episode values, over episodes where the group had a true contact."""
    rows = defaultdict(lambda: defaultdict(list))
    for f in files:
        _, a = read_episode(f, keys=[])
        for g, m in a["metrics"].items():
            if isinstance(m, dict) and m.get("n_contact_steps", 0) > 0:
                for k, v in m.items():
                    if v is not None and k != "n_contact_steps" and not isinstance(v, list):
                        rows[g][k].append(float(v))
    return rows


def libero_files(root: Path, demos=(13, 50)):
    return [f for f in sorted(root.glob("*.h5"))
            if demos[0] <= int(re.search(r"demo_(\d+)", f.name).group(1)) < demos[1]]


# ------------------------------------------------------------------------------------------------ figures
def fig_process() -> None:
    """One held-out VX300s probe episode (the showcase pick): current -> residual vs truth -> P(contact) -> error."""
    idx = json.loads((DATA_DIR / "showcase/vx300s/index.json").read_text())["episodes"][0]
    ef = next((DATA_DIR / "estimates/vx300s/test").rglob(f"{idx['episode']}.h5"))
    est, ea = read_episode(ef)
    arr, at = read_episode(ea["source"])
    dt, groups, joints = at["dt"], at["groups"], at["reduced_joints"]
    t = np.arange(len(arr["q"])) * dt
    fig, ax = plt.subplots(4, 1, figsize=(7.0, 6.2), sharex=True, gridspec_kw=dict(hspace=0.25))
    show = ["shoulder", "elbow", "wrist_angle", "left_finger"]
    jc = [BLUE, ORANGE, AQUA, "#6250d6"]
    for j, c in zip(show, jc):
        i = joints.index(j)
        ax[0].plot(t, arr["current"][:, i], color=c, lw=1.0, label=j.replace("_", " "))
        ax[1].plot(t, arr["tau_ext"][:, i], color=c, lw=2.2, alpha=0.30)
        ax[1].plot(t, est["residual"][:, i], color=c, lw=1.0, label=j.replace("_", " "))
    ax[0].set_ylabel("servo current [A]")
    ax[0].legend(ncol=4, loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=6.5, handlelength=1.2)
    ax[0].set_title("(a) input: servo current (+ joint state)", loc="left")
    ax[1].set_ylabel("external torque [N m]")
    ax[1].set_title("(b) momentum-observer residual (thin) vs true external torque (thick, simulator)", loc="left")
    for gi, g in enumerate(groups):
        c = GROUP_RGB(gi)
        act = arr[f"gt/{g}/active"].astype(bool)
        ax[2].fill_between(t, gi * 1.15, gi * 1.15 + 1.0, where=act, color=c, alpha=0.18, lw=0, step="mid")
        ax[2].plot(t, gi * 1.15 + est[f"{g}/p_contact"], color=c, lw=1.0)
        ax[2].text(t[-1] + 0.15, gi * 1.15 + 0.5, GROUP_LABEL[g], color=INK, va="center", fontsize=7.5)
        det = act & (est[f"{g}/p_contact"] > 0.5)
        e = np.where(det, np.linalg.norm(est[f"{g}/map_point"] - arr[f"gt/{g}/pos"], axis=1) * 1e3, np.nan)
        ax[3].plot(t, e, color=c, lw=1.0, label=GROUP_LABEL[g])
    ax[2].set_yticks([])
    ax[2].set_ylabel("P(contact)")
    ax[2].set_title("(c) estimated P(contact) per group (line); shaded = true contact", loc="left")
    ax[3].set_ylabel("location error [mm]")
    ax[3].set_xlabel("time [s]")
    ax[3].legend(ncol=3, loc="upper right")
    ax[3].set_title("(d) distance from the most likely contact point to the true one, while detected", loc="left")
    for a in ax:
        a.margins(x=0)
    save(fig, "fig_process_vx300s")
    NUMBERS["process_episode"] = dict(robot="vx300s", episode=idx["episode"], mean_err_mm=idx["mean_err_map_mm"])


def fig_estimator() -> None:
    """Held-out estimator accuracy per contact group, three embodiments."""
    sets = [("ViperX 300s gripper\n(probe eps 100–199)", episode_metrics((DATA_DIR / "estimates/vx300s/test").rglob("*.h5")),
             ["left_jaw", "right_jaw", "palm"]),
            ("LEAP hand\n(probe eps 100–199)", episode_metrics((DATA_DIR / "estimates/leap_right/test").rglob("*.h5")),
             ["index", "middle", "ring", "thumb"]),
            ("Panda in LIBERO\n(demos 13–49)", episode_metrics(libero_files(DATA_DIR / "libero_estimates/libero_object")),
             ["left_finger", "right_finger", "hand"])]
    metrics = [("f1", "F1 (detection)", 1.0, (0, 1.05)), ("false_alarm_rate", "false alarms [%]", 100.0, None),
               ("err_map_mm", "location error [mm]", 1.0, None)]
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.5), gridspec_kw=dict(wspace=0.35))
    xt, xl, x0, num = [], [], 0, {}
    for si, (title, rows, gs) in enumerate(sets):
        xs = x0 + np.arange(len(gs))
        for mi, (k, lab, sc, lim) in enumerate(metrics):
            for x, g in zip(xs, gs):
                v = np.array(rows[g][k]) * sc
                gi = list(sets[si][2]).index(g)
                ax[mi].bar(x, v.mean(), 0.72, color=ROBOT_COLOR[si], edgecolor="white", lw=0.6,
                           label=title.split("\n")[0] if (mi == 0 and x == xs[0]) else None)
                ax[mi].errorbar(x, v.mean(), ci95(v), color=INK, lw=0.8, capsize=1.8)
                num.setdefault(title.split("\n")[0], {}).setdefault(g, {})[k] = [round(v.mean(), 4), round(ci95(v), 4), len(v)]
        xt += list(xs)
        xl += [GROUP_LABEL[g] for g in gs]
        x0 = xs[-1] + 1.8
    for mi, (k, lab, sc, lim) in enumerate(metrics):
        ax[mi].set_xticks(xt, xl, rotation=55, ha="right", fontsize=7)
        ax[mi].set_title(lab, loc="left")
        ax[mi].grid(axis="x", visible=False)
        if lim:
            ax[mi].set_ylim(*lim)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3, fontsize=7.5)
    fig.text(0.5, -0.24, "held-out data: probe episodes 100–199 (VX300s, LEAP), demos 13–49 (LIBERO). Bars: mean over "
             "episodes; whiskers: 95% CI.", ha="center", fontsize=7, color=MUTED)
    save(fig, "fig_estimator_accuracy")
    NUMBERS["estimator"] = num


def fig_tuning() -> None:
    """LIBERO detection threshold: F1 vs false-alarm trade-off on the tuning demos; the chosen point."""
    pts = {}
    for d in sorted((DATA_DIR / "libero_tuning").iterdir()):
        rows = episode_metrics(d.rglob("*.h5"))
        f1 = np.mean([np.mean(rows[g]["f1"]) for g in rows])
        fa = np.mean([np.mean(rows[g]["false_alarm_rate"]) for g in rows])
        T, th = re.match(r"T(\d+)_th(\d+)", d.name).groups()
        pts[(int(T), int(th))] = (fa * 100, f1)
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for T, c, m in [(1, GREY, "s"), (10, BLUE, "o")]:
        ks = sorted(k for k in pts if k[0] == T)
        x, y = zip(*(pts[k] for k in ks))
        ax.plot(x, y, color=c, marker=m, ms=5, lw=1.4, label=f"likelihood temperature {T}")
        if T == 10:
            for k, xi, yi in zip(ks, x, y):
                ax.annotate(f"θ={k[1]}", (xi, yi), xytext=(4, -10 if k[1] != 64 else 6), textcoords="offset points",
                            fontsize=7, color=INK)
    ax.scatter(*pts[(10, 64)], s=90, facecolor="none", edgecolor=ORANGE, lw=1.6, zorder=5)
    ax.axvline(5, color=MUTED, lw=0.8, ls="--")
    ax.text(5.3, ax.get_ylim()[1], "5% false-alarm budget", fontsize=7, color=MUTED, va="top")
    ax.set_xlabel("false alarms [% of no-contact steps]")
    ax.set_ylabel("F1, mean over groups")
    ax.set_title("LIBERO tuning (demos 3–12): chosen θ = 64 (circled)", loc="left")
    ax.legend(loc="lower right")
    save(fig, "fig_libero_tuning")
    NUMBERS["libero_tuning"] = {f"T{k[0]}_th{k[1]}": [round(v[0], 3), round(v[1], 4)] for k, v in pts.items()}


def fig_ablations() -> None:
    """Design choices, each against its alternative on the same held-out episodes."""
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.4), gridspec_kw=dict(wspace=0.45))
    # (a) gripper friction identification
    on = episode_metrics((DATA_DIR / "estimates/vx300s/test_gripperid").rglob("*.h5"))
    off = episode_metrics((DATA_DIR / "estimates/vx300s/test").rglob("*.h5"))
    for i, g in enumerate(["left_jaw", "right_jaw"]):
        for j, (rows, c, lab) in enumerate([(on, GREY, "gripper friction ID on"), (off, BLUE, "excluded (final)")]):
            v = np.array(rows[g]["f1"])
            ax[0].bar(i + (j - 0.5) * 0.36, v.mean(), 0.34, color=c, edgecolor="white", label=lab if i == 0 else None)
            ax[0].errorbar(i + (j - 0.5) * 0.36, v.mean(), ci95(v), color=INK, lw=0.8, capsize=1.8)
    ax[0].set_xticks([0, 1], ["left jaw", "right jaw"])
    ax[0].set_ylim(0, 1)
    ax[0].set_title("(a) VX300s jaw F1", loc="left")
    ax[0].legend(loc="lower center", fontsize=6.5)
    # (b) P(contact) when nothing touches: logistic vs Hill curve
    vals = {}
    for name, d in [("logistic", "test_logistic"), ("Hill (final)", "test")]:
        ps = []
        for f in list((DATA_DIR / f"estimates/leap_right/{d}").rglob("*.h5"))[:40]:
            e, a = read_episode(f)
            arr, _ = read_episode(a["source"], keys=[k for k in ["gt/palm/active"]])
            for g in ["palm"]:
                ps.append(e[f"{g}/p_contact"][~arr[f"gt/{g}/active"].astype(bool)].mean())
        vals[name] = np.array(ps)
    for i, (k, v) in enumerate(vals.items()):
        ax[1].bar(i, v.mean(), 0.6, color=GREY if i == 0 else BLUE, edgecolor="white")
        ax[1].text(i, v.mean() + 0.01, f"{v.mean():.2f}", ha="center", fontsize=7, color=INK)
    ax[1].set_xticks([0, 1], list(vals))
    ax[1].set_ylabel("mean P(contact)")
    ax[1].set_title("(b) LEAP palm, no contact\n(drawn as a ghost blob)", loc="left")
    # (c) LIBERO tuning, held-out demos
    tuned = episode_metrics(libero_files(DATA_DIR / "libero_estimates/libero_object"))
    untuned = episode_metrics(libero_files(DATA_DIR / "libero_estimates_untuned/libero_object"))
    gs = ["left_finger", "right_finger", "hand"]
    for i, g in enumerate(gs):
        for j, (rows, c, lab) in enumerate([(untuned, GREY, "default θ=16"), (tuned, AQUA, "tuned θ=64")]):
            v = np.array(rows[g]["false_alarm_rate"]) * 100
            ax[2].bar(i + (j - 0.5) * 0.36, v.mean(), 0.34, color=c, edgecolor="white", label=lab if i == 0 else None)
            ax[2].errorbar(i + (j - 0.5) * 0.36, v.mean(), ci95(v), color=INK, lw=0.8, capsize=1.8)
    ax[2].set_xticks(range(3), ["left\nfinger", "right\nfinger", "hand"], fontsize=7)
    ax[2].set_ylabel("false alarms [%]")
    ax[2].set_title("(c) LIBERO held-out demos 13–49", loc="left")
    ax[2].legend(loc="upper left", fontsize=6.5)
    save(fig, "fig_ablations")
    NUMBERS["ablations"] = dict(
        gripper_id_f1={g: [round(np.mean(on[g]["f1"]), 4), round(np.mean(off[g]["f1"]), 4)] for g in ["left_jaw", "right_jaw"]},
        leap_palm_p_no_contact={k: round(float(v.mean()), 4) for k, v in vals.items()},
        libero_false_alarm={g: [round(np.mean(untuned[g]["false_alarm_rate"]), 4),
                                round(np.mean(tuned[g]["false_alarm_rate"]), 4)] for g in gs})


def fig_observability() -> None:
    """CRLB position std per group: a single static pose vs 5 poses of motion vs a frictionless (normal-force) prior."""
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw=dict(wspace=0.25, width_ratios=[3, 4]))
    variants = [("static", "1 pose", GREY), ("motion5", "5 poses (motion)", BLUE),
                ("motion5_normal_prior", "5 poses + normal-force prior", AQUA)]
    num = {}
    for a, robot, title in [(ax[0], "vx300s", "ViperX 300s"), (ax[1], "leap_right", "LEAP hand")]:
        s = json.loads((DATA_DIR / "observability" / robot / "summary.json").read_text())
        gs = [g for g in s if not g.startswith("_") and "static" in s[g]]   # LEAP palm is fixed: no joint senses it
        for vi, (v, lab, c) in enumerate(variants):
            y = [s[g][v]["median_sigma_mm"] for g in gs]
            a.bar(np.arange(len(gs)) + (vi - 1) * 0.27, y, 0.25, color=c, edgecolor="white", label=lab)
            num.setdefault(robot, {})[v] = dict(zip(gs, [round(x, 2) for x in y]))
        a.set_xticks(range(len(gs)), [GROUP_LABEL.get(g, g) for g in gs])
        a.set_title(title, loc="left")
        a.set_ylabel("σ [mm]")
        a.grid(axis="x", visible=False)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.text(0.5, -0.08, "median over 1200–1500 surface points of the Cramér–Rao bound on contact-position std "
             "(lower = more identifiable from joint torques)", ha="center", fontsize=7, color=MUTED)
    save(fig, "fig_observability")
    NUMBERS["observability_median_sigma_mm"] = num


def _libero_frame(cond_root: Path, task_file: str, demo: str, step: int, key: str):
    import h5py
    with h5py.File(cond_root / task_file, "r") as h:
        return h[f"data/{demo}/obs/{key}"][step][::-1]   # stored upside down (OpenGL)


def fig_libero_gallery_h5() -> None:
    import h5py
    v2 = DATA_DIR / "policy_datasets_v2/libero_object"
    v1 = DATA_DIR / "policy_datasets/libero_object"
    # first held-out demo (13+) of task 0 that survived replay, i.e. is in every condition's dataset
    for task_idx in sorted((DATA_DIR / "libero_logs/libero_object").glob("task00_demo_*.h5"),
                           key=lambda p: int(p.stem.split("_")[-1])):
        _, la = read_episode(task_idx, keys=[])
        demo = la["demo"]
        task_file = "libero_object/" + Path(la["demo_file"]).name
        if int(demo.split("_")[1]) < 13:
            continue
        with h5py.File(v2 / "svc_posterior" / task_file, "r") as h:
            if demo in h["data"]:
                break
    a, _ = read_episode(task_idx)
    est, _ = read_episode(DATA_DIR / "libero_estimates/libero_object" / task_idx.name)
    st = a["cameras/agentview_rgb/step"]
    both = a["gt/left_finger/active"][st].astype(bool) & a["gt/right_finger/active"][st].astype(bool) & \
        (est["left_finger/p_contact"][st] > 0.5) & (est["right_finger/p_contact"][st] > 0.5)
    i = int(np.flatnonzero(both)[len(np.flatnonzero(both)) // 3])
    conds = ["plain", "markers", "binary", "svc_point", "svc_posterior", "oracle"]
    fig, ax = plt.subplots(2, len(conds) + 1, figsize=(7.0, 2.55), gridspec_kw=dict(wspace=0.04, hspace=0.06,
                           width_ratios=[1] * len(conds) + [0.62]))
    for ci, c in enumerate(conds):
        root = (v1 if c == "plain" else v2) / c
        for ri, key in enumerate(["agentview_rgb", "eye_in_hand_rgb"]):
            img = _libero_frame(root, task_file, demo, i, key)
            ax[ri, ci].imshow(cv2.resize(img, (384, 384), interpolation=cv2.INTER_CUBIC))
            ax[ri, ci].set_xticks([]), ax[ri, ci].set_yticks([])
            for s in ax[ri, ci].spines.values():
                s.set_visible(False)
        ax[0, ci].set_title(COND_LABEL[c], fontsize=7.5, color=INK)
    ax[0, 0].set_ylabel("front", fontsize=7.5)
    ax[1, 0].set_ylabel("wrist", fontsize=7.5)
    for ri in range(2):
        ax[ri, -1].axis("off")
    ax[0, -1].text(0.0, 0.5, "state-vector\nconditions\n(image = plain):\n• current in state\n• cmd–exec\n  mismatch",
                   fontsize=6.5, color=INK, va="center", transform=ax[0, -1].transAxes)
    ax[1, -1].text(0.0, 0.5, "red: left finger\nblue: right finger\ngreen: hand", fontsize=6.5, color=INK,
                   va="center", transform=ax[1, -1].transAxes)
    save(fig, "fig_libero_conditions")
    NUMBERS["libero_gallery"] = dict(task_file=task_file, demo=demo, frame=i, log=task_idx.name)


def _success_from_logs(pattern: str) -> dict[str, list[list[float]]]:
    """condition -> list over seeds of per-task success (10 values), from LIBERO's final '[All task succ.]' line."""
    res = defaultdict(list)
    for f in sorted((BTP_ROOT / "outputs/slurm").glob(pattern)):
        txt = f.read_text(errors="ignore")
        lines = re.findall(r"\[All task succ\.\]\s+(.*)", txt)
        m = re.search(r'"condition": "(\w+)"', txt)
        if lines and m:
            res[m.group(1)].append([float(x) for x in lines[-1].split("|") if x.strip()])
    return res


def fig_g0() -> None:
    """Go/no-go: does a policy use *visible contact* at all? plain vs oracle overlays, LIBERO-Object."""
    res = _success_from_logs("train_libero_main_*.log")
    p, o = np.array(res["plain"]), np.array(res["oracle"])
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw=dict(width_ratios=[1, 4.2], wspace=0.25))
    for i, (v, c, lab) in enumerate([(p, GREY, "plain"), (o, ORANGE, "oracle")]):
        m = v.mean(1)
        ax[0].bar(i, m.mean(), 0.6, color=c, edgecolor="white")
        ax[0].scatter(np.full(len(m), i) + np.linspace(-0.12, 0.12, len(m)), m, s=14, color=INK, zorder=3)
        ax[0].text(i, m.max() + 0.04, f"{m.mean():.3f}", ha="center", fontsize=7.5, color=INK)
    ax[0].set_xticks([0, 1], ["plain", "oracle"])
    ax[0].set_ylim(0, 1.05)
    ax[0].set_ylabel("success rate")
    ax[0].set_title("overall (dots: seeds)", loc="left")
    ax[0].grid(axis="x", visible=False)
    x = np.arange(p.shape[1])
    for v, c, dx, lab in [(p, GREY, -0.17, "plain"), (o, ORANGE, 0.17, "oracle contact overlay")]:
        ax[1].bar(x + dx, v.mean(0), 0.32, color=c, edgecolor="white", label=lab)
        for s in v:
            ax[1].scatter(x + dx, s, s=6, color=INK, alpha=0.6, zorder=3, lw=0)
    ax[1].set_xticks(x, [f"task {i}" for i in x], fontsize=7)
    ax[1].set_ylim(0, 1.05)
    ax[1].set_title("per task (bars: mean of 3 seeds, dots: seeds; 20 rollouts each)", loc="left")
    ax[1].legend(loc="lower right", bbox_to_anchor=(1.0, 1.08), ncol=2)
    ax[1].grid(axis="x", visible=False)
    save(fig, "fig_g0_plain_vs_oracle")
    from scipy import stats
    NUMBERS["g0"] = dict(plain=[round(x, 4) for x in p.mean(1)], oracle=[round(x, 4) for x in o.mean(1)],
                         welch_p=round(float(stats.ttest_ind(o.mean(1), p.mean(1), equal_var=False).pvalue), 4),
                         wilcoxon_tasks_p=round(float(stats.wilcoxon(o.mean(0), p.mean(0)).pvalue), 4))


def fig_sweep() -> None:
    """Main result: success per condition and sensor-gap recovery R = (S_c - S_plain) / (S_oracle - S_plain)."""
    res = _success_from_logs("train_libero_svc_*.log")
    base = _success_from_logs("train_libero_main_*.log")
    # identical data and settings: G0's plain runs (seeds 0-2) are reused; seeds 3-4 come from libero_svc_more
    res["plain"] = base["plain"] + res.get("plain", [])
    order = [c for c in COND_LABEL if res.get(c)]
    if "oracle" not in res or len(order) < 3:
        print("sweep: not enough finished conditions yet:", {c: len(v) for c, v in res.items()})
        return
    S = {c: np.array(res[c]).mean(1) for c in order}
    sp, so = S["plain"].mean(), S["oracle"].mean()
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw=dict(wspace=0.62, width_ratios=[1.4, 1]))
    for i, c in enumerate(order):
        ax[0].bar(i, S[c].mean(), 0.66, color=COND_COLOR[c], edgecolor="white")
        ax[0].errorbar(i, S[c].mean(), ci95(S[c]) if len(S[c]) > 1 else 0, color=INK, lw=0.8, capsize=1.8)
        ax[0].scatter(np.full(len(S[c]), i), S[c], s=8, color=INK, zorder=3)
        ax[0].text(i, 0.03, f"n={len(S[c])}", ha="center", fontsize=6, color="white")
    ax[0].set_xticks(range(len(order)), [COND_LABEL[c] for c in order], rotation=40, ha="right", fontsize=7)
    ax[0].set_ylim(0, 1.05)
    ax[0].set_ylabel("success rate")
    ax[0].set_title("LIBERO-Object success by policy input", loc="left")
    ax[0].grid(axis="x", visible=False)
    R = {c: (S[c].mean() - sp) / (so - sp) for c in order if c not in ("plain", "oracle")}
    rc = list(R)
    ax[1].barh(range(len(rc)), [R[c] for c in rc], 0.6, color=[COND_COLOR[c] for c in rc], edgecolor="white")
    ax[1].axvline(0, color=MUTED, lw=0.8)
    ax[1].axvline(1, color=ORANGE, lw=0.8, ls="--")
    ax[1].text(1.0, len(rc) - 0.4, " oracle", color=ORANGE, fontsize=7)
    ax[1].set_yticks(range(len(rc)), [COND_LABEL[c] for c in rc], fontsize=7)
    ax[1].invert_yaxis()
    ax[1].set_xlabel("sensor-gap recovery R")
    ax[1].set_title("share of the plain→oracle gain recovered", loc="left")
    save(fig, "fig_main_sweep")
    NUMBERS["sweep"] = dict(success={c: [round(x, 4) for x in S[c]] for c in order},
                            recovery={c: round(float(v), 4) for c, v in R.items()})


def fig_concept() -> None:
    """Idea in one picture: servo current -> contact posterior on the robot surface -> drawn into the image."""
    fig = plt.figure(figsize=(7.0, 2.9))
    boxes = [("servo current $i$\njoint $q,\\dot q$", "what every\nDynamixel reports"),
             ("momentum\nobserver + fric. ID", "external torque\n$\\hat\\tau_{ext}$"),
             ("friction-cone fit\non the EE surface", "likelihood of a contact\nat each surface point"),
             ("particle filter\nper jaw / finger", "P(contact), location,\nforce, covariance"),
             ("project into\nthe camera", "visible contact\noverlay"),
             ("visuomotor\npolicy", "BC-Transformer\n(LIBERO)")]
    n = len(boxes)
    for i, (head, sub) in enumerate(boxes):
        x = 0.01 + i * (0.98 / n)
        w = 0.98 / n - 0.025
        fig.patches.append(FancyBboxPatch((x, 0.70), w, 0.24, boxstyle="round,pad=0.005,rounding_size=0.015",
                                          transform=fig.transFigure, facecolor="#eef4fc" if i < 4 else "#fdf0ea",
                                          edgecolor=BLUE if i < 4 else ORANGE, lw=1.0))
        fig.text(x + w / 2, 0.865, head, ha="center", va="center", fontsize=6.6, color=INK, weight="bold")
        fig.text(x + w / 2, 0.755, sub, ha="center", va="center", fontsize=6.4, color=MUTED)
        if i < n - 1:
            fig.patches.append(FancyArrowPatch((x + w + 0.002, 0.82), (x + w + 0.023, 0.82), transform=fig.transFigure,
                                               arrowstyle="-|>", mutation_scale=8, color=MUTED, lw=1.0))
    fig.text(0.01, 0.98, "sensorless estimation (no tactile or F/T sensor; the estimator never sees the scene)",
             fontsize=7, color=BLUE, va="top")
    fig.text(0.68, 0.98, "visible contact for the policy", fontsize=7, color=ORANGE, va="top")
    # bottom row: real data from the pipeline
    idx = json.loads((DATA_DIR / "showcase/vx300s/index.json").read_text())["episodes"][0]
    ef = next((DATA_DIR / "estimates/vx300s/test").rglob(f"{idx['episode']}.h5"))
    est, ea = read_episode(ef)
    arr, at = read_episode(ea["source"])
    lo, hi = idx.get("window", [0, len(arr["q"])])
    t = np.arange(hi - lo) * at["dt"]
    j = at["reduced_joints"].index("elbow")
    a1 = fig.add_axes([0.03, 0.08, 0.20, 0.50])
    a1.plot(t, arr["current"][lo:hi, j], color=BLUE, lw=1.0)
    a1.set_title("elbow current [A]", fontsize=7, loc="left")
    a1.set_xlabel("time [s]", fontsize=6.5)
    a2 = fig.add_axes([0.28, 0.08, 0.20, 0.50])
    a2.plot(t, arr["tau_ext"][lo:hi, j], color=INK, lw=2.0, alpha=0.25, label="true")
    a2.plot(t, est["residual"][lo:hi, j], color=BLUE, lw=1.0, label="estimated")
    a2.set_title("elbow external torque [N m]", fontsize=7, loc="left")
    a2.set_xlabel("time [s]", fontsize=6.5)
    a2.legend(fontsize=6, loc="upper right")
    for a in (a1, a2):
        a.tick_params(labelsize=6)
    for k, (fn, title) in enumerate([("conditions_vx300s/plain.png", "camera image"),
                                     ("conditions_vx300s/svc_posterior.png", "+ SVC overlay")]):
        p = OUT / fn
        if p.exists():
            a = fig.add_axes([0.53 + k * 0.235, 0.04, 0.22, 0.58])
            a.imshow(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)[60:660, 120:920])
            a.set_title(title, fontsize=7, loc="left")
            a.axis("off")
    save(fig, "fig_concept")


FIGS = dict(concept=fig_concept, process=fig_process, estimator=fig_estimator, tuning=fig_tuning,
            ablations=fig_ablations, observability=fig_observability, libero=fig_libero_gallery_h5, g0=fig_g0,
            sweep=fig_sweep)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(FIGS))
    names = ap.parse_args().only.split(",")
    num_file = OUT / "numbers.json"
    if num_file.exists():
        NUMBERS.update(json.loads(num_file.read_text()))
    for n in names:
        FIGS[n]()
    OUT.mkdir(exist_ok=True)
    num_file.write_text(json.dumps(NUMBERS, indent=1))


if __name__ == "__main__":
    main()
