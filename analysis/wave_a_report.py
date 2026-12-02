"""Wave A figures and tables (svc env, CPU, ~1 min): robustness ladder, new contact scenarios, whole arm,
WX250s, jaw confusion. Reads data/wave_a/<variant>/est (slurm/wave_a.py); variants not finished are skipped.

python analysis/wave_a_report.py [--root data/wave_a]

Writes figures/fig_wave_a_*.{pdf,png} and figures/wave_a.json, and prints the tables as Markdown.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import (BLUE, GRID, GROUP_LABEL, GROUP_RGB, INK, MUTED, ORANGE, OUT, ci95, plt,  # noqa: E402
                          save)

from svc.data.episode_store import read_episode  # noqa: E402
from svc.utils.paths import DATA_DIR  # noqa: E402

GROUP_LABEL = {**GROUP_LABEL, "forearm": "forearm", "upper_arm": "upper arm"}
GROUP_ORDER = ["left_jaw", "right_jaw", "palm", "forearm", "upper_arm"]
COLOR = {g: GROUP_RGB(i) for i, g in enumerate(GROUP_ORDER)}
LADDER = [("lag", "current lag 5 ms"), ("stale", "2 % stale bus reads"), ("bias", "current offset 5 mA"),
          ("kt_drift", "k_t drift 5 %"), ("load_friction", "load-dependent friction"),
          ("zero_offset", "encoder zero ±0.5°"), ("gripper_limit", "gripper limit 10 N (never binds)"),
          ("gripper_limit_2n", "gripper effort limit 2 N"),
          ("all", "all effects together")]
NUM: dict = {}
# worse = orange, better = blue, no change = warm grey midpoint
DIVERGE = LinearSegmentedColormap.from_list("svc_div", [ORANGE, "#f2f1ed", BLUE])


def load(root: Path, variant: str) -> list[dict]:
    files = sorted((root / variant / "est").glob("ep_*.h5"))
    return [read_episode(f, keys=[])[1]["metrics"] for f in files]


def summarise(ms: list[dict]) -> dict:
    """group -> metrics. F1 / error / force / coverage over episodes where the group was touched (as in the
    H1 tables); false alarms over all episodes (a ghost on an untouched jaw counts); latency pooled per onset."""
    out = {}
    for g in GROUP_ORDER:
        rows = [m[g] for m in ms if g in m]
        if not rows:
            continue
        touched = [r for r in rows if r.get("n_contact_steps", 0) > 0]
        val = lambda k, rs=touched: [r[k] for r in rs if r.get(k) is not None]
        lat = [x for r in rows for x in (r.get("latency_ms") or [])]
        hit = [x for x in lat if x is not None]
        f1, err = val("f1"), val("err_map_mm")
        out[g] = dict(n_eps=len(rows), n_touched=len(touched),
                      f1=float(np.mean(f1)) if f1 else None, f1_ci=ci95(f1) if f1 else None,
                      false_alarm=float(np.mean(val("false_alarm_rate", rows))),
                      err_mm=float(np.mean(err)) if err else None, err_ci=ci95(err) if err else None,
                      force_angle_deg=float(np.median(val("force_angle_deg"))) if val("force_angle_deg") else None,
                      coverage_90=float(np.mean(val("coverage_90"))) if val("coverage_90") else None,
                      n_onsets=len(lat), onset_detect_rate=len(hit) / len(lat) if lat else None,
                      latency_ms=float(np.median(hit)) if hit else None, latency_all=hit)
    return out


def table(title: str, rows: dict[str, dict]) -> None:
    print(f"\n### {title}\n\n| variant | group | F1 | false alarm | loc. err [mm] | latency [ms] | onsets found |"
          "\n|---|---|---|---|---|---|---|")
    f = lambda x, s="{:.3f}": "–" if x is None else s.format(x)
    for v, s in rows.items():
        for g, m in s.items():
            print(f"| {v} | {GROUP_LABEL[g]} | {f(m['f1'])} | {f(m['false_alarm'], '{:.1%}')} | "
                  f"{f(m['err_mm'], '{:.1f}')} | {f(m['latency_ms'], '{:.0f}')} | {f(m['onset_detect_rate'], '{:.0%}')} |")


# ------------------------------------------------------------------------------------------------ figures
def fig_ladder(S: dict) -> None:
    if "vx_clean" not in S:
        return
    rows = [(k, lab) for k, lab in LADDER if f"vx_{k}" in S]
    if not rows:
        return
    groups = [g for g in GROUP_ORDER if g in S["vx_clean"]]
    base = S["vx_clean"]
    d_f1 = np.array([[100 * ((S[f"vx_{k}"][g]["f1"] or 0) - (base[g]["f1"] or 0)) for g in groups] for k, _ in rows])
    d_err = np.array([[(S[f"vx_{k}"][g]["err_mm"] or np.nan) - (base[g]["err_mm"] or np.nan) for g in groups]
                      for k, _ in rows])
    d_fa = np.array([[100 * (S[f"vx_{k}"][g]["false_alarm"] - base[g]["false_alarm"]) for g in groups] for k, _ in rows])
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 0.32 * len(rows) + 1.3), sharey=True)
    for ax, M, title, sign, unit in [(axs[0], d_f1, "Δ F1 (points)", 1, "{:+.1f}"),
                                     (axs[1], d_fa, "Δ false alarms (points)", -1, "{:+.1f}"),
                                     (axs[2], d_err, "Δ location error (mm)", -1, "{:+.1f}")]:
        lim = max(np.nanmax(np.abs(M)), 1e-6)
        ax.imshow(sign * M, cmap=DIVERGE, vmin=-lim, vmax=lim, aspect="auto")
        for (i, j), v in np.ndenumerate(M):
            ax.text(j, i, "–" if np.isnan(v) else unit.format(v), ha="center", va="center", fontsize=7, color=INK)
        ax.set_xticks(range(len(groups)), [GROUP_LABEL[g] for g in groups])
        ax.set_title(title, loc="left", color=INK)
        ax.grid(False)
        ax.tick_params(length=0)
    axs[0].set_yticks(range(len(rows)), [lab for _, lab in rows])
    fig.suptitle("VX300s: one real-servo effect at a time vs the clean sensor model "
                 "(orange = worse, blue = better)", x=0.01, ha="left", fontsize=8.5, color=INK)
    fig.tight_layout()
    save(fig, "fig_wave_a_ladder")
    NUM["ladder"] = {k: {g: dict(d_f1=float(a), d_false_alarm=float(c), d_err_mm=float(b))
                         for g, a, b, c in zip(groups, r1, r2, r3)}
                     for (k, _), r1, r2, r3 in zip(rows, d_f1, d_err, d_fa)}


def _grouped_bars(ax, S, variants, labels, key, groups, ci_key=None):
    w = 0.8 / len(groups)
    for j, g in enumerate(groups):
        x = np.arange(len(variants)) + (j - (len(groups) - 1) / 2) * w
        y = [S[v][g][key] if g in S[v] and S[v][g][key] is not None else np.nan for v in variants]
        e = [S[v][g][ci_key] or 0 if ci_key and g in S[v] and S[v][g][ci_key] is not None else 0 for v in variants]
        ax.bar(x, y, w * 0.9, color=COLOR[g], label=GROUP_LABEL[g], yerr=e if ci_key else None,
               error_kw=dict(ecolor=MUTED, lw=0.8, capsize=1.5))
    ax.set_xticks(range(len(variants)), labels)
    ax.set_xlim(-0.5, len(variants) - 0.5)       # keep every slot even when a group has no bar there
    ax.grid(axis="x", visible=False)


def fig_scenarios(S: dict) -> None:
    vs = [v for v in ["vx_clean", "vx_impact", "vx_push"] if v in S]
    if len(vs) < 2:
        return
    labels = {"vx_clean": "press", "vx_impact": "impact", "vx_push": "push"}
    groups = ["left_jaw", "right_jaw", "palm"]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.2))
    _grouped_bars(axs[0], S, vs, [labels[v] for v in vs], "f1", groups, "f1_ci")
    axs[0].set_title("detection F1", loc="left", color=INK)
    axs[0].set_ylim(0, 1)
    _grouped_bars(axs[1], S, vs, [labels[v] for v in vs], "false_alarm", groups)
    axs[1].set_title("false-alarm rate", loc="left", color=INK)
    axs[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    _grouped_bars(axs[2], S, vs, [labels[v] for v in vs], "err_mm", groups, "err_ci")
    axs[2].set_title("location error (mm)", loc="left", color=INK)
    ax = axs[3]
    data = [[x for g in groups if g in S[v] for x in S[v][g]["latency_all"]] for v in vs]
    bp = ax.boxplot(data, widths=0.5, showfliers=False, patch_artist=True,
                    medianprops=dict(color=INK), boxprops=dict(facecolor=GRID, edgecolor=MUTED),
                    whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
    ax.set_xticks(range(1, len(vs) + 1), [labels[v] for v in vs])
    ax.set_title("time to detect (ms)", loc="left", color=INK)
    ax.grid(axis="x", visible=False)
    for i, d in enumerate(data):
        if d:
            ax.text(i + 1, np.percentile(d, 75), f" {np.median(d):.0f}", fontsize=6.5, color=INK, va="bottom")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=6.5,
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("VX300s: slow press (H1 protocol) vs impact at speed vs a hand push with no object",
                 x=0.01, ha="left", fontsize=8.5, color=INK)
    fig.tight_layout()
    save(fig, "fig_wave_a_scenarios")


def fig_arm_wx(S: dict) -> None:
    pairs = [(v, l) for v, l in [("arm_press", "press"), ("arm_push", "hand push")] if v in S]
    has_wx = "wx250s" in S and "vx_clean" in S
    if not pairs and not has_wx:
        return
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.2), gridspec_kw=dict(width_ratios=[1.4, 1.4, 1]))
    if pairs:
        g5 = [g for g in GROUP_ORDER if any(g in S[v] for v, _ in pairs)]
        _grouped_bars(axs[0], S, [v for v, _ in pairs], [l for _, l in pairs], "f1", g5, "f1_ci")
        axs[0].set_ylim(0, 1)
        axs[0].set_title("whole-arm contact: F1", loc="left", color=INK)
        _grouped_bars(axs[1], S, [v for v, _ in pairs], [l for _, l in pairs], "err_mm", g5, "err_ci")
        axs[1].set_title("whole-arm contact: location error (mm)", loc="left", color=INK)
        fig.legend(*axs[1].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=6.5,
                   bbox_to_anchor=(0.5, -0.06))
    if has_wx:
        groups = ["left_jaw", "right_jaw", "palm"]
        _grouped_bars(axs[2], S, ["vx_clean", "wx250s"], ["ViperX\n300s", "WidowX\n250s"], "f1", groups, "f1_ci")
        axs[2].set_ylim(0, 1)
        axs[2].set_title("same method, smaller arm: F1", loc="left", color=INK)
    fig.tight_layout()
    save(fig, "fig_wave_a_arm_wx250s")


def jaw_confusion(root: Path, variant: str, max_eps: int = 60) -> tuple[np.ndarray, list[str]] | None:
    """Rows: the one group truly touched (or none); columns: how often each group is reported (P > 0.5)."""
    files = sorted((root / variant / "est").glob("ep_*.h5"))[:max_eps]
    if not files:
        return None
    groups = ["left_jaw", "right_jaw", "palm"]
    cnt, tot = np.zeros((4, 3)), np.zeros(4)
    for f in files:
        est, a = read_episode(f, keys=[f"{g}/p_contact" for g in groups])
        gt, _ = read_episode(a["source"], keys=[f"gt/{g}/active" for g in groups])
        on = np.stack([gt[f"gt/{g}/active"].astype(bool) for g in groups], 1)
        pred = np.stack([est[f"{g}/p_contact"] > 0.5 for g in groups], 1)
        row = np.where(on.sum(1) == 1, on.argmax(1), np.where(on.sum(1) == 0, 3, -1))
        for r in range(4):
            m = row == r
            cnt[r] += pred[m].sum(0)
            tot[r] += m.sum()
    return cnt / np.maximum(tot, 1)[:, None], groups


def fig_confusion(root: Path) -> None:
    res = [(v, l, jaw_confusion(root, v)) for v, l in [("vx_clean", "slow press"), ("vx_push", "hand push")]]
    res = [r for r in res if r[2] is not None]
    if not res:
        return
    fig, axs = plt.subplots(1, len(res), figsize=(2.9 * len(res), 2.4))
    axs = np.atleast_1d(axs)
    cmap = LinearSegmentedColormap.from_list("svc_seq", ["#f7f6f3", BLUE])
    for ax, (v, lab, (M, groups)) in zip(axs, res):
        ax.imshow(M, cmap=cmap, vmin=0, vmax=1)
        for (i, j), x in np.ndenumerate(M):
            ax.text(j, i, f"{x:.0%}", ha="center", va="center", fontsize=7, color="white" if x > 0.6 else INK)
        ax.set_xticks(range(3), [GROUP_LABEL[g] for g in groups], rotation=30, ha="right")
        ax.set_yticks(range(4), [GROUP_LABEL[g] for g in groups] + ["no contact"])
        ax.set_xlabel("reported (P > 0.5)")
        ax.set_ylabel("truly touched")
        ax.set_title(lab, loc="left", color=INK)
        ax.grid(False)
        ax.tick_params(length=0)
        NUM.setdefault("jaw_confusion", {})[v] = M.round(4).tolist()
    fig.suptitle("ViperX gripper: one servo drives both jaws — how often each group is reported",
                 x=0.01, ha="left", fontsize=8.5, color=INK)
    fig.tight_layout()
    save(fig, "fig_wave_a_jaw_confusion")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(DATA_DIR / "wave_a"))
    root = Path(ap.parse_args().root)
    S = {}
    for d in sorted(p for p in root.iterdir() if (p / "est").is_dir()):
        ms = load(root, d.name)
        if ms:
            S[d.name] = summarise(ms)
    if not S:
        raise SystemExit(f"nothing estimated under {root} yet (python slurm/wave_a.py status)")
    table("Wave A — all variants", S)
    fig_ladder(S)
    fig_scenarios(S)
    fig_arm_wx(S)
    fig_confusion(root)
    NUM["summary"] = {v: {g: {k: x for k, x in m.items() if k != "latency_all"} for g, m in s.items()}
                      for v, s in S.items()}
    OUT.mkdir(exist_ok=True)
    (OUT / "wave_a.json").write_text(json.dumps(NUM, indent=1))
    print("wrote", OUT / "wave_a.json")


if __name__ == "__main__":
    main()
