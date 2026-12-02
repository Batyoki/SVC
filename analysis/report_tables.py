"""LaTeX tables for the progress report (report/generated/*.tex), rebuilt from the job logs and figures/*.json.

python analysis/report_tables.py        # after any run finishes; then recompile report/main.tex (or re-upload)

It also copies the current figures (figures/*.pdf, a few PNGs) into report/figures/, so report/ stays self-contained
for Overleaf: zip the folder and upload it.

Every number in the report's result tables comes from here, so the report never drifts from the logs.
"""

from __future__ import annotations

import json
import re
import shutil
from collections import defaultdict

import numpy as np
from scipy import stats

from svc.utils.paths import BTP_ROOT

OUT = BTP_ROOT / "report" / "generated"
LOGS = BTP_ROOT / "outputs" / "slurm"
ORDER = ["plain", "markers", "current_in_state", "ec2c", "binary", "svc_point", "svc_posterior", "oracle"]
LABEL = {"plain": "plain", "markers": "link markers", "current_in_state": "current in state",
         "ec2c": "cmd--exec mismatch", "binary": "binary contact", "svc_point": "SVC point",
         "svc_posterior": "SVC posterior", "oracle": "oracle"}


def runs(pattern: str) -> dict[str, dict[int, list[float]]]:
    """condition -> seed -> per-task success, from LIBERO's final '[All task succ.]' line of each log."""
    res = defaultdict(dict)
    for f in sorted(LOGS.glob(pattern)):
        txt = f.read_text(errors="ignore")
        lines = re.findall(r"\[All task succ\.\]\s+(.*)", txt)
        c = re.search(r'"condition": "(\w+)"', txt)
        s = re.search(r'"seed": (\d+)', txt)
        if lines and c and s:
            res[c.group(1)][int(s.group(1))] = [float(x) for x in lines[-1].split("|") if x.strip()]
    return res


def sweep() -> dict:
    res = runs("train_libero_svc_*.log")
    base = runs("train_libero_main_*.log")
    for s, v in base.get("plain", {}).items():      # G0's plain runs (identical data and settings)
        res["plain"].setdefault(s, v)
    return res


def fmt(x, d=3):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def sweep_table(res) -> str:
    plain = np.array([np.mean(v) for v in res["plain"].values()])
    m = {c: np.array([np.mean(v) for _, v in sorted(res[c].items())]) for c in ORDER if res.get(c)}
    sp, so = plain.mean(), m["oracle"].mean() if "oracle" in m else np.nan
    rows = []
    for c in ORDER:
        if c not in m:
            continue
        v = m[c]
        p = stats.ttest_ind(v, plain, equal_var=False).pvalue if c != "plain" and len(v) > 1 else np.nan
        R = (v.mean() - sp) / (so - sp) if c not in ("plain", "oracle") else np.nan
        seeds = ", ".join(f"{x:.2f}" for x in v)
        rows.append(f"{LABEL[c]} & {len(v)} & {fmt(v.mean())} & {fmt(v.std(ddof=1) if len(v) > 1 else np.nan)} & "
                    f"{seeds} & {fmt(p)} & {fmt(R, 2)} \\\\")
    return ("\\begin{tabular}{lrrrlrr}\n\\toprule\ncondition & $n$ & mean & sd & seeds & $p$ vs plain & $R$ \\\\\n"
            "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def task_table(res) -> str:
    rows = []
    for c in ORDER:
        if not res.get(c):
            continue
        a = np.array(list(res[c].values())).mean(0)
        rows.append(f"{LABEL[c]} & " + " & ".join(f"{x:.2f}" for x in a) + " \\\\")
    head = " & ".join(f"T{i}" for i in range(10))
    return ("\\begin{tabular}{l" + "r" * 10 + "}\n\\toprule\ncondition & " + head + " \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def ckpt_table(res) -> str:
    ck = runs("ckpt_libero_svc_*_ep40_*.log")
    rows, d_all = [], []
    for c in ORDER:
        if not ck.get(c):
            continue
        pairs = [(np.mean(ck[c][s]), np.mean(res[c][s])) for s in sorted(ck[c]) if s in res.get(c, {})]
        if not pairs:
            continue
        e40, e50 = np.array(pairs).T
        d_all += list(e50 - e40)
        rows.append(f"{LABEL[c]} & {len(pairs)} & {fmt(e40.mean())} & {fmt(e50.mean())} & "
                    f"{fmt(((e40 + e50) / 2).mean())} & {fmt(np.abs(e50 - e40).max(), 2)} \\\\")
    if not rows:
        return "\\emph{No checkpoint evaluations finished yet.}\n"
    note = (f"\\multicolumn{{6}}{{l}}{{\\footnotesize {len(d_all)} cells; mean $|S_{{50}}-S_{{40}}|$ = "
            f"{np.mean(np.abs(d_all)):.3f}, mean $S_{{50}}-S_{{40}}$ = {np.mean(d_all):+.3f}}} \\\\")
    return ("\\begin{tabular}{lrrrrr}\n\\toprule\ncondition & cells & epoch 40 & epoch 50 & mean of both & "
            "max $|\\Delta|$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\midrule\n" + note
            + "\n\\bottomrule\n\\end{tabular}\n")


def feasibility_tables() -> dict[str, str]:
    out = {}
    p = BTP_ROOT / "figures" / "active_probe_feasibility.json"
    if p.exists():
        a = json.loads(p.read_text())
        rows = []
        for robot, groups in a.items():
            if robot.startswith("_"):
                continue
            for g, v in groups.items():
                rows.append(f"{robot.replace('_', ' ')} & {g.replace('_', ' ')} & {v['static']:.1f} & {v['random']:.1f} & "
                            f"{v['greedy_global']:.1f} & {v['random_at_same_points']:.1f} & {v['greedy_local']:.1f} \\\\")
        out["active_probe"] = ("\\begin{tabular}{llrrrrr}\n\\toprule\n & & & \\multicolumn{2}{c}{whole group} & "
                               "\\multicolumn{2}{c}{near true contact} \\\\\n\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
                               "robot & group & static & random & chosen & random & chosen \\\\\n\\midrule\n"
                               + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    p = BTP_ROOT / "figures" / "vision_prior_feasibility.json"
    if p.exists():
        a = json.loads(p.read_text())
        rows = []
        for robot, v in a.items():
            for d in ("2mm", "5mm", "10mm"):
                x = v[d]
                rows.append(f"{robot} & {d.replace('mm', '')} & {x['support_radius_mm_median']:.1f} & "
                            f"{x['support_radius_mm_p90']:.1f} & {100 * x['other_groups_ruled_out']:.1f} & {x['n_steps']} \\\\")
        out["vision_prior"] = ("\\begin{tabular}{lrrrrr}\n\\toprule\n & depth noise & \\multicolumn{2}{c}{support radius [mm]} & "
                               "other groups & \\\\\nrobot & [mm] & median & p90 & ruled out [\\%] & steps \\\\\n\\midrule\n" + "\n".join(rows)
                               + "\n\\bottomrule\n\\end{tabular}\n")
    for key, fname in (("fusion", "fusion_tuning_vx300s.json"), ("fusion_test", "fusion_test_vx300s.json"),
                       ("fusion_panda", "fusion_tuning_panda.json"), ("fusion_leap", "fusion_tuning_leap.json")):
        p = BTP_ROOT / "figures" / fname
        if not p.exists():
            continue
        a = json.loads(p.read_text())
        names = {"base": "current only", "cam2": "+2 cameras, rule out free", "wrist": "+wrist, rule out free",
                 "wrist_hard": "+wrist, rule out hard ($\\epsilon=10^{-3}$)", "wrist_erode": "+wrist, eroded",
                 "wrist_sup": "+wrist, favour seen objects ($g=10$)", "wrist_sup3": "+wrist, favour ($g=3$)",
                 "wrist_sup30": "+wrist, favour ($g=30$)", "cam2_sup10": "+2 cameras, favour ($g=10$)",
                 "sup10": "favour ($g=10$)", "sup30": "favour ($g=30$)", "sup10loc": "favour, location only ($g=10$)",
                 "sup30loc": "favour, location only ($g=30$)", "loc10erode": "location only, eroded ($g=10$)",
                 "loc3": "location only ($g=3$)", "loc10": "location only ($g=10$)", "loc30": "location only ($g=30$)",
                 "wrist_loc30": "+wrist, location only ($g=30$)", "wrist_loc100": "+wrist, location only ($g=100$)"}
        rows = []
        for k, v in a.items():
            if k in ("episodes", "labels_from"):
                continue
            gs = [g for g in v if isinstance(v[g], dict) and v[g]["err_median_mm"] is not None]
            err = " & ".join(f"{v[g]['err_median_mm']:.1f}" for g in gs)
            f1 = np.mean([v[g]["f1"] for g in gs])
            fa = max(100 * v[g]["false_alarm"] for g in v if isinstance(v[g], dict))
            rows.append(f"{names.get(k, k)} & {err} & {f1:.3f} & {fa:.1f} & {100 * v['confusion_other_group']:.1f} \\\\")
        gs = [g for g in a["base"] if isinstance(a["base"][g], dict) and a["base"][g]["err_median_mm"] is not None]
        head = " & ".join(g.replace("_", " ") for g in gs)
        out[key] = ("\\begin{tabular}{l" + "r" * (len(gs) + 3) + "}\n\\toprule\n & \\multicolumn{" + str(len(gs)) +
                    "}{c}{location error [mm]} & mean & max & wrong \\\\\nrun & " + head +
                    " & F1 & FA [\\%] & group [\\%] \\\\\n\\midrule\n"
                         + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    # cross-robot summary: test split, current only vs the setting chosen on that robot's tuning split
    chosen = {"vx300s": ("ViperX 300s", "test eps 100--199", "wrist_sup30", "front+side+wrist, $g=30$"),
              "leap": ("LEAP hand", "test eps 100--139", "loc10", "front+side, $g=10$, location only"),
              "panda": ("Panda (LIBERO)", "demos 13--49", "sup10", "agentview+wrist, $g=10$")}
    rows = []
    for key, (name, split, run, how) in chosen.items():
        p = BTP_ROOT / "figures" / f"fusion_test_{key}.json"
        if not p.exists():
            continue
        a = json.loads(p.read_text())
        if run not in a:
            continue
        for k, lab in (("base", "current only"), (run, how)):
            v = a[k]
            gs = [g for g in v if isinstance(v[g], dict) and v[g]["err_median_mm"] is not None]
            err = np.mean([v[g]["err_median_mm"] for g in gs])
            f1 = np.mean([v[g]["f1"] for g in gs])
            fa = max(100 * v[g]["false_alarm"] for g in gs)
            rows.append(f"{name if k == 'base' else ''} & {split if k == 'base' else ''} & {lab} & {f1:.3f} & {fa:.1f} & "
                        f"{err:.1f} & {100 * v['confusion_other_group']:.1f} \\\\")
        rows.append("\\midrule")
    if rows:
        out["fusion_summary"] = ("\\begin{tabular}{lllrrrr}\n\\toprule\nrobot & split & estimator & mean F1 & max FA [\\%] & "
                                 "mean loc.\\ err [mm] & wrong group [\\%] \\\\\n\\midrule\n" + "\n".join(rows[:-1])
                                 + "\n\\bottomrule\n\\end{tabular}\n")
    return out


def pick_place_tables() -> dict[str, str]:
    """generated/pick_place[_<robot>].tex from figures/pick_place[_<robot>].json (scripts/pick_place_demo.py)."""
    out = {}
    for suffix in ("", "_ur5e_leap", "_vx300s_leap"):
        f = BTP_ROOT / "figures" / f"pick_place{suffix}.json"
        if not f.exists():
            continue
        res = json.loads(f.read_text())
        hand = bool(suffix)
        rows = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
                "object & true [g] & from current [g] & $|$err$|$ [g] & "
                + ("finger force true / est. [N] & finger F1" if hand else "grip true / est. [N] & jaw F1")
                + r" & placed \\", r"\midrule"]
        for o in res["objects"].values():
            rows.append(f"{o['label']} & {o['mass_true_g']:.0f} & {o['mass_est_mean_g']:.0f} $\\pm$ "
                        f"{o['mass_est_std_g']:.0f} & {o['mass_abs_err_g']:.0f} & "
                        f"{o['grip_true_N']:.{1 if hand else 2}f} / {o['grip_est_N']:.{1 if hand else 2}f} & "
                        f"{o['jaw_f1']:.3f} & {o['placed']}/{o['n']} \\\\")
        rows += [r"\bottomrule", r"\end{tabular}"]
        out[f"pick_place{suffix}"] = "\n".join(rows) + "\n"
    return out


FIGURES = ["fig_concept.pdf", "fig_process_vx300s.pdf", "fig_estimator_accuracy.pdf", "fig_observability.pdf",
           "fig_ablations.pdf", "fig_libero_tuning.pdf", "fig_libero_conditions.pdf", "fig_g0_plain_vs_oracle.pdf",
           "fig_main_sweep.pdf", "fig_wave_a_ladder.png", "fig_wave_a_scenarios.png",
           "fig_wave_a_arm_wx250s.png", "conditions_vx300s.png", "conditions_leap_right.png", "fig_train_eval_consistency.png",
           "fig_pick_place.png", "fig_pick_place_ur5e_leap.png", "fig_pick_place_vx300s_leap.png"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for f in FIGURES:
        if (BTP_ROOT / "figures" / f).exists():
            shutil.copy2(BTP_ROOT / "figures" / f, BTP_ROOT / "report" / "figures" / f)
    res = sweep()
    tables = {"sweep": sweep_table(res), "sweep_tasks": task_table(res), "ckpt": ckpt_table(res)}
    tables.update(feasibility_tables())
    tables.update(pick_place_tables())
    for k, v in tables.items():
        (OUT / f"{k}.tex").write_text(f"% generated by analysis/report_tables.py -- do not edit\n{v}")
        print("wrote", OUT / f"{k}.tex")


if __name__ == "__main__":
    main()
