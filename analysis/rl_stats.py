"""Statistics for the RL grasp matrix: each observation set vs blind, with uncertainty over seeds AND episodes.

Hierarchical bootstrap (resample seeds, then episodes within each resampled seed; 10 000 draws) of the difference
in full-task success and crushing rate, obs set minus blind, per robot. With 3 seeds per cell the seed level
dominates; a CI that excludes 0 means the difference survives both kinds of noise.

Also the force-channel ablation (svc/rl/ablate_force.py): the same episodes with the force channel set to its
training mean, paired episode by episode with eval.json.

  python analysis/rl_stats.py   ->  report/generated/rl_stats.tex, rl_ablation.tex, figures/fig_rl_ablation.png
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "report" / "generated"
FIG = ROOT / "report" / "figures"
ROBOTS = {"vx300s": "ViperX gripper", "ur5e_leap": "UR5e + LEAP", "vx300s_leap": "ViperX + LEAP"}
OBS = ("current", "svc_basic", "svc", "oracle", "cat", "svc_h10", "oracle_plus", "oracle_plus_h10")  # last four: svc/rl/obs_variants.py
SUCCESS, FAIL = "placed", "crushed"
B = 10_000


def runs(robot: str, base: Path | None = None, task: str = "grasp") -> dict[str, list[dict]]:
    """obs -> list over seeds of {"seed", "full": [outcome, ...] in seed order 10000..}"""
    out = defaultdict(list)
    for ev in sorted((base or ROOT / "data" / "rl" / robot).glob("*/eval.json")):
        e = json.loads(ev.read_text())
        if e.get("task", "grasp") != task:
            continue
        full = sorted((x for x in e["episodes"] if x["case"] == "full"), key=lambda x: x.get("seed", 0))
        out[e["obs"]].append(dict(seed=e["seed"], dir=ev.parent, full=[x["outcome"] for x in full]))
    return out


def hboot(groups: list[np.ndarray], rng) -> np.ndarray:
    """B bootstrap means of a two-level sample (seeds -> episodes)."""
    g = len(groups)
    res = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, g, g)
        res[b] = np.mean([groups[i][rng.integers(0, len(groups[i]), len(groups[i]))].mean() for i in pick])
    return res


def compare(rng) -> list[dict]:
    rows = []
    for robot, name in ROBOTS.items():
        r = runs(robot)
        if len(r.get("blind", [])) < 2:
            continue
        base = {k: hboot([np.array([o == k for o in s["full"]], float) for s in r["blind"]], rng)
                for k in (SUCCESS, FAIL)}
        for obs in OBS:
            if len(r.get(obs, [])) < 2:
                continue
            row = dict(robot=name, obs=obs, n_seeds=len(r[obs]), n_blind=len(r["blind"]))
            for k in (SUCCESS, FAIL):
                d = hboot([np.array([o == k for o in s["full"]], float) for s in r[obs]], rng) - base[k]
                row[k] = (float(np.mean(d)), *map(float, np.percentile(d, [2.5, 97.5])), float(np.mean(d > 0)))
            rows.append(row)
    return rows


def write_stats(rows: list[dict]) -> None:
    def cell(v):
        m, lo, hi, _ = v
        star = "$^*$" if lo > 0 or hi < 0 else ""
        return f"${m:+.2f}$ [{lo:+.2f}, {hi:+.2f}]{star}"
    lines = [r"\begin{tabular}{@{}llll@{}}", r"\toprule",
             r"robot & obs (seeds) & $\Delta$ placed vs blind & $\Delta$ crushed vs blind\\", r"\midrule"]
    last = None
    for r in rows:
        rob = r["robot"] if r["robot"] != last else ""
        if last and rob:
            lines.append(r"\midrule")
        last = r["robot"]
        lines.append(f"{rob} & \\code{{{r['obs']}}} ({r['n_seeds']} vs {r['n_blind']}) & {cell(r[SUCCESS])} & "
                     f"{cell(r[FAIL])}\\\\")
    if not rows:
        lines.append(r"\multicolumn{4}{c}{(no evaluated runs)}\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "rl_stats.tex").write_text("\n".join(lines) + "\n")
    (GEN / "rl_stats.json").write_text(json.dumps(rows, indent=1))


def _mcnemar(ref: list[bool], ab: list[bool]) -> dict:
    """Exact McNemar test on paired episodes: successes lost vs gained when the force channel is masked."""
    from scipy.stats import binomtest
    lost = sum(r and not a for r, a in zip(ref, ab))
    gained = sum(a and not r for r, a in zip(ref, ab))
    return dict(lost=lost, gained=gained, p=float(binomtest(lost, lost + gained).pvalue) if lost + gained else 1.0)


def ablation(sets=None, success=SUCCESS, fail=FAIL) -> list[dict]:
    """Paired by episode seed with eval.json. ablate_force.jsonl from svc/rl/ablate_force.py as of 2026-11-12 (env rebuilt
    per eval chunk, so each seed gets eval.json's scene; the earlier ablate_force_v1_unpaired.jsonl did not)."""
    rows = []
    for robot, name, r_runs in (sets or [(r, n, runs(r)) for r, n in ROBOTS.items()]):
        for obs, seeds in r_runs.items():
            for s in seeds:
                f = s["dir"] / "ablate_force.jsonl"
                if not f.exists():
                    continue
                ab = {json.loads(l)["seed"]: json.loads(l)["outcome"] for l in f.read_text().splitlines() if l}
                e = json.loads((s["dir"] / "eval.json").read_text())
                ref = {x["seed"]: x["outcome"] for x in e["episodes"] if x["case"] == "full" and "seed" in x}
                if not ref:   # older eval.json without per-episode seeds: episodes are in seed order
                    ref = {10_000 + i: o for i, o in enumerate(s["full"])}
                ks = sorted(set(ab) & set(ref))
                if len(ks) < 30:
                    continue
                rows.append(dict(robot=name, obs=obs, seed=s["seed"], n=len(ks),
                                 placed=np.mean([ref[k] == success for k in ks]),
                                 placed_abl=np.mean([ab[k] == success for k in ks]),
                                 crushed=np.mean([ref[k] == fail for k in ks]),
                                 crushed_abl=np.mean([ab[k] == fail for k in ks]),
                                 changed=np.mean([ab[k] != ref[k] for k in ks]),
                                 **_mcnemar([ref[k] == success for k in ks], [ab[k] == success for k in ks])))
    return rows


def write_ablation(rows: list[dict]) -> None:
    agg = defaultdict(list)
    for r in rows:
        agg[(r["robot"], r["obs"])].append(r)
    lines = [r"\begin{tabular}{@{}llrcccc@{}}", r"\toprule",
             r"robot & obs & seeds & placed & placed, force masked & crushed & crushed, masked\\", r"\midrule"]
    for (rob, obs), rs in agg.items():
        f = lambda k: f"{np.mean([r[k] for r in rs]):.2f}"
        lines.append(f"{rob} & \\code{{{obs}}} & {len(rs)} & {f('placed')} & {f('placed_abl')} & {f('crushed')} & "
                     f"{f('crushed_abl')}\\\\")
    if not agg:
        lines.append(r"\multicolumn{7}{c}{(ablation runs not finished yet)}\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "rl_ablation.tex").write_text("\n".join(lines) + "\n")
    (GEN / "rl_ablation.json").write_text(json.dumps(rows, indent=1, default=float))
    if not agg:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = list(agg)
    x = np.arange(len(keys))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True)
    for a, (k, t) in zip(ax, [("placed", "placed (full task)"), ("crushed", "crushed")]):
        m0 = [np.mean([r[k] for r in agg[c]]) for c in keys]
        m1 = [np.mean([r[k + "_abl"] for r in agg[c]]) for c in keys]
        a.bar(x - 0.2, m0, 0.38, color="#2a6f97", label="as trained")
        a.bar(x + 0.2, m1, 0.38, color="#c9a227", label="force masked")
        for i, c in enumerate(keys):
            for dx, kk in ((-0.2, k), (0.2, k + "_abl")):
                a.scatter([i + dx] * len(agg[c]), [r[kk] for r in agg[c]], s=10, color="#222", zorder=3)
        short = {"ViperX gripper": "gripper", "UR5e + LEAP": "UR5e", "ViperX + LEAP": "VX+LEAP"}
        a.set_xticks(x, [f"{short.get(r, r)}\n{o}" for r, o in keys], fontsize=7)
        a.set_title(t, fontsize=9)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("fraction of episodes")
    ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_rl_ablation.png", dpi=200)


TASK_SETS = [("weight_sort", "vx300s", "ViperX gripper", "placed", "wrong_bin")]


def pairing_checks() -> list[dict]:
    """Unmasked re-runs (ablate_check.jsonl) against eval.json: must agree on every episode for the pairing to hold."""
    out = []
    for f in sorted((ROOT / "data").glob("rl*/**/ablate_check.jsonl")):
        e = [x["outcome"] for x in json.loads((f.parent / "eval.json").read_text())["episodes"] if x["case"] == "full"]
        c = {json.loads(l)["seed"]: json.loads(l)["outcome"] for l in f.read_text().splitlines() if l}
        out.append(dict(run=str(f.parent.relative_to(ROOT)), n=len(c), agree=sum(e[k - 10_000] == v for k, v in c.items())))
    return out


def tasks(rng) -> dict:
    """Force-necessary tasks: each obs set vs blind (hierarchical bootstrap) and the force-masking test."""
    res = dict(compare=[], ablation=[])
    for task, robot, name, ok, bad in TASK_SETS:
        r = runs(robot, ROOT / "data" / "rl_tasks" / task / robot, task)
        if len(r.get("blind", [])) < 2:
            continue
        base = {k: hboot([np.array([o == k for o in s["full"]], float) for s in r["blind"]], rng) for k in (ok, bad)}
        for obs in OBS:
            if len(r.get(obs, [])) < 2:
                continue
            row = dict(task=task, robot=name, obs=obs, n_seeds=len(r[obs]), n_blind=len(r["blind"]))
            for k in (ok, bad):
                d = hboot([np.array([o == k for o in s["full"]], float) for s in r[obs]], rng) - base[k]
                row[k] = (float(np.mean(d)), *map(float, np.percentile(d, [2.5, 97.5])), float(np.mean(d > 0)))
            res["compare"].append(row)
        res["ablation"] += [dict(task=task, **x) for x in ablation([(robot, name, r)], ok, bad)]
    lines = [r"\begin{tabular}{@{}lll@{}}", r"\toprule",
             r"task, obs (seeds) & $\Delta$ success vs blind & $\Delta$ force failure vs blind\\", r"\midrule"]
    for row in res["compare"]:
        ok, bad = [k for k in row if isinstance(row[k], tuple)]
        c = lambda v: f"${v[0]:+.2f}$ [{v[1]:+.2f}, {v[2]:+.2f}]" + ("$^*$" if v[1] > 0 or v[2] < 0 else "")
        lines.append(f"{row['task'].replace('_', ' ')}, \\code{{{row['obs']}}} ({row['n_seeds']} vs {row['n_blind']}) & "
                     f"{c(row[ok])} & {c(row[bad])}\\\\")
    if not res["compare"]:
        lines.append(r"\multicolumn{3}{c}{(not enough seeds yet)}\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "rl_tasks_stats.tex").write_text("\n".join(lines) + "\n")
    (GEN / "rl_tasks_stats.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def main():
    GEN.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = compare(rng)
    write_stats(rows)
    for r in rows:
        print(f"{r['robot']:15s} {r['obs']:10s} dplaced {r[SUCCESS][0]:+.2f} [{r[SUCCESS][1]:+.2f},{r[SUCCESS][2]:+.2f}]"
              f"  dcrushed {r[FAIL][0]:+.2f} [{r[FAIL][1]:+.2f},{r[FAIL][2]:+.2f}]")
    ab = ablation()
    write_ablation(ab)
    print(f"ablation: {len(ab)} runs")
    t = tasks(rng)
    for r in t["compare"]:
        print("task", r["task"], r["obs"], {k: [round(x, 2) for x in v[:3]] for k, v in r.items() if isinstance(v, tuple)})
    for r in t["ablation"]:
        print("task ablation", r["task"], r["obs"], r["seed"], f"{r['placed']:.2f}->{r['placed_abl']:.2f}",
              f"wrong {r['crushed']:.2f}->{r['crushed_abl']:.2f}", f"lost {r['lost']} gained {r['gained']} p={r['p']:.2g}")
    chk = pairing_checks()
    (GEN / "rl_ablation_checks.json").write_text(json.dumps(chk, indent=1))
    for c in chk:
        print("pairing check", c["run"], f"{c['agree']}/{c['n']}")


if __name__ == "__main__":
    main()
