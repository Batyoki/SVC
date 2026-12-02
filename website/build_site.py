"""Build the project website (website/site/) from the repository's results: every number on the page is read from
the same files the paper uses, every video is re-encoded for the web from the run that produced it.

    python website/build_site.py                 # -> website/site/index.html + assets/ + files/
    python -m http.server -d website/site 8000   # view at http://localhost:8000

Re-run after new results land (weight sorting, peg insertion, more media): tables, video lists and downloads
refresh; videos already encoded are kept. Needs ffmpeg (imageio-ffmpeg's binary is used if none is on PATH) and,
for the PDF figures, pdftoppm (set PDFTOPPM=/path/to/pdftoppm if it is not on PATH; figures already converted
are kept).
"""

from __future__ import annotations

import csv
import html
import json
import os
import shutil
import statistics as st
import subprocess
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "website"
SITE = WEB / "site"
ASSETS, FILES = SITE / "assets", SITE / "files"

ROBOT = {"vx300s": "ViperX 300 s gripper", "ur5e_leap": "UR5e + LEAP hand", "vx300s_leap": "ViperX + LEAP hand"}
OBS_ORDER = ("blind", "current", "cat", "svc_basic", "svc", "svc_h10", "oracle", "oracle_plus", "oracle_plus_h10")
OBS_NOTE = {"blind": "no force", "current": "raw motor torques", "svc_basic": "observer wrench + grip",
            "svc": "improved current-based channel", "oracle": "true F/T + tactile",
            "cat": "Current-as-Touch-style: raw current + joint history (10 steps)",
            "svc_h10": "svc channel with 10-step history", "oracle_plus": "oracle + true mass, onset, contact",
            "oracle_plus_h10": "oracle_plus with 10-step history"}
SHOWCASE = {  # robot -> showcase folder (scripted pick-and-place with the estimator in the loop)
    "vx300s": "data/showcase/pick_place",
    "ur5e_leap": "data/showcase/pick_place_ur5e_leap",
    "vx300s_leap": "data/showcase/pick_place_vx300s_leap",
}
FIGURES = [  # (source, caption) -- PDFs are converted to PNG
    ("report/figures/fig_concept.pdf", ""),
    ("report/figures/fig_observability.pdf", ""),
    ("report/figures/fig_main_sweep.pdf", ""),
    ("report/figures/fig_rl_matrix_free.png", ""),
    ("report/figures/fig_rl_matrix.png", ""),
    ("report/figures/fig_rl_ablation.png", ""),
    ("report/figures/fig_rl_tasks.png", ""),
]
DOWNLOADS = [("report/paper/paper.pdf", "paper.pdf"), ("report/main.pdf", "report.pdf"),
             ("report/slides/SVC_final.pptx", "slides.pptx")]


# ---------------------------------------------------------------- tools
def ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def encode(src: Path, dst: Path, width: int = 1280, crf: int = 28) -> bool:
    """H.264 / yuv420p / faststart, no audio, at most `width` wide. Skips if dst is newer than src."""
    if not src.exists():
        return False
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    vf = f"scale='min({width},iw)':-2"
    subprocess.run([ffmpeg(), "-v", "error", "-y", "-i", str(src), "-vf", vf, "-c:v", "libx264", "-preset", "slow",
                    "-crf", str(crf), "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(dst)], check=True)
    return True


def poster(video: Path, dst: Path, at: float = 1.0) -> None:
    if dst.exists() and dst.stat().st_mtime >= video.stat().st_mtime:
        return
    subprocess.run([ffmpeg(), "-v", "error", "-y", "-ss", str(at), "-i", str(video), "-frames:v", "1",
                    "-vf", "scale='min(960,iw)':-2", "-q:v", "4", str(dst)], check=True)


def figure(src: Path) -> str | None:
    """Copy or convert one figure into assets/fig; return its site path or None."""
    out = ASSETS / "fig" / (src.stem + ".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix == ".png" and src.exists():
        shutil.copy2(src, out)
    elif src.suffix == ".pdf" and src.exists() and not (out.exists() and out.stat().st_mtime >= src.stat().st_mtime):
        exe = os.environ.get("PDFTOPPM") or shutil.which("pdftoppm")
        if exe:
            subprocess.run([exe, "-png", "-r", "160", "-singlefile", str(src), str(out.with_suffix(""))], check=True)
    return f"assets/fig/{out.name}" if out.exists() else None


def esc(x) -> str:
    return html.escape(str(x))


def rel(p: Path) -> str:
    return str(p.relative_to(SITE))


# ---------------------------------------------------------------- tables
def ledger() -> list[dict]:
    p = ROOT / "figures" / "rl_runs.csv"
    return list(csv.DictReader(p.open())) if p.exists() else []


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def ms(v: list[float]) -> str:
    if not v:
        return "&ndash;"
    return f"{st.mean(v):.2f}" + (f" <span class=sd>&plusmn; {st.stdev(v):.2f}</span>" if len(v) > 1 else "")


def table_matrix(rows: list[dict]) -> str:
    cell = defaultdict(list)
    for r in rows:
        if r["batch"] != "rl" or r["task"] != "grasp" or fnum(r["eval_success_full"]) is None:
            continue
        cell[(r["robot"], r["obs"])].append(r)
    out = ["<table><thead><tr><th>robot</th><th>observation</th><th class=n>seeds</th><th class=n>placed, full task</th>"
           "<th class=n>crushed</th><th class=n>placed, handed over</th></tr></thead><tbody>"]
    for robot in ROBOT:
        obs = [o for o in OBS_ORDER if (robot, o) in cell]
        for i, o in enumerate(obs):
            rs = cell[(robot, o)]
            g = lambda k: [fnum(r[k]) for r in rs if fnum(r[k]) is not None]
            out.append(f"<tr{' class=grp' if i == 0 else ''}><td>{esc(ROBOT[robot]) if i == 0 else ''}</td>"
                       f"<td><code>{o}</code></td><td class=n>{len(rs)}</td><td class=n>{ms(g('eval_success_full'))}</td>"
                       f"<td class=n>{ms(g('eval_crushed_full'))}</td><td class=n>{ms(g('eval_success_handover'))}</td></tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def table_stats() -> str:
    p = ROOT / "report" / "generated" / "rl_stats.json"
    if not p.exists():
        return "<p class=muted>(not computed yet)</p>"
    rows = json.loads(p.read_text())

    def c(v):
        star = " class=sig" if v[1] > 0 or v[2] < 0 else ""
        return f"<td class=n{star}>{v[0]:+.2f} <span class=sd>[{v[1]:+.2f}, {v[2]:+.2f}]</span></td>"
    out = ["<table><thead><tr><th>robot</th><th>observation (seeds)</th><th class=n>&Delta; placed vs blind</th>"
           "<th class=n>&Delta; crushed vs blind</th></tr></thead><tbody>"]
    last = None
    for r in rows:
        out.append(f"<tr{' class=grp' if r['robot'] != last else ''}><td>{esc(r['robot']) if r['robot'] != last else ''}"
                   f"</td><td><code>{r['obs']}</code> ({r['n_seeds']} vs {r['n_blind']})</td>{c(r['placed'])}"
                   f"{c(r['crushed'])}</tr>")
        last = r["robot"]
    out.append("</tbody></table>")
    return "\n".join(out)


def table_ablation() -> str:
    p = ROOT / "report" / "generated" / "rl_ablation.json"
    if not p.exists():
        return "<p class=muted>(not run yet)</p>"
    rows = json.loads(p.read_text())
    out = ["<table><thead><tr><th>run</th><th class=n>placed</th><th class=n>force masked</th>"
           "<th class=n>successes lost / gained</th><th class=n>McNemar p</th></tr></thead><tbody>"]
    last = None
    for r in rows:
        if r["placed"] < 0.05 and r["placed_abl"] < 0.05:
            continue                                   # runs that never learned: nothing to ablate
        sig = " class=sig" if r.get("p", 1) < 0.05 else ""
        out.append(f"<tr{' class=grp' if r['robot'] != last else ''}><td>{esc(r['robot'])} <code>{r['obs']}</code> "
                   f"s{r['seed']}</td><td class=n>{r['placed']:.2f}</td><td class=n>{r['placed_abl']:.2f}</td>"
                   f"<td class=n>{r.get('lost', '')} / {r.get('gained', '')}</td><td class=n{sig}>{r.get('p', 1):.1e}"
                   f"</td></tr>")
        last = r["robot"]
    out.append("</tbody></table>")
    return "\n".join(out)


def table_weight_sort() -> str:
    """Weight sorting on the gripper per observation set: success and tray accuracy, as trained and force masked."""
    base = ROOT / "data" / "rl_tasks" / "weight_sort" / "vx300s"
    cells = defaultdict(list)
    for ev in sorted(base.glob("*/eval.json")):
        e = json.loads(ev.read_text())
        ab = ev.parent / "ablate_force.jsonl"
        m = [json.loads(l)["outcome"] for l in ab.read_text().splitlines() if l] if ab.exists() else None
        cells[e["obs"]].append((e["placed"], e["wrong_bin"], m))
    if not cells:
        return ""
    acc = lambda p, w: p / (p + w) if p + w > 0 else None
    f = lambda v: "&ndash;" if not v else f"{st.mean(v):.2f}"
    out = ["<table><thead><tr><th>observation</th><th class=n>seeds</th><th class=n>success</th>"
           "<th class=n>right tray, of objects on a tray</th><th class=n>success, force masked</th>"
           "<th class=n>right tray, masked</th></tr></thead><tbody>"]
    for o in ("blind", "current", "svc", "oracle"):
        if o not in cells:
            continue
        v = cells[o]
        ms_ = [(x[2].count("placed") / len(x[2]), x[2].count("wrong_bin") / len(x[2])) for x in v if x[2]]
        a1 = [a for a in (acc(p, w) for p, w, _ in v) if a is not None]
        a2 = [a for a in (acc(p, w) for p, w in ms_) if a is not None]
        out.append(f"<tr><td><code>{o}</code></td><td class=n>{len(v)}</td><td class=n>{f([x[0] for x in v])}</td>"
                   f"<td class=n>{f(a1)}</td><td class=n>{f([p for p, _ in ms_])}</td><td class=n>{f(a2)}</td></tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def table_tasks(rows: list[dict]) -> str:
    rb = ROOT / "data" / "rl_tasks" / "rule_baselines.json"
    rl = [r for r in rows if r["task"] != "grasp" and fnum(r["eval_success_full"]) is not None]
    out = []
    if rl:
        cell = defaultdict(list)
        for r in rl:
            cell[(r["task"], r["robot"], r["obs"])].append(fnum(r["eval_success_full"]))
        out.append("<table><thead><tr><th>task</th><th>robot</th><th>observation</th><th class=n>seeds</th>"
                   "<th class=n>success, full task</th></tr></thead><tbody>")
        for (t, rob, o), v in sorted(cell.items()):
            out.append(f"<tr><td>{t}</td><td>{esc(ROBOT.get(rob, rob))}</td><td><code>{o}</code></td>"
                       f"<td class=n>{len(v)}</td><td class=n>{ms(v)}</td></tr>")
        out.append("</tbody></table>")
    else:
        out.append("<p class=note>RL on these tasks is running on the cluster now (weight sorting first, then peg "
                   "insertion). This table fills in when their evaluations are written; rebuild the site to refresh.</p>")
    if rb.exists():
        b = json.loads(rb.read_text())
        ws, wp = b.get("weight_sort_ur5e_leap", {}), b.get("wipe_vx300s", {})
        g = lambda o, k: f"{o[k]:.2f}" if o and k in o else "&ndash;"
        out.append("<table><thead><tr><th>hand-written rule policy (feasibility)</th><th class=n>blind</th>"
                   "<th class=n>svc</th><th class=n>true force</th></tr></thead><tbody>")
        out.append(f"<tr><td>weight sort: right tray called (UR5e + LEAP)</td><td class=n>{g(ws.get('blind'), 'weight_call')}"
                   f"</td><td class=n>{g(ws.get('svc'), 'weight_call')}</td><td class=n>{g(ws.get('oracle'), 'weight_call')}</td></tr>")
        out.append(f"<tr><td>wipe: plate coverage (ViperX)</td><td class=n>{g(wp.get('blind'), 'coverage')}</td>"
                   f"<td class=n>{g(wp.get('svc'), 'coverage')}</td><td class=n>{g(wp.get('oracle'), 'coverage')}</td></tr>")
        out.append(f"<tr><td>wipe: relative force error (lower is better)</td><td class=n>{g(wp.get('blind'), 'force_rel_rmse')}"
                   f"</td><td class=n>{g(wp.get('svc'), 'force_rel_rmse')}</td><td class=n>{g(wp.get('oracle'), 'force_rel_rmse')}</td></tr>")
        out.append("</tbody></table>")
    return "\n".join(out)


BATCH_NOTES = [  # (batch, date, what changed, what we learned) -- from report/sections/085_upcoming.tex
    ("rl_pilot_v1", "11-03", "from scratch, open hand away from the object",
     "nothing learned: standing still was safest (+10 is far, a crush costs -5 at once)"),
    ("rl_pilot_v2", "11-03", "80 % of episodes start part-way along a scripted plan",
     "still nothing: the horizon ended before the scripted plan itself finished -- the environment was at fault"),
    ("rl_pilot_v3", "11-04", "environment fixes (horizon, scoring)", "the gripper learns in 1-2 M steps; the hands do not"),
    ("rl_pilot_v4", "11-04", "grip averaging, squeeze cost, finer hand grip", "hands still place at most 1 %"),
    ("rl_pilot_v5", "11-04", "shaping keeps its top value once placed", "gripper svc 0.52 at 2.4 M steps"),
    ("rl_pilot_v6", "11-04", "residual hand control on the scripted plan", "both hands learn within 0.6 M steps"),
    ("rl_matrix_v1", "11-05", "first full matrix", "blind matched every force channel: the task let blind policies cheat; redesigned"),
    ("rl_pilot_v7", "11-05", "redesigned task (occlusion, hidden fragility, tray error)", "svc ahead of blind at equal steps on one seed"),
    ("rl_blockA_v1", "11-06", "block A, 15 M steps", "training success hid a missing grasp: 11 of 14 runs placed nothing from the full task"),
    ("rl_pilot_v8", "11-07", "fix v1: half the episodes from the full task, miss cost", "reward hacking: losing the object beat waiting"),
    ("rl_pilot_v9", "11-07", "fix v2: every failure pays the time cost", "the full task is learned with 80 % handovers"),
    ("rl_pilot_v10", "11-07", "least plan progress per step for the hands", "ViperX + LEAP learns the full task"),
    ("rl_blockA_v2_free", "11-08", "block A again, free Cartesian gripper", "0 of 15 runs learn the grasp: exploration, not sensing"),
    ("rl_pilot_v11", "11-08", "residual control for the gripper too", "every observation set learns (0.38-0.52 placed in 5 h)"),
    ("rl", "11-09/11", "final matrix: 3 robots x 5 observation sets x 3 seeds", "see results above"),
]


def table_ledger(rows: list[dict]) -> str:
    by = defaultdict(list)
    for r in rows:
        by[r["batch"]].append(r)
    out = ["<table class=ledger><thead><tr><th>batch</th><th>date</th><th class=n>runs</th><th>change</th>"
           "<th>outcome</th></tr></thead><tbody>"]
    for b, d, what, learned in BATCH_NOTES:
        out.append(f"<tr><td><code>{b}</code></td><td>{d}</td><td class=n>{len(by.get(b, []))}</td><td>{esc(what)}</td>"
                   f"<td>{esc(learned)}</td></tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


# ---------------------------------------------------------------- media
def showcase() -> dict:
    data = {}
    for robot, folder in SHOWCASE.items():
        src = ROOT / folder
        items = []
        for d in sorted(p for p in src.iterdir() if p.is_dir()) if src.exists() else []:
            dst = ASSETS / "showcase" / robot / f"{d.name}.mp4"
            if encode(d / "combined.mp4", dst):
                poster(dst, dst.with_suffix(".jpg"), 8.0)
                title = (d / "README.md").read_text().splitlines()[0].lstrip("# ") if (d / "README.md").exists() else d.name
                items.append(dict(name=d.name.replace("_", " "), title=title, src=rel(dst), poster=rel(dst.with_suffix(".jpg"))))
        data[robot] = dict(label=ROBOT[robot], items=items)
    return data


def episode_cards(run_glob: str, limit_per_robot: int = 8) -> str:
    """camera + force video pairs written by svc/rl/run_media.py for the final runs."""
    cards = []
    count = defaultdict(int)
    for media in sorted(ROOT.glob(run_glob)):
        run = media.parent
        robot = run.parent.name
        obs = run.name.split("-")[0].rsplit("_s", 1)[0]
        seed = run.name.rsplit("_s", 1)[-1]
        for ep in sorted(media.glob("ep*_*")):
            if count[robot] >= limit_per_robot or not (ep / "camera.mp4").exists():
                continue
            outcome = ep.name.split("_", 1)[1]
            base = ASSETS / "rl" / robot / f"{run.name}_{ep.name}"
            cam, frc = base.with_name(base.name + "_camera.mp4"), base.with_name(base.name + "_force.mp4")
            encode(ep / "camera.mp4", cam, 960)
            has_force = encode(ep / "force.mp4", frc, 960)
            poster(cam, cam.with_suffix(".jpg"), 0.5)
            ok = outcome in ("placed", "inserted", "wiped")
            cards.append(
                f"<figure class=ep><div class=pair>"
                f"<video src='{rel(cam)}' poster='{rel(cam.with_suffix('.jpg'))}' muted playsinline preload=none controls></video>"
                + (f"<video src='{rel(frc)}' muted playsinline preload=none></video>" if has_force else "")
                + f"</div><figcaption><b>{esc(ROBOT.get(robot, robot))}</b>, <code>{obs}</code>, seed {seed}: "
                f"<span class='{'ok' if ok else 'bad'}'>{outcome}</span></figcaption></figure>")
            count[robot] += 1
    return "\n".join(cards)


def ablation_videos() -> str:
    out = []
    for v in sorted(ROOT.glob("data/rl/*/*/media/ablate_ep*/side_by_side.mp4")):
        run = v.parents[2]
        dst = ASSETS / "ablation" / f"{run.parent.name}_{run.name}_{v.parent.name}.mp4"
        encode(v, dst, 1280)
        poster(dst, dst.with_suffix(".jpg"), 2.0)
        obs = run.name.split("-")[0].rsplit("_s", 1)[0]
        out.append(f"<figure><video src='{rel(dst)}' poster='{rel(dst.with_suffix('.jpg'))}' controls muted playsinline "
                   f"preload=none></video><figcaption>{esc(ROBOT.get(run.parent.name, run.parent.name))}, <code>{obs}</code> "
                   f"seed {run.name.rsplit('_s', 1)[-1]}, {v.parent.name.replace('ablate_ep', 'episode ')}: left as trained, "
                   f"right with the force input masked.</figcaption></figure>")
    return "\n".join(out) or ("<p class=note>The side-by-side renders are being produced on the cluster "
                              "(<code>svc/rl/ablate_media.py</code>); rebuild the site when they exist.</p>")


# ---------------------------------------------------------------- page
def preview(page: str) -> str:
    """The same page for a hosted preview that adds its own document skeleton and theme switch and cannot serve
    file downloads: no doctype/html/head/body wrappers, no theme button, no download links."""
    import re
    page = re.sub(r"<!--THEME-->.*?<!--/THEME-->", "", page, flags=re.S)
    page = re.sub(r"<!--DL-->.*?<!--/DL-->", "<p class=muted style='text-align:center;font-family:var(--sans)'>"
                  "Paper, report and slides: <code>report/</code> in the project repository.</p>", page, flags=re.S)
    head = page.split("<head>", 1)[1].split("</head>", 1)[0]
    body = page.split("<body>", 1)[1].split("</body>", 1)[0]
    head = "\n".join(l for l in head.splitlines() if "<meta charset" not in l and 'name="viewport"' not in l)
    return head.strip() + "\n" + body.strip() + "\n"


def main():
    SITE.mkdir(parents=True, exist_ok=True)
    rows = ledger()
    figs = {Path(s).stem: figure(ROOT / s) for s, _ in FIGURES}
    FILES.mkdir(parents=True, exist_ok=True)
    links = []
    for src, name in DOWNLOADS:
        if (ROOT / src).exists():
            shutil.copy2(ROOT / src, FILES / name)
            links.append(name)
    final_cards = episode_cards("data/rl/*/*/media")
    pilot_cards = episode_cards("data/rl_pilot_v11/*/*/media") + episode_cards("data/rl_pilot_v9/*/*/media", 2) + \
        episode_cards("data/rl_pilot_v10/*/*/media", 2)

    def img(stem, alt):
        p = figs.get(stem)
        return f"<img src='{p}' alt='{esc(alt)}' loading=lazy>" if p else f"<p class=muted>({esc(alt)}: figure not built)</p>"
    n_eval = sum(fnum(r["eval_success_full"]) is not None for r in rows)
    sub = {
        "SHOWCASE_JSON": json.dumps(showcase()),
        "FIG_CONCEPT": img("fig_concept", "SVC pipeline"),
        "FIG_OBS": img("fig_observability", "CRLB observability"),
        "FIG_SWEEP": img("fig_main_sweep", "LIBERO-Object sweep"),
        "FIG_FREE": img("fig_rl_matrix_free", "free-control gripper matrix"),
        "FIG_MATRIX": img("fig_rl_matrix", "final grasp matrix"),
        "FIG_ABLATION": img("fig_rl_ablation", "force-masking ablation"),
        "FIG_TASKS": f"<figure>{img('fig_rl_tasks', 'force-necessary tasks')}<figcaption>RL on the force-necessary tasks, per seed.</figcaption></figure>" if figs.get("fig_rl_tasks") else "",
        "TABLE_MATRIX": table_matrix(rows),
        "TABLE_STATS": table_stats(),
        "TABLE_ABLATION": table_ablation(),
        "TABLE_TASKS": table_tasks(rows),
        "TABLE_WEIGHT_SORT": table_weight_sort(),
        "TABLE_LEDGER": table_ledger(rows),
        "FINAL_CARDS": final_cards or "<p class=note>Videos of the final policies are being rendered on the cluster; "
                                      "the pilot-11 episodes below use the same task and control.</p>",
        "PILOT_CARDS": pilot_cards,
        "ABLATION_VIDEOS": ablation_videos(),
        "N_RUNS": str(len(rows)), "N_EVAL": str(n_eval),
        "LINK_PAPER": "files/paper.pdf" if "paper.pdf" in links else "#",
        "LINK_REPORT": "files/report.pdf" if "report.pdf" in links else "#",
        "LINK_SLIDES": "files/slides.pptx" if "slides.pptx" in links else "#",
        "BUILD_DATE": date.today().isoformat(),
    }
    page = (WEB / "template.html").read_text()
    for k, v in sub.items():
        page = page.replace("{{" + k + "}}", v)
    missing = [x.split("}}")[0] for x in page.split("{{")[1:]]
    assert not missing, f"unfilled placeholders: {missing}"
    (SITE / "index.html").write_text(page.replace("<!--THEME-->", "").replace("<!--/THEME-->", "")
                                     .replace("<!--DL-->", "").replace("<!--/DL-->", ""))
    (SITE / "preview.html").write_text(preview(page))
    size = sum(f.stat().st_size for f in SITE.rglob("*") if f.is_file()) / 1e6
    print(f"wrote {SITE / 'index.html'} ({size:.1f} MB with assets)")


if __name__ == "__main__":
    main()
