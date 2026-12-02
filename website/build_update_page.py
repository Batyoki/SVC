"""Update page for the project website (2026-11-16): the results that landed after the 11-13 build (cross-sensor,
noise-matched, weight sorting with every observation set, out-of-range masses) and the audit summary. Does not touch
index.html: it writes site/update_2026-11-16.html and site/index_v2.html (= index.html plus a banner link).

    python website/build_update_page.py
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "website" / "site"
INDEX = SITE / "index.html"
OUT = SITE / "update_2026-11-16.html"


def esc(x) -> str:
    return str(x).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def f3(x) -> str:
    return "-" if x is None else f"{x:.3f}"


def table(head: list[str], rows: list[list], cls: str = "") -> str:
    h = "".join(f"<th>{esc(c)}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table class='{cls}'><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def main() -> None:
    index = INDEX.read_text()
    style = re.search(r"<style>.*?</style>", index, re.S).group(0)
    xe = json.loads((ROOT / "data/xeval_stage/xeval_results.json").read_text())
    nm = json.loads((ROOT / "data/xeval_stage/nm_results.json").read_text())
    ws = json.loads((ROOT / "report/review/audit_rl_weight_sort.json").read_text())

    def ci(d):
        return f"{d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"

    xrows = [
        ["trained on current, tested with perfect contact", f3(xe["svc_point->svc_point"]["mean"]) + " &rarr; " + f3(xe["svc_point->oracle"]["mean"]), ci(xe["delta svc_point->oracle vs matched"]), "5"],
        ["trained on perfect contact, tested with current", f3(xe["oracle->oracle"]["mean"]) + " &rarr; " + f3(xe["oracle->svc_point"]["mean"]), ci(xe["delta oracle->svc_point vs matched"]), "5"],
        ["overlay removed, current-trained", f3(xe["svc_point->svc_point"]["mean"]) + " &rarr; " + f3(xe["svc_point->plain"]["mean"]), ci(xe["delta svc_point->plain vs matched"]), "3"],
        ["overlay removed, perfect-trained", f3(xe["oracle->oracle"]["mean"]) + " &rarr; " + f3(xe["oracle->plain"]["mean"]), ci(xe["delta oracle->plain vs matched"]), "3"],
    ]
    nrows = []
    for key, tr, te in [("oracle_nm->svc_point", "perfect + noise model", "current"), ("oracle->svc_point", "perfect", "current"),
                        ("svc_point->svc_point", "current", "current"), ("oracle_nm->oracle", "perfect + noise model", "perfect"),
                        ("oracle->oracle", "perfect", "perfect"), ("svc_point->oracle", "current", "perfect")]:
        ps = nm[key]["per_seed"]
        nrows.append([tr, te, *[f3(x) for x in ps], f"<b>{f3(nm[key]['mean'])}</b>"])
    nd = [["noise-matched policy, current minus perfect", ci(nm["noise-matched policy: current minus perfect"])],
          ["on current: noise-matched minus plain perfect training", ci(nm["on current: noise-matched minus plain-perfect training"])],
          ["on current: noise-matched minus trained on current", ci(nm["on current: noise-matched minus trained-on-current"])]]
    order = ["svc", "oracle_plus", "svc_h10", "blind", "oracle", "cat", "current", "svc_basic"]
    wrows = []
    for obs in order:
        s = ws["summary"][obs]
        runs = sorted((r for r in ws["runs"] if r["obs"] == obs), key=lambda r: r["seed"])
        acc = " / ".join("-" if r["tray_acc"] is None else f"{r['tray_acc']:.2f}" for r in runs)
        wrows.append([f"<code>{obs}</code>", f3(s["placed_all"]), f"{s['n_learned']}/{s['n_seeds']}", f3(s["placed_learned"]), acc])
    ood = []
    for run in sorted((ROOT / "data/rl_tasks/weight_sort/vx300s").glob("*/eval_ood_mass.json")):
        e = json.loads(run.read_text())
        obs = run.parent.name.split("-")[0]
        ood.append([f"<code>{obs}</code> s{run.parent.name[-1]}", *[f"{e[k]['tray_acc']:.2f}" for k in ("train", "light_lighter", "heavy_heavier", "gap_narrow")]])

    body = f"""
<main>
<header class="title">
<h1>Update, 2026-11-16<small>Results that landed after the 2026-11-13 build, and a project audit</small></h1>
<p><a href="index.html">&larr; back to the main page</a></p>
</header>

<h2 id="xsensor">1&ensp;The contact image as a sensor-agnostic interface</h2>
<p>The overlay lives on the robot's surface, so any contact source draws the same picture. We took the trained
LIBERO policies and changed only the contact source at test time (<code>svc/cross_eval.py</code>, no retraining;
paired hierarchical bootstrap over seeds and tasks, 95&thinsp;% intervals).</p>
{table(["swap", "success", "change vs matched source", "seeds"], xrows)}
<p>A policy trained on the current-based overlay keeps its success with perfect contact; one trained on perfect
contact drops on current. Deployed on perfect contact, the current-trained policy beats the perfect-trained one by
{ci({'mean': 0.107, 'ci95': [0.022, 0.195]})}. Both collapse without the overlay: the policies use it.</p>

<h3>Noise-matched training (5 seeds)</h3>
<p>An error model of the estimator (confidence by contact force, AR(1) persistence, location and force errors;
<code>svc/data/noise_matched.py</code>, fitted on demos 30&ndash;49, checked on 0&ndash;29: finger F1 0.973 vs 0.977,
location error 40.8 vs 40.7&thinsp;mm) was used to draw perfect contact with the estimator's errors.</p>
{table(["trained on", "tested with", "s0", "s1", "s2", "s3", "s4", "mean"], nrows)}
{table(["paired difference", "mean [95 % CI]"], nd)}
<p>The swap drop is gone: it is explained by the estimator's error statistics, so the interface can be reached from
either side. The level is not explained: 0.80 against 0.914 for training on current, with a larger seed spread
(sd 0.16 vs 0.025). Overlay coverage is ruled out (noise-matched 0.93&thinsp;% of wrist pixels, current 0.85&thinsp;%,
perfect 3.10&thinsp;%), and so is the earlier &ldquo;the oracle flickers&rdquo; explanation (true contact switches on
and off 2.7 times per episode, the estimator 3.0). Left: the timing of errors (the model flickers 1.8&times; as often
as the real estimator, whose misses come in runs) and errors that follow the robot's own motion. One measured
difference between the two overlays: the oracle draws the Panda's <em>hand</em> group in 22&thinsp;% of frames, the
estimator detects it in 6&thinsp;%.</p>

<h2 id="ws">2&ensp;Weight sorting: every observation set, by tray accuracy</h2>
<p>The three sets queued on 11-13 finished (3 seeds each, 8&thinsp;M steps, the same 150 evaluation episodes).
Tray accuracy = placed / (placed + wrong tray); a seed is &ldquo;learned&rdquo; if it is not at 100&thinsp;% timeout.</p>
{table(["obs set", "placed, all seeds", "learned seeds", "placed, learned", "tray accuracy per seed"], wrows)}
<p>The current-based estimate matches an ideal sensor given the same mass feature (<code>oracle_plus</code>) and
does not beat it; a ten-step history does not help; every set without a mass feature sorts at chance by always
choosing one tray (<code>svc</code>, <code>svc_h10</code>, <code>oracle_plus</code>: exact binomial against 0.5,
p &lt; 10<sup>&minus;10</sup> per seed). The headline &ldquo;0.43 vs 0.08&rdquo; for <code>cat</code> and
<code>current</code> mixes this with training collapse, so tray accuracy is the number to quote.</p>
<h3>Out-of-range masses</h3>
<p>Tray accuracy on 100 new episodes per range and seed (<code>svc/rl/eval_ood_mass.py</code>): training ranges,
lighter light objects (0.02&ndash;0.05&thinsp;kg), heavier heavy ones (0.35&ndash;0.40&thinsp;kg), and a narrowed gap
(0.12&ndash;0.17 vs 0.20&ndash;0.25&thinsp;kg).</p>
{table(["run", "in range", "lighter", "heavier", "narrow gap"], ood)}

<h2 id="audit">3&ensp;Audit (2026-11-16)</h2>
<p>A full pass over the code, the pipeline, the statistics and every headline number
(<code>report/review/audit_2026-11-16.md</code>). Nothing was retrained. Every number on this site and in the
defense pack was traced to its JSON or log and recomputed where a script exists; all reproduce. The main sweep's
<code>svc_point</code> result also holds under an exact permutation test (p = 1/252 = 0.004 one-sided; every
<code>svc_point</code> seed above every plain seed) and a Holm correction over the seven conditions.</p>
<ul class="plain">
<li><b>Friction identification can learn a contact as friction.</b> The RLS updates whenever every group's smoothed
P(contact) is below 0.2, a flag that lags the residual. A v2 with an innovation gate exists
(<code>svc/estimator/svc_estimator_v2.py</code>); v1 is unchanged and v2 reproduces it at the defaults.</li>
<li><b>The particle filter forgets on one weak step</b>; v2 adds a hold. Both guards were measured on held-out
probe episodes (<code>analysis/audit_estimator_v2.py</code>).</li>
<li><b>The imitation oracle is not the estimator's picture with a perfect source</b>: opacity 1.0 vs 0.85&middot;P,
raw spike forces, and the hand group drawn 22&thinsp;% vs detected 6&thinsp;% of frames. &ldquo;svc beats oracle&rdquo;
has an untested confound; an oracle without the hand group is the proposed test.</li>
<li><b>Evaluation scenes depend on the chunking</b> of the RL evaluation (one extra random draw once the handover
bank holds eight states). Comparisons are paired because every run uses the same chunking; a fix needs a full CPU
re-evaluation.</li>
<li><b>Location error is conditional on detection</b> (true-positive steps only).</li>
<li>Smaller: the camera prior's reductions are &minus;25 to &minus;53&thinsp;% by group and raise Panda finger false
alarms to 2.1&thinsp;%; the 90&thinsp;% coverage is scored after adding the CRLB to the particle covariance; the
LIBERO training datasets live on one node's local disk; no unit test covers the scoring code.</li>
</ul>
<p>Proposed next (none started): the oracle controls above; adopting the v2 guards if they do not lose; the
unconditional scene draw and re-evaluation; archiving the datasets; a sensitivity sweep over the hand-picked
estimator constants; a learned-estimator baseline; a bias-fit guard for the UR5e channel; more seeds; hardware.</p>

<h2 id="files">4&ensp;Files</h2>
<ul class="plain">
<li><code>report/review/audit_2026-11-16.md</code> &mdash; the audit, with the claim-by-claim verification table</li>
<li><code>report/paper/paper_v2.tex</code>, <code>report/main_v2.tex</code> &mdash; paper and report with these results</li>
<li><code>report/slides/SVC_final_presentation.pptx</code>, <code>SVC_final_v2.pptx</code> &mdash; decks</li>
<li><code>report/defense/</code> &mdash; the viva pack, with <code>06_audit_notes.md</code></li>
</ul>
<p class="muted">Built {date.today().isoformat()} by website/build_update_page.py.</p>
</main>
"""
    head = index.split("<body")[0]
    head = re.sub(r"<title>.*?</title>", "<title>SVC update 2026-11-16</title>", head, flags=re.S)
    page = head + "<body>\n" + body + "\n</body>\n</html>\n"
    OUT.write_text(page)
    banner = ('<div class="note" style="margin:16px 0;padding:12px 16px;border:1px solid var(--rule);background:var(--soft)">'
              '<b>Update 2026-11-16:</b> cross-sensor and noise-matched results, weight sorting with every observation set, '
              'out-of-range masses, and a project audit &mdash; <a href="update_2026-11-16.html">read the update page</a>.</div>')
    assert index.count("</nav>") == 1
    (SITE / "index_v2.html").write_text(index.replace("</nav>", "</nav>\n" + banner, 1))
    print("wrote", OUT, "and", SITE / "index_v2.html")


if __name__ == "__main__":
    main()
