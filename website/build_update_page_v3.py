"""Update page for the project website (2026-11-19): the final results after the 11-16 update (oracle overlay controls,
estimator sensitivity, learned-torque baseline, guarded UR5e channel, deterministic RL re-evaluation, cold-start scope,
ViperX+LEAP grasp). Does not touch earlier pages: it writes site/update_2026-11-19.html and site/index_v3.html
(= index_v2.html with a second banner and the imitation and limitation paragraphs corrected).

    python website/build_update_page_v3.py
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "website" / "site"
INDEX_V2 = SITE / "index_v2.html"
OUT = SITE / "update_2026-11-19.html"


def esc(x) -> str:
    return str(x).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def table(head: list[str], rows: list[list]) -> str:
    h = "".join(f"<th>{esc(c)}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<div class='tablewrap'><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>"


def own_overlay_seeds(cells: range) -> list[float]:
    """Per-seed LIBERO success on the training overlay, from the final '[All task succ.]' line of each control log."""
    out = []
    for i in cells:
        log = next((ROOT / "outputs/slurm").glob(f"ctrain_libero_controls_{i}_*.log"))
        line = re.findall(r"\[All task succ\.\]\s*([\d.\s|]+)", log.read_text())[-1]
        v = [float(x) for x in line.replace("|", " ").split()]
        out.append(sum(v) / len(v))
    return out


def mean_sd(v: list[float]) -> str:
    m = sum(v) / len(v)
    sd = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5
    return f"{m:.3f} <span class=sd>&plusmn; {sd:.3f}</span>"


def main() -> None:
    index = INDEX_V2.read_text()
    reeval = json.loads((ROOT / "report/review/reeval_v2_table.json").read_text())

    ctrl = [("perfect contact, full (oracle)", [0.695, 0.930, 0.870, 0.765, 0.760], "0.721"),
            ("perfect contact, fingers only", own_overlay_seeds(range(0, 5)), "0.760"),
            ("perfect contact, opacity 0.85", own_overlay_seeds(range(5, 10)), "0.458"),
            ("perfect contact, opacity 0.85 + smoothed arrows", own_overlay_seeds(range(10, 15)), "0.589"),
            ("<b>SVC point</b> (sensorless)", [0.935, 0.940, 0.900, 0.880, 0.915], "0.914")]
    crows = [[name, " ".join(f"{x:.2f}" for x in s), mean_sd(s), on_svc] for name, s, on_svc in ctrl]

    def r(key: str, tray: bool = False) -> list[str]:
        d = reeval[key]
        v2 = f"{d['v2']:.2f}" + (f" ({d['tray_v2']:.2f})" if tray and d.get("tray_v2") is not None else "")
        return [f"{d['orig']:.2f}", v2, f"{d['scratch']:.2f}"]

    rrows = []
    for task, robot, obs, tray in [("weight_sort", "vx300s", "svc", True), ("weight_sort", "vx300s", "oracle_plus", True),
                                   ("weight_sort", "vx300s", "svc_h10", True), ("weight_sort", "vx300s", "blind", True),
                                   ("grasp", "vx300s", "blind", False), ("grasp", "vx300s", "svc", False), ("grasp", "vx300s", "oracle", False),
                                   ("grasp", "ur5e_leap", "blind", False), ("grasp", "ur5e_leap", "current", False), ("grasp", "ur5e_leap", "svc_basic", False),
                                   ("grasp", "vx300s_leap", "blind", False), ("grasp", "vx300s_leap", "oracle", False), ("grasp", "vx300s_leap", "svc", False),
                                   ("grasp", "vx300s_leap", "current", False)]:
        robot_name = {"vx300s": "ViperX gripper", "ur5e_leap": "UR5e + LEAP", "vx300s_leap": "ViperX + LEAP"}[robot]
        rrows.append([task.replace("_", " "), robot_name, f"<code>{obs}</code>", *r(f"{task}/{robot}/{obs}", tray)])

    style_note = 'style="margin:16px 0;padding:12px 16px;border:1px solid var(--rule);background:var(--soft)"'
    body = f"""
<main>
<header class="title">
<h1>Update, 2026-11-19<small>Final results: what the oracle controls, the re-evaluation and the baselines showed</small></h1>
<p><a href="index_v3.html">&larr; back to the main page</a> &middot; <a href="update_2026-11-16.html">previous update (11-16)</a></p>
</header>

<div class="note" {style_note}><b>In one paragraph.</b> The sensorless overlay does not beat perfect contact: perfect
contact drawn on the fingers only reaches the same level (0.898 vs 0.914), so the full oracle was held back by drawing
the Panda hand. The RL results survive a deterministic re-evaluation unchanged, but every policy scores 0 from a cold
start, so they are about the force-dependent part of a task on top of a scripted reach. The estimator does not hinge
on its hand-set constants, and a learned torque model cannot replace it on the arm. No job is running.</div>

<h2 id="controls">1&ensp;Why perfect contact trained worse: the hand group</h2>
<p>The oracle overlay differed from the estimator's in three ways: it draws the Panda hand group in 22&thinsp;% of
frames (the estimator in 6&thinsp;%), at full opacity instead of 0.85&middot;P, with arrows from the raw simulator force.
Three controls each remove one difference (5 seeds each, 200 rollouts per seed; <code>svc/train_controls.py</code>).</p>
{table(["training overlay", "per seed (own overlay)", "own overlay, mean &plusmn; sd", "tested on SVC"], crows)}
<p>Only the hand group matters. On the fingers only, perfect contact is indistinguishable from SVC (Welch p = 0.69)
and above the full oracle (one-sided exact permutation p = 0.044, Welch p = 0.11: suggestive at five seeds). Opacity
and smoothed arrows change nothing. A plausible mechanism is occlusion: a blob on the hand covers the gripper in the
128&times;128 wrist view. Transfer is a separate effect: every control still drops when shown the estimate
(sd 0.23&ndash;0.26), the error-statistics drop that noise-matched training removed. <b>The claim is now: SVC matches
perfect contact drawn on the same contact groups.</b></p>

<h2 id="estimator">2&ensp;Estimator: sensitivity and a learned baseline</h2>
{table(["setting (one changed at a time)", "ViperX F1", "ViperX false alarms", "LEAP F1", "LEAP false alarms"], [
    ["defaults (K 40, filter 25 ms, &mu; 0.6, 300 particles, 6 edges)", "0.598", "1.60 %", "0.945", "0.31 %"],
    ["K 20 / 80", "0.581 / 0.585", "1.72 / 2.43 %", "0.928 / 0.952", "0.48 / 0.26 %"],
    ["output filter 0 / 50 ms", "0.592 / 0.581", "1.66 / 1.71 %", "0.945 / 0.913", "0.31 / 0.63 %"],
    ["&mu; 0.4 / 0.8", "0.587 / 0.611", "1.68 / 1.50 %", "0.945 / 0.945", "0.31 / 0.31 %"],
    ["particles, cone edges, smoothing", "0.592&ndash;0.600", "1.59&ndash;1.62 %", "0.940&ndash;0.947", "0.30&ndash;0.35 %"]])}
<p>F1 moves by at most 0.017 on the ViperX and 0.032 on the LEAP hand: the results do not hinge on the hand-set
constants. An MLP torque model on an 8-step (q, q&#775;, current) history, trained on the same 50 contact-free
calibration episodes, leaves a residual 2&ndash;4&times; (ViperX) and 2&ndash;8&times; (LEAP) noisier than the
observer's. On the ViperX it cannot tell contact from load (contact AUC 0.49 vs 0.96); on the light LEAP fingers it
ranks contact slightly better (0.99 vs 0.97), so a learned residual is a credible add-on for small hands.</p>

<h2 id="rl">3&ensp;RL: deterministic re-evaluation and cold start</h2>
<p>All 94 trained policies were evaluated again, 150 episodes each (<code>svc/rl/eval_v2.py</code>): with the scene a
function of the episode seed alone, and from a cold start (ready pose, no scripted approach, no tare). Full-task
placed rate, mean over seeds; tray accuracy in brackets.</p>
{table(["task", "robot", "obs set", "original", "fixed reset", "cold start"], rrows)}
<ul class="plain">
<li><b>No conclusion changes</b> under the fixed reset: weight sorting <code>svc</code> 0.39 vs blind 0.18 (tray
accuracy 0.96 vs 0.56), the gripper grasp is a tie, and no blind seed learns the grasp on either hand.</li>
<li><b>From a cold start every policy places 0.</b> Residual policies time out because the scripted plan is their base
controller; hand policies lose or never reach the object. The RL claims cover the force-dependent part of a task
(grip, carry, sort) on top of a scripted reach.</li>
<li><b>ViperX + LEAP grasp:</b> blind 0 of 3 seeds learn; force channels 5 of 10 (oracle 2/3, <code>svc</code> 1/2,
<code>svc_basic</code> 1/2, <code>current</code> 1/3), placing 0.45&ndash;0.62.</li>
<li><b>Did not learn:</b> weight sorting with either LEAP embodiment (0 for every set); wiping with the ViperX + LEAP
(0 wiped for blind, current and oracle; <code>svc</code> stopped at 6.7 of 8 M steps).</li>
<li><b>Guarded UR5e channel:</b> an innovation gate, bias cap and divergence reset leave contact AUC at 0.955 and double
the payload error (0.15 &rarr; 0.30 kg); the one diverging replay diverges under every variant. Not used.</li>
<li><b>Cancelled:</b> the reward-variant and SAC chains (22 jobs, none started): single seeds on cells where even the
oracle shows no gain.</li>
</ul>

<h2 id="files">4&ensp;Files</h2>
<ul class="plain">
<li><code>report/paper/paper_v3.tex</code>, <code>report/main_v3.tex</code> &mdash; paper and report with these results</li>
<li><code>report/slides/SVC_final_presentation_v3.pptx</code>, <code>SVC_final_v3.pptx</code> &mdash; talk and full decks</li>
<li><code>report/review/audit_2026-11-16.md</code> &sect;9&ndash;11 &mdash; the record of these runs</li>
<li><code>report/BTP_progress_summary_2026-11-18.md</code> &mdash; one-file summary of the whole project</li>
</ul>
<p class="muted">Built {date.today().isoformat()} by website/build_update_page_v3.py.</p>
</main>
"""
    head = index.split("<body")[0]
    head = re.sub(r"<title>.*?</title>", "<title>SVC update 2026-11-19</title>", head, flags=re.S)
    OUT.write_text(head + "<body>\n" + body + "\n</body>\n</html>\n")

    # index_v3 = index_v2 with a second banner and the corrected paragraphs
    v3 = index
    def rep(old: str, new: str) -> None:
        nonlocal v3
        assert v3.count(old) == 1, old[:60]
        v3 = v3.replace(old, new)
    rep('<b>Update 2026-11-16:</b>',
        '<b>Final update 2026-11-19:</b> oracle controls (the hand group explains the oracle gap), a deterministic RL '
        're-evaluation (no change) and the cold-start scope, estimator sensitivity and a learned baseline &mdash; '
        '<a href="update_2026-11-19.html">read the final update</a>.<br><b>Update 2026-11-16:</b>')
    rep("""The estimated point even
beats the raw simulator contact overlay, which flickers, while the estimate is smooth and drawn the same way in
training and evaluation.""",
        """The estimated point also
beats the full ground-truth overlay, but not because the estimate is better: drawn on the fingers only, ground-truth
contact reaches 0.898, the same as the estimate. The full oracle also draws the Panda hand, which likely hides the
gripper (<a href="update_2026-11-19.html#controls">controls</a>).""")
    rep("""  <li>The improved <code>svc</code> channel did not help on the UR5e: its bias fit occasionally diverges on this
  stiffer arm, and it needs a safeguard.</li>
  <li>Planned reward-variant and SAC blocks were queued but did not run before the deadline.</li>""",
        """  <li>Every RL result starts from a scripted reach: from a cold start no policy completes any task.</li>
  <li>The improved <code>svc</code> channel did not help on the UR5e: its bias fit occasionally diverges on this
  stiffer arm, and a guarded version did not fix it.</li>
  <li>Reward-variant and SAC blocks were cancelled: single seeds on cells where even the oracle shows no gain.</li>""")
    (SITE / "index_v3.html").write_text(v3)
    print("wrote", OUT, "and", SITE / "index_v3.html")


if __name__ == "__main__":
    main()
