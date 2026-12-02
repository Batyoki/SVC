# Final results for the viva (2026-11-19)

The experiments that finished between 11-17 and 11-19, what they change, and how to answer the questions they
raise. Read this after `06_audit_notes.md`. It supersedes two of its answers (A1 and A13) and one line of the README
cheat sheet. Sources are §9–11 of `report/review/audit_2026-11-16.md`, `report/paper/paper_v3.tex` and
`report/sections/12_final_2026-11-19.tex`.

## What changed in the story

| Before | Now |
|---|---|
| "SVC beats the perfect-contact overlay (0.914 vs 0.804); we don't know why." | **SVC matches perfect contact drawn on the same groups.** Drawn on the fingers only, perfect contact reaches 0.898, the same as SVC. The full oracle also draws the Panda hand, which most likely hides the gripper. |
| "The RL evaluation is paired by convention" (A4) | Fixed and re-run on all 94 policies. No conclusion changes. |
| RL results stated without a scope | **Every RL result sits on a scripted reach.** From a cold start, every policy scores 0. |
| "Constants were hand-picked" | A one-at-a-time sweep moves F1 by at most 0.03. |
| "Why not learn the torque model?" had no data | Data now exists: a learned model fails on the arm (AUC 0.49) and slightly helps on the LEAP hand (0.99 vs 0.97). |
| UR5e svc failure "needs a safeguard" | A guard was built and tested. It makes things worse (payload error 0.15 to 0.30 kg). |

## Corrections to earlier files

| Where | Was | Now |
|---|---|---|
| 06, A1 | "The hand-group difference is untested" | Tested (B1 below): the hand group explains the level gap, suggestively at 5 seeds |
| 06, A13 | "The full re-evaluation is a CPU job and is queued for approval" | Done on all 94 runs; no conclusion changes (B4) |
| README cheat sheet, location error | "with the camera prior 11–18 mm (−35 to −43 %)" | 9.7–21.5 mm by group, −25 to −53 % (already in 06; the README line itself was not changed) |
| Any "SVC > perfect contact" phrasing | "beats the oracle" | "beats the full oracle overlay; matches perfect contact drawn on the fingers only" |

## Cheat sheet additions

| What | Number |
|---|---|
| Oracle controls, on own overlay (5 seeds) | full 0.804; fingers only **0.898**; opacity 0.85 0.826; opacity 0.85 + smoothed arrows 0.817; SVC point 0.914 |
| Fingers-only vs full oracle | one-sided exact permutation p = 0.044; Welch p = 0.11 |
| Fingers-only vs SVC point | Welch p = 0.69 (indistinguishable) |
| Controls tested on SVC | fingers 0.760, opacity 0.458, smooth 0.589 (sd 0.23–0.26) |
| Sensitivity | F1 change ≤ 0.017 ViperX, ≤ 0.032 LEAP; only K and the output filter matter |
| Learned torque model | residual 2–4× (ViperX) / 2–8× (LEAP) noisier; contact AUC 0.486 vs 0.958 (ViperX), 0.988 vs 0.969 (LEAP) |
| Deterministic re-evaluation, weight sort | svc 0.43 → 0.39 (tray 0.96); oracle_plus 0.43 → 0.38 (0.96); blind 0.17 → 0.18 (0.56) |
| Cold start | 0 placed for every policy on every task |
| ViperX + LEAP grasp | blind 0/3 seeds learn; force channels 5/10; 0.45–0.62 placed when learned |
| Guarded UR5e channel | AUC 0.955 unchanged; payload error 0.147 → 0.299 kg; the blown replay is there under every variant |

## New questions, with answers

**B1. So is SVC better than perfect contact or not?**
A: No, and we now say so. With perfect contact drawn the way the estimator draws it, that is on the fingers only,
the two are the same (0.898 vs 0.914, p = 0.69). The full oracle was worse because it also draws the Panda hand in
22 % of frames, against 6 % for the estimator. Opacity and smoothed arrows made no difference. The useful claim is
stronger for a practitioner: a sensor you get for free reaches the level of a perfect contact sensor.

**B2. Is the hand-group explanation significant?**
A: Only suggestively. Against the full oracle it is p = 0.044 on a one-sided exact permutation test, and Welch gives
0.11. With five seeds and a seed spread near 0.1, that is the honest wording. The direction is clear, and the other two
controls rule out the alternative explanations we had.

**B3. Why would drawing the hand hurt?**
A: Our best guess is occlusion. In the 128 × 128 wrist view, a blob on the hand covers the gripper and the object at
the moment that matters. The full-posterior overlay also underperformed (0.819), plausibly for the same reason:
large blobs. We have not tested this mechanism directly.

**B4. Your RL evaluation had a bug. Do the numbers still hold?**
A: Yes. The scene depended on the episode's position in the evaluation chunk. We fixed the reset so the scene
depends on the seed alone, and re-evaluated all 94 policies on 150 episodes each.
- Weight sorting moved from 0.43 to 0.39 for svc and from 0.17 to 0.18 for blind.
- Tray accuracy is 0.96 against 0.56.
- The gripper grasp stays a tie, and no blind seed learns either hand grasp.

**B5. Can your RL policies do the whole task?**
A: No. From the ready pose with no scripted approach, every policy scores 0. The gripper policies are residual on a
scripted plan, so they time out without it, and the hand policies lose or never reach the object. Our claim is about
the part of the task where force decides: grip, carry and sort. Learning the approach as well is future work and a
separate problem.

**B6. Then is the RL result trivial?**
A: No. On weight sorting the scripted reach is identical for every observation set, yet only the sets with a mass
feature sort (tray accuracy 0.96 against chance). On the hands, blind never learns the grasp while force channels
do. The comparison isolates the force channel precisely because everything else is shared.

**B7. Would a neural network learn the torque model better than your physics?**
A: Not on the arm with the same data. Trained on the same 50 calibration episodes, an MLP's residual is 2–4× noisier,
and it cannot separate contact from load (AUC 0.49). On the light LEAP fingers it ranks contacts slightly better
(0.99 vs 0.97), so combining the two is a sensible next step for hands. This is one architecture at one data size.

**B8. Are your results sensitive to the constants you picked?**
A: No. Each constant was changed on its own to half and double its value. F1 changes by at most 0.017 on the ViperX
and 0.032 on the LEAP hand, and location error stays within 16–28 mm. The observer gain and the output filter matter
most, and they pull in opposite directions on the two robots.

**B9. You said the UR5e channel needed a safeguard. Did you build one?**
A: Yes, and it did not help. On the same 12 replays the payload error doubled (0.15 to 0.30 kg), because the gate
refuses the slow updates that track the payload. The one diverging replay diverges under every variant, so its cause
is upstream of the bias fit. The most likely cause is the hand's near-singular Jacobian at that pose, but we have not
isolated it. We reported the negative result and kept v1.

**B10. Why were runs cancelled at the end?**
A: Wiping with the LEAP hand learned nothing for any observation set after 8 M steps, so we stopped the last svc
seeds. The reward-variant and SAC chains were single seeds on cells where even the ideal sensor showed no gain, so
they could not change a conclusion. They would also have delayed the controls by about six days. Checkpoints are
kept and everything is logged.
