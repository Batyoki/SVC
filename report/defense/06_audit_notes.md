# Audit notes for the viva (2026-11-16)

What a full audit of the code, pipeline, statistics and numbers found (`report/review/audit_2026-11-16.md`), and
how to answer the questions it creates. Read this after `04`/`05`; it corrects a few of their lines.

## Corrections to the other files

| Where | Was | Now |
|---|---|---|
| README cheat sheet, camera prior | "11–18 mm (−35 to −43 %)" | 9.7–21.5 mm by group; reductions −25 to −53 % (ViperX −43/−30/−29, LEAP −41/−36/−25/−53, Panda fingers −47/−49). On the Panda the chosen setting raises finger false alarms 0.5–0.7 % → 2.1 % |
| README cheat sheet, weight sort | "svc 0.43 … oracle 0.08, CaT-style 0.08, current 0.07" | true as means, but cat / current / svc_basic lost 2 of 3 seeds to training collapse (100 % timeouts from the tare pose after the full 8 M steps). Quote **tray accuracy**: svc 0.90–0.99, oracle_plus 0.93–0.99, svc_h10 0.96–0.98 (each seed p < 1e-10 vs chance) against 0.30–0.66 for every set without a mass feature, each of which always picks one tray |
| Location error (everywhere) | "19–40 mm" | "19–40 mm **on detected contact steps**" (true positives only; a missed contact contributes nothing) |
| 04 Q0.6, 05 K6, paper | "oracle flickers" | withdrawn: true contact switches on/off 2.7×/episode, the estimator 3.0× |
| 05 N4 (multiple comparisons) | Welch 0.014 fails Bonferroni | exact permutation p = 1/252 = 0.004 one-sided × 7 = 0.028 passes Holm; Mann–Whitney 0.004; Wilcoxon over tasks 0.002 |

## New questions the audit creates, with answers

**A1. Your oracle overlay: is it really the same picture with a perfect source?**
A: Not exactly, and we say so now. Three differences: it is drawn at opacity 1.0 (the estimator at 0.85·P); its
arrows use the raw simulator force, which spikes; and it draws the Panda hand group in 22 % of frames, where the
estimator detects the hand in only 6 % (hand F1 0.35). Pixels drawn: oracle 3.1 %, estimator 0.85 %. The
noise-matched test used the estimator's own renderer (0.93 % of pixels, estimator-like hand rate) and reached 0.80,
the perfect-trained level, so style alone does not explain the level gap. The hand-group difference is untested; an
oracle without the hand group is the proposed experiment (5 seeds, one GPU batch).

**A2. Can the friction identification eat a contact?**
A: In v1, yes in principle: the RLS updates whenever every group's smoothed P(contact) is below 0.2, and that flag
lags the residual (EMA 0.5; one localisation per 25 physics steps in LIBERO) and never rises for a sub-threshold
contact. A contact torque learnt as friction is then subtracted from every later residual. We built a v2 with an
innovation gate: a joint's update is skipped when the innovation exceeds g standard deviations of the variance the
RLS itself predicts, σ² + φᵀPφ, which is large while θ is uncertain (so the initial friction error is still learnt)
and ≈ σ² afterwards. v2 reproduces v1 exactly at the defaults (tested). The effect on the held-out probe episodes is
in §8 of the audit (below).

**A3. The particle filter resets on one weak step; is that a problem?**
A: It can be: a one-step dip in evidence (unloading, a slide, a quantisation step) throws the converged location
away and the next step starts from 300 random samples. v2 holds the particles for k steps. Measured in §8.

**A4. Is the RL evaluation paired across observation sets?**
A: Yes, but by convention rather than by construction. `GraspEnv.reset` draws one extra random number once its
handover bank holds eight states, so an evaluation seed's scene depends on its position in the evaluation chunk.
Every run uses the same chunking (16 jobs, 150 episodes), and the paired-ablation check files confirm agreement
episode by episode. A different `--envs` would silently change the episodes. The fix (an unconditional draw) needs a
full CPU re-evaluation, about a day, which we did not do before the deadline.

**A5. Is "blind" blind?**
A: Blind sees the servo positions and velocities. Under position control the arm sags with load and the jaw stalls
on the object, so weight and grip leak weakly into q. Empirically the blind policy sorts at chance (tray accuracy
0.31–0.66, one tray per seed), so it does not use that cue, but we do not claim it could not.

**A6. Did you tune the estimator's constants?**
A: Only the detection threshold θ and the temperature, on the tuning split (probe episodes 50–99; LIBERO demos
3–12). K = 40/s, the 25 ms output filter, μ = 0.6, 6 cone edges, 300 particles and 1500 surface samples were set by
hand from the literature and early runs. We have since swept them one at a time on held-out episodes (audit §9): F1 moves by at most 0.017 on the ViperX and 0.032 on the LEAP hand; only K and the output filter matter, and they trade off in opposite directions on the two robots.

**A7. Your statistics: which test, and does it survive correction?**
A: For the main sweep we now quote three: Welch on seed means (0.014), the exact two-sample permutation test
(1/252 = 0.004 one-sided; every svc_point seed is above every plain seed, which is the most extreme arrangement
possible with 5 + 5), and Wilcoxon over the ten tasks (0.002). Holm over the seven comparisons: the permutation
test passes (0.028), Welch does not (0.10). No other condition is significant (svc_posterior 0.056, oracle 0.115).

**A8. What is the evaluation noise floor?**
A: 20 episodes per task × 10 tasks = 200 per seed, so a seed's success rate has a binomial sd of about 0.02–0.03.
svc_point's seed spread (0.025) sits at that floor; plain's (0.108) is far above it, so plain's seeds differ in
what they learned, not only in how they were evaluated.

**A9. Why does the deck say the hand's finger forces are measured if their F1 is 0.5–0.9?**
A: It does not claim finger-force accuracy. On the LEAP hand the software F/T claim is weight (20–70 g) and 40/40
placed; per-finger contact F1 is 0.48–0.86 and finger forces are off by up to 14 N through the near-singular finger
Jacobian. The grip calibration that tried to fix this was tested and switched off.

**A10. What did the audit verify, and what did it not?**
A: Every number in the cheat sheet was traced to its JSON or log and recomputed where a script exists (estimator
table, false alarms, CRLB, latencies, Wave A, WidowX, G0, the sweep, cross-sensor, noise-matched, software F/T, RL
grasp, UR5e masking, weight sorting, OOD masses): all reproduce, two with the qualifiers above. The 25 tests pass,
plus 3 new ones for v2. Not re-verified: the svc-channel improvement table (1.65 → 0.58 N etc., from
`analysis/svc_channel_report.py`), and the learned-likelihood head, which no reported number uses.

## v2 guards on held-out episodes (audit §8): no change, v1 stays

Both guards were measured on probe episodes 100–115 of the ViperX and the LEAP hand (6 variants, same calibration
and thresholds). F1, false alarms and location error are unchanged (differences ≤ 0.003 F1, ≤ 2.4 mm, within noise);
the friction gate refused 19–73 updates per ViperX episode and none on the LEAP, without any effect on the output;
the particle hold *delayed* detection on the ViperX right jaw (184 → 233 ms) because held particles sit at the old
contact. So: "we checked both shortcuts; they cost nothing on the benchmark, and the reset is the better choice."
If asked why the gate does nothing: a contact weak enough to escape the detector is also too weak to move an RLS
with a 10 s memory, and a strong one raises P(contact) within a few steps and stops the updates anyway.

## Learned baseline and sensitivity (audit §9)

**A11. Why not just learn the torque model?**
A: We tried a fair version: an MLP on an 8-step (q, q̇, current) history, trained on the same 50 contact-free
calibration episodes the observer uses. On held-out episodes its residual is 2–8× noisier on every joint of both
robots. On the ViperX it cannot tell contact from load at all (contact AUC 0.49 against the observer's 0.96). On the
LEAP hand it ranks contact steps slightly better (0.988 against 0.969), so for light fingers a learned residual is a
sensible add-on. The physics model is what makes the arm work with only 50 episodes of calibration.

**A12. You built a guarded force channel for the UR5e hand. Did it fix the negative result?**
A: No, and we say why. On 12 replays the guard (innovation gate, bias cap, divergence reset) leaves contact AUC at
0.955 and doubles the payload error (0.15 → 0.30 kg), because the gate refuses the slow bias updates that track the
payload. The one blown episode is there under every variant, so its cause is upstream of the bias fit (most likely the hand's near-singular Jacobian at that pose; not yet isolated), not
from the bias fit. We kept the v1 channel and did not spend GPU time training on the guard (audit §10).

**A13. Does the deterministic reset change your RL numbers?**
A: Checked on one run (weight-sort, svc, seed 0): placed 0.47 on 30 deterministic episodes against 0.50 on the
original 150, tray accuracy 1.00. Within sampling error. The full re-evaluation is a CPU job and is queued for approval.

