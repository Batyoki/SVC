# Part 4. Viva question bank (2 of 2): policies, cross-sensor, software F/T, RL, statistics, sim-to-real, code, hostile questions

Same format as part 1: **A** is the answer to give, **Why / evidence** is the backing.

---

## J. The overlay and imitation learning (LIBERO)

**J1. What exactly does the policy see?**
A: The same two 128 × 128 images (agent view and wrist camera), with a translucent coloured blob drawn at the
estimated contact point of each finger and a short force arrow. The blob's opacity is 0.85 × P(contact). The
policy architecture, image size, actions and everything else are unchanged.

**J2. Why BC-Transformer and not a stronger policy?**
A:
- It is LIBERO's standard baseline. Using the benchmark's own policy and trainer unchanged removes any suspicion
  that we tuned the policy for the overlay.
- It is cheap enough for 8 conditions × 5 seeds.
- The overlay is architecture-agnostic: ACT and Diffusion Policy backends are wired (`svc/train.py`) but not yet
  run.

**J3. Why LIBERO-Object?**
A: Every task is a grasp and place, so contact matters. BC-Transformer is clearly below 100 % on it (plain 0.72),
so there is room to improve. And it is a standard suite, so it is comparable.

**J4. How were the training datasets made?**
A: Each of LIBERO's 500 human demos is replayed from its initial state with a logger that records servo signals and
ground-truth contacts at every physics step. 458 replays succeed and are used for every condition alike. The
estimator runs over the logs, and each condition writes a copy of the demo files with only the images (or the
state) changed.

**J5. Why not collect new demos with the overlay?**
A: The 50 human demos per task *are* the benchmark. Re-rendering keeps actions and states bit-identical, so any
success difference is due to the overlay alone.

**J6. How is the overlay produced during evaluation?**
A: Live. `SVCRenderEnv` replaces LIBERO's evaluation environment. At every physics step it logs the current the
robot draws *under the policy being evaluated*, runs the estimator, and draws the condition into both cameras
before the policy sees the frame. Replaying training-time estimates would be cheating; this is not.

**J7. The results?**
A:

| Condition | Success (5 seeds × 200 rollouts) |
|---|---|
| plain | 0.719 |
| markers | 0.717 |
| current in state | 0.670 |
| cmd-exec mismatch | 0.745 |
| binary | 0.719 |
| **SVC point** | **0.914** (sd 0.025) |
| SVC posterior | 0.819 |
| oracle | 0.804 (sd 0.094) |

SVC point is the only condition significantly above plain (Welch p = 0.014).

**J8. What do the control conditions prove?**
A:
- **markers:** an always-present dot on each finger link. It controls for "any visual cue on the gripper": 0.717,
  no gain.
- **binary:** a dot filled when contact is detected, with no location: 0.719. Contact yes/no isn't enough.
- **current in state:** the raw signal as numbers: 0.670. The visual channel matters.

So the *location drawn in the image* is what helps.

**J9. Why did showing uncertainty (posterior) do worse than the point?**
A: Likely because large blobs hide the gripper in the 128-px wrist view, and the uncertainty is not decision-relevant
for this policy (p = 0.12 vs plain). An overlay-style ablation (blob size cap, arrow only) is planned. It also
matches the related work's finding that uncertainty-aware gating needs care.

**J10. Why is the force arrow capped at 15 % of the image width?**
A: In the wrist camera, a few centimetres from the fingers, the 8 cm world-space arrow spanned half the image and hid
the scene. Dataset v2 caps the drawn length. All current results use v2, and training and live evaluation use the
same style (`SVC_ARROW_MAX_FRAC`).

**J11. Seed variance is large. How do you know 0.914 isn't luck?**
A:
- All 5 SVC-point seeds (0.88–0.94) are above all 5 plain seeds (0.57–0.84). Under random labelling, the chance of
  such complete separation is 1/252 (one-sided 0.004).
- SVC point is also the *most stable* condition (sd 0.025 vs 0.06–0.17 for the others).
- Epoch 40 and epoch 50 checkpoints agree within 0.035.

**J12. How long does a LIBERO run take?**
A: About 6–7 hours on one GPU for 50 epochs plus the 200-rollout evaluation, running two seeds side by side. The
evaluation renders and runs the estimator live, which is CPU-bound.

**J13. Does the overlay work if the camera is miscalibrated?**
A: Not tested. In simulation the camera pose is exact. On hardware, the wrist camera's extrinsics must be calibrated
(standard hand-eye calibration). A few millimetres of error would shift the blob by a pixel or two at 128 px, small
compared with the estimator's 19–40 mm error.

**J14. Does the policy actually use the overlay?**
A: Yes. Removing it at test time drops the SVC-point policy from 0.914 to 0.333, and the oracle-trained policy from
0.804 to 0.313 (3 seeds each). Both rely on it.

**J15. Couldn't the overlay just be a timing cue (when the grasp happens) rather than "touch"?**
A: Timing *is* contact information: knowing *when* the fingers touched is part of touch.
- The binary dot carries timing without location and did not help (0.719). So location contributes beyond timing.
- A shuffled-location and a timing-only overlay are planned to separate them fully.

**J16. What is G0?**
A: The go/no-go gate before the main sweep. Does *perfect* visible contact help this policy at all?
- Oracle overlay 0.887 vs plain 0.727 (3 seeds, Welch p = 0.036, Wilcoxon over tasks p = 0.02).
- It won 8 of 10 tasks and halved the seed spread.
- Without that, the main sweep would have been pointless.

**J17. G0 oracle got 0.887 but the main-sweep oracle got 0.804. Why?**
A: Different runs:
- G0 used 3 seeds and the original arrow style.
- The main sweep used 5 seeds and the v2 style (capped arrows).
- Seeds vary by up to ±0.15; the oracle seeds in the main sweep spread from 0.70 to 0.93.

Both are reported. The main sweep is the controlled comparison.

**J18. What is "sensor-gap recovery R" and why don't you headline it?**
A: R = (condition − plain) / (oracle − plain): the share of the oracle's benefit recovered. Because the oracle–plain
gap is small and noisy in the main sweep, R is unstable (R = 2.3 for SVC point). We report absolute successes and
paired differences instead.

---

## K. The cross-sensor (D1) and noise-matched experiments

**K1. What is the cross-sensor experiment?**
A: Take a trained policy's weights, change only which contact source draws the overlay at test time, and evaluate
again. No retraining.

**K2. Results?**
A:
- **Trained on current:** 0.914 tested with current; 0.911 with perfect contact. Change −0.003, 95 % CI −0.034 to
  +0.031.
- **Trained on perfect:** 0.804 with perfect contact; 0.721 with current. Change −0.083, CI −0.157 to −0.023.
- **Deployed on perfect contact:** current-trained minus perfect-trained = **+0.107, CI +0.022 to +0.195.**

**K3. What does it mean?**
A:
1. The contact image is a sensor-agnostic interface: a policy trained on cheap current-based contact works with a
   perfect sensor without retraining. A tactile sensor could be added later and would "just work".
2. Training on the realistic signal is *better* than training on the perfect one.

**K4. Why does the other direction fail?**
A: A policy trained on clean, confident contact is surprised by current's errors: misses on light contacts, location
offsets, lower confidence. It has never seen them.

**K5. How did you try to fix it?**
A: Noise-matched training. We fitted a statistical model of how the estimator errs, from 200 demos:
- confidence as a function of contact force;
- persistence of misses (AR(1), ρ 0.85–0.96);
- location offsets;
- force errors.

Perfect contact was drawn through it with the same renderer, and policies were trained on that.
- **Check:** on held-out demos the model matches finger F1 (0.973 vs 0.977) and location error (40.8 vs 40.7 mm).
- **Result, all 5 seeds:**
  - **source swap:** the noise-matched policy changes by +0.002 [−0.033, +0.040] between current and perfect
    contact. The plain perfect-trained policy dropped −0.083. The drop is gone;
  - **level:** 0.799 on current, 0.797 on perfect. That is the perfect-trained level (0.804), not the current-trained
    one (0.914). Against training on current: −0.115 [−0.254, +0.003];
  - **on current vs plain perfect training:** +0.078 [−0.077, +0.244], not significant. Per seed: +0.015, −0.005,
    +0.205, −0.145, +0.320. It gains exactly on the seeds that had dropped (2 and 4);
  - **seed spread:** sd 0.16, against 0.025 for current-trained. Seeds 0 and 3 fall to 0.58–0.69.

**K6. So did it work or not?**
A: Half. It fixed what it was designed to fix, the source-swap drop: the drop is explained by current's error
statistics, so the sensor-agnostic interface can be reached from either side. It did not lift the level, so the
advantage of training on current is *not* just its noise statistics. Two candidate reasons:
- **timing:** the model switches contact on and off 1.8× as often as the real estimator on the fingers (5.3 vs 3.0
  switches per episode); the real misses come in long runs;
- **motion-correlated errors:** the real estimator's false alarms may follow the robot's own fast moves and gripper
  closing; a model driven by ground truth cannot produce them.

Overlay coverage is ruled out: the noise-matched overlay covers 0.93 % of wrist pixels, current's 0.85 %.

**K7. So what's the recipe for sim-to-real with this interface?**
A: Train in simulation on the estimator's real output computed from *simulated current*, which simulation always
has. Deploy on real current, where the estimator gives the same kind of picture. If a better sensor is added later,
the policy still works (−0.003).

**K8. Isn't it suspicious that a noisier signal trains a better policy?**
A: It is surprising but not unprecedented. Noise and realistic variability act like augmentation and prevent
over-reliance on precise cues. But "noise" alone is not the mechanism: the noise-matched policy had the same error
rates and did not get the benefit. We don't have a proven mechanism. The effect has a confidence interval excluding 0
(+0.022 to +0.195), from 5 seeds, paired, and current-trained policies are also the most stable (sd 0.025).

**K9. Why is the "no overlay" test only 3 seeds?**
A: To save GPU time, it was run on 3 of the 5 seeds. The drops (−0.59 and −0.52) are so large that 3 seeds
suffice to show the reliance.

**K10. How do you make sure the weights were actually loaded in the cross-evaluation?**
A: LIBERO prints "cannot load pretrained model" and then silently evaluates an *untrained* policy. We found this in a
CPU smoke test. `cross_eval` streams LIBERO's output and aborts on that line, so a failed load cannot pass for a
result. All reported runs loaded correctly.

---

## L. The software force/torque sensor

**L1. How do you get a wrench from current?**
A: The arm's external joint torques (the observer residual) are mapped through the 6 × 6 site Jacobian:
`W = (JJᵀ + λI)⁻¹ J τ`, a damped pseudo-inverse. Grip force comes from the gripper's own residual, or per LEAP
finger through that finger's Jacobian.

**L2. How accurate?**
A:
- ViperX gripper, 5 objects of 30–500 g: weight within 17–38 g per episode, grip ±0.06 N per jaw, jaw detection
  F1 0.98–0.995.
- LEAP on the UR5e: weight within 26–70 g. On the ViperX: 20–43 g. 40 of 40 objects placed.

**L3. Why do you need a dither to weigh?**
A: When the joints are static, friction can be anywhere in its stiction band, so it can hold part of the weight.
Without dither, stiction carried up to +390 g of error. A small oscillation keeps the joints sliding, so friction
is identifiable and averages out.

**L4. Why tare in the carry pose?**
A: Pose-dependent model error (gravity and inertia errors) looks like weight. Subtracting the empty-hand reading *in
the same pose* removes it. Without it the UR5e was off by ±200 g.

**L5. Why does the ViperX + LEAP still work above the rated payload?**
A: The hand, camera and plate weigh about 0.85 kg, above the ViperX's rated 750 g. In simulation we set the joint
torque limits to the Dynamixel stall torques, so it shows what the motors could physically hold. It carried every
object. On hardware, thermal limits would restrict the duty cycle.

**L6. Why grasp from the side with the LEAP hand?**
A: A top-down pinch failed: the 10 cm fingers reach the table before closing. A side power grasp (object against
the palm, fingers wrapped, thumb opposite) on a stand works.

**L7. How does this compare with a real F/T sensor?**
A: A commercial F/T sensor is far more accurate (sub-newton, high bandwidth) and needs no model. Ours is free and
covers the fingers too. It is a usable substitute for weighing and contact events, not for precision force control.

**L8. Lock-in (dither) weighing and grip–load coupling: what happened?**
A: Both are documented negative results.
- **Lock-in demodulation** of the payload's inertia showed no correlation with mass. The compliant parallel-jaw
  grasp isolates the object above about 4 Hz, and the position servos roll off.
- **Grip–load coupling** (a human-inspired 200 Hz grip controller with a slip reflex and risk-optimal target) was
  no better than an oracle-tuned position grasp. It was limited by contact artefacts in the simulator.

---

## M. Reinforcement learning

**M1. What is the RL question?**
A: Can a policy that feels force through motor current (svc) do as well as one with an ideal wrist F/T sensor and
tactile skin (oracle), and better than one without force (blind)?

**M2. Why RL and not imitation here?**
A: For F/T replacement we need tasks where force decides success, and many policies per condition and seed. RL
needs no demonstrations per observation set, and it lets the policy discover how to *use* force. The imitation part
already showed the image interface.

**M3. Why PPO?**
A: It is robust, parallelises across CPU environments, and is standard in sim-heavy robotics RL. Settings:
- 16 envs, batch 4096, 5 epochs;
- lr 3e-4, γ 0.99, GAE λ 0.95, clip 0.2;
- 256-256 networks;
- `VecNormalize`.

SAC is implemented (block C) as a check, not a claim.

**M4. Why residual control?**
A: Free Cartesian control learned the full gripper task in **0 of 15** seeds; reaching, aligning and closing had to
be found by exploration. With the arm carried along a scripted path (the policy sets pace, a ±7 cm offset and the
grip rate), every observation set learns. The residual part is where force matters: when and how hard to close,
when the object is down.

**M5. Doesn't the scripted path make the task trivial?**
A: No.
- The path is planned for the *nominal* tray height, which is uncertain by ±5 cm.
- The object's mass, friction, width and fragility are unknown.
- The camera loses the object in the hand.

Blind fails to sort weights (0.17 placed) and never learns the UR5e hand task (0 of 3). A force-free rule on the
same interface places 7 of 12 (UR5e), so the task is feasible but not trivial.

**M6. How is force made necessary?**
A:
- **Fragile objects:** they break above k × the gentlest working grip, with k unknown (1.5–3 gripper, 2–4 hand).
- **In-hand occlusion:** the camera loses the object within 7 cm of the hand.
- **Uncertain tray height:** ±5 cm with 3 cm camera error, larger than the 2 cm drop limit, so touchdown must be
  felt.
- Unseen width ±8 % (hands); unknown mass and friction.

These came from **matrix v1**, where blind tied force (0.71–0.85): the camera saw everything.

**M7. What are the observation sets?**
A:
- **blind:** proprioception + noisy camera estimates.
- **svc:** blind + the software F/T wrench + grip + m̂ + onset + P(contact) + σ_F.
- **svc_basic:** svc without the improvements.
- **oracle:** true wrench + true finger forces.
- **oracle_plus:** oracle + true mass, onset and contact.
- **current:** raw `k_t · i`.
- **cat:** raw current + q, 10-step history.
- **svc_h10:** svc with a 10-step history.

**M8. The reward?**
A: Potential-based shaping (approach → grasp → lift → over the tray → low over it → resting), plus outcomes:
- +10 placed;
- −5 crushed;
- −3 dropped or lost;
- −1.5 timeout without lifting.

Plus a squeeze cost above 0.7 × the break force, a press penalty and a 0.01 time cost per step; failures pay the
remaining time cost. Potential-based shaping does not change the optimal policy (Ng et al. 1999).

**M9. What reward hacking did you encounter?**
A: Pilot 8. A penalty for timing out without lifting (3, equal to "lost") made *knocking the object off* the
cheapest outcome, because an early failure saves the remaining time cost. Fix: every failure pays the remaining
time cost, and miss (1.5) < lost (3).

**M10. What was the "training success hid a missing skill" problem?**
A: Block A v1. 80 % of episodes started part-way (handovers), about 80 % of those after the grasp. Training shares
looked good, but evaluation from the full task placed **0 in 11 of 14 runs**. Fixes:
- stratified handovers (half before the lift);
- 20 % full-task episodes;
- a miss penalty;
- logging full-task success separately (`placed_full`);
- always reporting full-task evaluation.

**M11. Grasp-and-place results?**
A:
- **ViperX gripper:** all 15 runs learn. Placed: blind 0.56, svc 0.57, oracle 0.49, current 0.57. **No force
  needed.**
- **UR5e + LEAP:** blind 0 of 3 seeds. 4 of 11 force-channel seeds learn (current 2/3, svc_basic 1/2, oracle 1/3).
  **All 4 collapse when force is masked** (0.37–0.59 → ≤ 0.16, McNemar p < 1e-15 each).

**M12. Why does the gripper not need force?**
A: Its servo produces 2–4 N whatever the command, so there is little grip to regulate. A fixed gentle closing works
for every object, and blind learns it. A sensor-replacement claim needs a task where the sensor is necessary.
That's why weight sorting exists.

**M13. Why does the LEAP hand need force?**
A: Its grip force is a cliff in the command: about +0.1 past the object's closing goes from a gentle hold to
breaking. With an unseen width of ±8 %, a fixed closing either slips or crushes. Feeling the grip force lets it
stop at the right point.

**M14. Why does the improved svc channel fail on the UR5e (0 of 3)?**
A: Its pose-dependent bias fit sometimes diverges on this arm: the large UR5e currents and few free poses before the
grasp. Hypothesis, not proven. The fix is a guard on the fit (bounded update, fall back to the tare). The basic
channel did learn on one of two seeds.

**M15. Weight-sorting results?**
A: ViperX gripper, 3 seeds, placed on the right tray:

| Set | Placed | Tray accuracy |
|---|---|---|
| svc | 0.43 | 0.89–0.99 |
| oracle + mass | 0.43 | 0.93–0.99 |
| svc_h10 | 0.34 | 0.96–0.98 |
| blind | 0.17 | 0.31–0.66 |
| oracle (no mass feature) | 0.08 | 0.30–0.37 |
| CaT style | 0.08 (2 of 3 seeds time out) | 0.50 |
| raw current | 0.07 | |

svc vs blind: +0.26 [0.14, 0.37].

**M16. Why does the plain oracle fail at weight sorting?**
A: It has the true wrench but no *mass* feature, and the policy is memoryless (an MLP). It would have to infer mass
from instantaneous forces during motion. svc gives m̂ directly. With the true mass added (oracle_plus), the oracle
ties svc. So the honest claim is: **svc matches an ideal sensor given the same features**, not "svc beats the ideal
sensor".

**M17. Doesn't that mean the win is feature engineering?**
A: Partly, yes: that was flagged in our own critical review. But the feature (a mass estimate from current) *is*
the contribution. The physics model makes it available without any sensor, and oracle_plus shows it reaches the
ideal-sensor level. The CaT-style raw input, with the same information content, failed under PPO.

**M18. Why did history (svc_h10) not help?**
A: The svc features already integrate over time (payload averaging, onset peak per control period). Adding 10 frames
multiplies the input size, which slows learning. It placed 0.34 vs 0.43, with tray accuracy 0.96–0.98.

**M19. Does the mass cue extrapolate?**
A: Yes. svc's tray accuracy stays 0.94–1.00 for lighter-than-trained lights and heavier-than-trained heavies.
Only a narrower light/heavy gap costs accuracy (0.77–0.80), because the classes are physically closer. It reads a
physical quantity.

**M20. Why are the hands' weight-sorting results 0?**
A: No observation set learned the hand weight-sorting task within the budget. That includes the oracle, so it is a
learning or exploration difficulty, not a sensing one. Open.

**M21. How is the force-masking test done?**
A: Re-run the same 150 deterministic evaluation episodes (seeds 10000–10149) with the force features set to their
training mean (0 after `VecNormalize`), then compare per episode with McNemar's test. The unmasked re-run reproduces
`eval.json` on 150 of 150 episodes. That check matters: an earlier version rebuilt the environment differently and
matched only 51–63 scenes.

**M22. Why 3 seeds only?**
A: Compute. One run is 12–15 M steps (≈ 11 h on 16 CPU envs), × 3 robots × 5–8 observation sets × several tasks,
under a 64-CPU and one-GPU-job-per-partition limit. We report bootstrap intervals over seeds *and* episodes, and
several intervals touch 0. We say so.

**M23. What are the peg-insertion and wiping tasks?**
A:
- **Peg insertion:** a 44 mm peg, 1.5 mm clearance, the hole uncertain by ±5 mm, jamming above 25 N. Solved blind
  (0.96), so not force-necessary as configured.
- **Wiping:** hold 5–15 N on a plate of unknown height and tilt while sweeping 18 cm. The rules show force matters
  (svc rule 50 % coverage vs blind 2 %). RL is not finished.
- **The UR5e can't wipe:** its stiff position servos reach 37 N within 1 mm. That needs impedance control, itself a
  finding.

**M24. What do the rule baselines show?**
A: Hand-written controllers check feasibility.
- Weight sort, UR5e: the svc payload rule sorts 1.00 vs blind 0.62.
- Wipe, ViperX: svc 0.50 coverage vs blind 0.02 vs oracle 0.98.

Force information matters in these tasks.

**M25. Does the RL svc channel use the particle filter?**
A: No. The RL channel uses the momentum-observer residual mapped through Jacobians (the software F/T wrench and
grip), plus the five improvements and a chi-square confidence. The particle filter (location) is used for the image
overlay and the estimator benchmark. A policy in these tasks needs force and mass, not location.

**M26. Training cost of svc vs blind?**
A: svc trains at about half the steps per hour, because the estimator runs at 200 Hz in every environment. We
therefore compare at equal steps, not equal time.

**M27. What is the "demo bank"?**
A: Handover states saved per env (48). A handover restores a stored state with probability 0.75 instead of replaying
the scripted plan. About 3× faster training, because a vectorised env waits for its slowest member.

---

## N. Statistics and methodology

**N1. What is the unit of replication?**
A: The training seed. Each seed is a separately trained policy. Rollouts within a seed are not independent
evidence about the method.

**N2. Which tests?**
A:
- **LIBERO:** Welch's t-test on per-seed means, a Wilcoxon signed-rank test over tasks, and a paired hierarchical
  bootstrap (resample seeds, then tasks; 10 000 draws) for differences.
- **RL:** a hierarchical bootstrap over seeds then episodes; McNemar for masked vs unmasked on identical episodes; a
  two-proportion z test in pilots.

**N3. Why paired?**
A: The cross-sensor comparisons evaluate the *same trained policy* with two sources. Pairing by seed removes the
large between-seed variance, so the comparison is much more sensitive.

**N4. Multiple comparisons: 7 conditions vs plain. Did you correct?**
A: Welch p = 0.014 would not pass a Bonferroni correction over 7 comparisons (threshold 0.007). But:
1. SVC point was the main method, not one of many fishing attempts.
2. The non-parametric fact is stronger: all 5 SVC seeds beat all 5 plain seeds, an exact permutation p of
   0.004 one-sided, 0.008 two-sided.
3. The cross-sensor result independently confirms the advantage.

State this openly.

**N5. Why report confidence intervals, not just p-values?**
A: The size of the effect matters more than whether it crosses 0.05. An interval like +0.107 [+0.022, +0.195] says
both "it's positive" and "how big it could be".

**N6. How do you prevent tuning on the test set?**
A: Fixed index-based splits (calibration / tuning / test). Thresholds were chosen on the tuning split with a
pre-stated rule (best F1 with false alarms ≤ 5 %). All numbers come from the test split. LIBERO: tuning demos 3–12,
scores on 13–49.

**N7. Did you report failures?**
A: Yes, all of them:
- every RL pilot (1–11), block A v1, matrix v1 (force didn't help);
- the learned term's leak;
- lock-in, grip–load coupling, the noise-matched result;
- the improved channel on the UR5e;
- peg insertion being solvable blind.

They are in the report, the deck and the logs.

**N8. How are tables generated?**
A: By scripts from logs keyed by seed (`analysis/report_tables.py`, `rl_results.py`, `xeval_table.py`,
`nm_table.py`). Never typed by hand. An early slip (comparing epoch 40 vs 50 across different seeds) taught us
that.

**N9. Is 200 rollouts per seed enough?**
A: The standard error of a success rate p from 200 rollouts is √(p(1−p)/200) ≈ 0.03. Seed-to-seed spread
(0.06–0.17) is larger, so seeds, not rollouts, dominate the uncertainty.

**N10. What is McNemar's test?**
A: For paired binary outcomes, it uses only the discordant pairs: episodes that succeed under one condition and fail
under the other. If masking had no effect, the discordant pairs would split 50/50. A huge imbalance gives
p < 1e-15.

---

## O. Sim-to-real and hardware

**O1. What is the plan for hardware?**
A: On a ViperX 300 s:
1. Log present current, position and velocity over the servo bus at the control rate.
2. A 5-minute free-motion recording: friction, bias and noise level.
3. Press tests at marked points against a force gauge: detection, location, force.
4. Weigh known masses.
5. Draw the overlay on the wrist camera and run an imitation policy.
6. Run the weight-sort policy with domain randomisation; fine-tune if needed.

**O2. What will break first on hardware?**
A: Based on Wave A:
- current offset and drift;
- load-dependent gear friction;
- then effects we did not model: backlash, cable forces, the servo's internal current filtering and bandwidth, bus
  timing jitter, camera–bus time synchronisation.

**O3. Why should the estimator transfer?**
A: It uses only the robot's description and a short calibration. Nothing is fitted to simulator specifics (the
learned term is off). Its inputs are exactly the registers a real servo provides, at realistic resolutions.

**O4. Why should the policies transfer?**
A: The interface is a picture of contact on the robot, and it looks the same whatever fills it (−0.003 when
swapping sources). Policies trained in simulation on simulated current see the same kind of picture on the real
robot. The usual visual sim-to-real gap for images remains and needs the usual tools: domain randomisation of
textures and lighting, or real-image fine-tuning.

**O5. What if the real current is much noisier?**
A: σ is calibrated per robot, so noisier joints are down-weighted automatically. Detection becomes less sensitive
(more light contacts missed), not wrong. Domain randomisation already covers 0.5–2× noise.

**O6. Is the Dynamixel present current measured in position mode?**
A: The XM-series servos of the ViperX and the XC330s of the LEAP hand have current sensing and report present
current in position mode too. Some cheaper models (e.g. the XL430) report only an estimated "present load", so check
the model's control table. In PWM-driven position control the reading includes switching ripple and internal
filtering; the 5 ms lag model was harmless.

**O7. What advantages does this give on real hardware?**
A:
- Touch on robots that have none, with no added cost, weight or wiring.
- It works on robots already deployed.
- Any image policy can use it.
- It is complementary to tactile sensors, which can later fill the same picture.

**O8. What would make you abandon the approach on hardware?**
A: If, after calibration, real-servo current offsets or friction hysteresis were so large and variable that free
motion residuals were comparable to contact torques of a few newtons on the fingers. Then detection would be limited
to hard contacts. The LEAP hand's low-noise servos make that unlikely for the hand; the ViperX jaws are the risky
case.

**O9. Did you measure inference speed?**
A: Not for hard real-time. It runs inside 16 parallel RL environments at 200 Hz observer rate (svc at about half the
training throughput of blind), and live inside LIBERO evaluation. A real-time port would move the batched cone fit
to C++ or GPU.

**O10. Isn't MuJoCo's contact model unrealistic?**
A: MuJoCo uses soft, convex contacts, which differ from real contacts in stiffness and stick-slip. That matters for
the *ground truth* (where and how hard the true contact is) and for task outcomes (crushing, slipping). It does not
change the estimator's physics, which only uses the robot model and the measured current. The grip–load and lock-in
results were limited by contact artefacts; we say so.

---

## P. Engineering and code

**P1. How is the code organised?**
A: A library (`svc/`):
- `robots → sim → estimator → render/data → rl/train`;
- job scripts in `scripts/`;
- analysis in `analysis/`;
- SLURM wrappers in `slurm/`;
- YAML configs in `configs/`;
- tests in `tests/`.

The estimator never imports the scene code, so the same estimator runs on logs, live in LIBERO, and inside the RL
environments.

**P2. How do you add a new robot?**
A: Write `configs/robot/<name>.yaml` (joints, couplings, contact groups, `k_t`, current resolution, noise) and point
to its MJCF. Optionally add `configs/estimator/<name>.yaml`. Run the calibration on 50 episodes and the tuning on 50.
No code changes.

**P3. What tests exist?**
A: Physics and math checks:
- the point Jacobian vs MuJoCo;
- the sensitivity vs finite differences;
- ground-truth torque vs constraint forces;
- the cone fit recovering a planted contact;
- the observer converging to an applied wrench;
- camera projection and covariance;
- CRLB rank;
- friction ID recovering planted parameters;
- the observer filter.

RL env checks: reset/step/outcome, force-tail layout, reward variants.

**P4. How did you run everything on the cluster?**
A: SLURM. One GPU job per partition per user (QOS), so several runs are packed into one job. Jobs are capped at 64
CPUs (half a node) to avoid disturbing other users. Chains use dependencies. RL checkpoints every 1 M steps and
stops cleanly before the 12 h limit. Each process runs with `OMP_NUM_THREADS=1`.

**P5. A hard bug you fixed?**
A: Several good ones:
- **LIBERO's silent model-load failure:** it evaluated untrained weights. We now abort on the log line.
- **Upside-down LIBERO images:** overlays were mirrored.
- **The thread oversubscription:** load 260, 10× slower.
- **A command-file race:** jobs read half-rewritten files.
- **The learned term's leak:** window-level split.

**P6. Why separate conda environments?**
A: LIBERO pins robosuite 1.4 and MuJoCo 3.2.7; the main code uses newer MuJoCo. A small compatibility shim
(`_full_mass`) handles the `mj_fullM` signature change. LeRobot has its own dependencies. A mesa-gl environment
allows CPU rendering on the login node.

**P7. How is reproducibility ensured?**
A: Every run directory stores:
- its full config and git hash;
- seeds and the domain-randomisation draws;
- logs, checkpoints and evaluation JSON.

Random draws for disabled realism effects are skipped, so old episodes reproduce bit for bit. Tables are generated
from logs.

---

## Q. Hostile and "gotcha" questions

**Q1. Your "ground truth" comes from the same simulator that generates the current. Isn't that circular?**
A: The estimator only sees the servo signals, generated with noise, quantisation and randomised parameters, and it
uses a *nominal* model that differs from the simulated robot. The ground truth comes from MuJoCo's contact list.
Self-consistency is a weakness for absolute accuracy (sim contacts are idealised), which is why the hardware plan
exists. It is not circular in the sense of leaking the answer.

**Q2. In simulation the physics model is exact. Isn't any model-based method guaranteed to win?**
A: Not exact: masses, friction, damping, armature and `k_t` are randomised per episode while the estimator keeps
nominal values, and Wave A adds bus effects. For that reason we did not claim "physics beats learned estimators".
That comparison is parked for hardware.

**Q3. LIBERO's Panda doesn't have current. Isn't the headline result about torque, not current?**
A: Yes. For the Panda the "current" is the noisy actuator torque. The *current* claims rest on the ViperX, LEAP and
WidowX benchmarks and the RL robots. The LIBERO result shows what the contact image does for a policy. We state this
distinction.

**Q4. The perfect-contact policy does worse than yours. Doesn't that mean your overlay isn't contact but some
artefact?**
A: Both rely on the overlay (removing it costs 0.5–0.6). The G0 gate showed perfect contact helps (0.727 → 0.887).
Our policy also works with *perfect* contact (0.911), which an artefact-exploiting policy would not. The likely
issue is how the perfect overlay is drawn (opacity 1, 3× the area, saturated arrows), not that contact information
doesn't help.

**Q5. 0.72 → 0.91 on one suite with one policy. Isn't that thin?**
A: It is one suite and one architecture, with 5 seeds, 200 rollouts each, controls that rule out cue effects, and a
cross-sensor test. Breadth (more suites, ACT, diffusion) is the top future item. We don't claim generality beyond
what we tested.

**Q6. RL: the gripper result is a null result. Why include it?**
A: Because it is informative. It shows when force is *not* needed (the servo's limited grip range), and it motivated
the force-necessary tasks. Reporting only the tasks where force helps would overstate the method.

**Q7. Your RL improved channel fails on the hand, the robot where force matters. Doesn't that undercut the claim?**
A: It is the weakest point of the RL part. The basic channel and raw current did learn on the UR5e hand, and all
force-channel policies that learned depend on force (masking collapses them). The improved channel's failure is a
bias-fit divergence with a known fix, not a fundamental limit. We report it as negative.

**Q8. Why not use a real robot? Isn't simulation-only a weak BTP?**
A: The project's scope was simulation, with a plan for hardware. In simulation we could do what hardware papers
cannot: perfect paired ground truth for contact location, the controlled sensor-swap experiments, thousands of
episodes, and realism effects one at a time.

**Q9. Your uncertainty is overconfident. Why draw it at all?**
A: The main method (`svc_point`) draws a fixed-size blob, not the uncertainty. The posterior version did worse
(0.819). The CRLB-based uncertainty is used for the honest identifiability analysis, and its calibration (70–80 %
coverage of a 90 % region) is reported with a fix (conformal) planned.

**Q10. The F1 on ViperX jaws is 0.62–0.69. Is that good enough?**
A: For light, quasi-static presses on a single-servo gripper with stiff arm joints, it is what the physics allows:
the CRLB and the misses below 2 N agree. For grasping, the gripper's own current gives jaw detection F1 0.98–0.995
during pick-and-place, where contacts are firm.

**Q11. Did you cherry-pick seeds or episodes?**
A: No. Seeds are 0–4 (LIBERO) or 0–2 (RL), fixed in advance. Evaluation episodes use fixed seeds (10000+). The
example episode in the figures is the *median-error* episode, not the best. Failed and collapsed seeds are kept in
the averages.

**Q12. Why does the noise-matched experiment not count as a failure of your story?**
A: It confirmed one part and refuted another, and we report both:
- **confirmed:** the source-swap drop comes from error statistics (+0.002 after noise matching, −0.083 before);
- **refuted:** that error rates explain the level advantage (0.80 vs 0.914).

It strengthens the practical recipe: use the real estimator's output in simulation, which simulation always has.

**Q13. Couldn't you get the same LIBERO gain by drawing the gripper outline?**
A: The markers condition draws a dot at each finger link at every step, a gripper cue without contact: 0.717, no
gain. The gain needs contact information drawn at the contact.

**Q14. What if two objects touch the hand at once?**
A: One contact per group is modelled. Simultaneous contacts on *different* groups (both jaws, several fingers) are
handled by the Gibbs-style sweeps. Two on the same finger are seen as their resultant.

**Q15. Is the "sensor-agnostic" claim proven for real tactile sensors?**
A: No. It is proven between current-based and perfect simulated contact. A real tactile sensor would fill the
picture with its own errors. The claim is that the interface is the same, and that a current-trained policy
tolerates a source swap.

**Q16. How much of this did you write versus borrow?**
A:
- **Borrowed:** MuJoCo, the Menagerie models, LIBERO and its BC-Transformer, stable-baselines3, and the standard
  algorithms (momentum observer, RLS, FISTA, particle filter, CRLB, PPO).
- **Written by us:**
  - the integration and the servo model;
  - the benchmark generator, the estimator implementation, the overlay renderer;
  - the LIBERO replay and live-evaluation pipeline;
  - the RL environments and the force channel;
  - all experiments and analysis.

---

## R. Future work

**R1. Most important next step?**
A: Hardware validation on a ViperX 300 s (plan in O1).

**R2. Other improvements?**
A:
- Guard the bias fit and re-run svc on the UR5e hand.
- Conformal calibration of the uncertainty.
- A second imitation architecture and suite.
- Shuffled and timing-only overlay controls.
- Weight sorting on the hands.
- Noise model v2 (runs of misses).
- Impedance control for wiping.

**R3. Could this run on a VLA?**
A: Yes. The overlay is just pixels, so any image-conditioned policy, including VLAs like π0.5 or OpenVLA, can use it
without architectural change. Visible Touch showed overlays help VLAs with tactile data. Testing ours there is
future work.

**R4. Could the policy learn to *seek* informative contacts?**
A: Active probing was 0–16 % better than random motions for localisation, which is small. Exploratory procedures
(press, slide, lift: Lederman–Klatzky style) for object properties are on the roadmap (D5).

**R5. Could current teach the camera to see contact?**
A: Roadmap D2: use current-based labels to train a visual contact detector. The pilot worked for fingers but failed
for the palm, where current itself is blind. Demoted.

**R6. Could you combine with tactile sensors?**
A: Yes. The contact image is the fusion point. A tactile sensor fills the image where it covers, current elsewhere.
The cross-sensor result suggests a current-trained policy would accept it.
