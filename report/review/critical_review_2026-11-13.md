# SVC — pitch, critical review and fix list (2026-11-13)

Simulation only. Hardware appears only where a design choice has a deployment advantage worth noting.
Numbers are from the repository as of 2026-11-13 11:45 IST (`data/rl*/**/eval.json`, `report/generated/*.json`).

---

## 1. The pitch (what we claim, in five minutes)

**Problem.** Contact decides manipulation, cameras barely see it, and the sensors that do — wrist F/T, tactile
skins — cost more than the low-cost arms most robot-learning labs use (ViperX/ALOHA, LEAP hand). Those arms have
none.

**Insight.** Every Dynamixel-class servo already reports present current, and current is torque (τ = k_t·i).
Subtract what the robot's own dynamics and friction explain, and the rest is contact.

**What we built** (`svc/`):
1. **Estimator.** Momentum observer → external joint torque; online RLS friction identification on contact-free
   sliding steps; friction-cone likelihood over the robot surface; one particle filter per contact group (jaw,
   finger, palm) → P(contact), location, normal, force, covariance; a Cramér–Rao analysis of *where* contact is
   identifiable at all. One config file per robot (ViperX gripper, LEAP hand, Panda).
2. **Two ways to hand it to a policy.**
   - *Imitation:* draw the posterior into the camera image; the image policy is unchanged.
   - *RL:* a software F/T + grip-force channel; an improved variant adds payload compensation (m̂), a pose-bias fit,
     fast onset and a confidence.
3. **A controlled RL test of sensor replacement.** Three embodiments, observation sets that differ *only* in the
   force channel (blind / current / svc_basic / svc / oracle = true wrench + true tactile), all variants logged.

**Headline results.**

| Claim | Evidence | Strength |
|---|---|---|
| Estimator works on hobby servos | F1 0.62–0.96, ≤ 3 % false alarms, 12–33 mm localisation (CRLB-consistent) | good, sim only |
| Visible contact helps an unmodified image policy | LIBERO-Object BC-T 0.72 → 0.91 (5 seeds, p = 0.014), beats 7 alternatives incl. a ground-truth overlay | good, one benchmark |
| The control interface matters more than the sensor | free Cartesian 0/15 seeds learn; residual-on-plan 15/15 | strong |
| Gripper grasp-and-place needs no force | blind ≈ svc ≈ oracle; all bootstrap CIs contain 0 | strong (a negative result) |
| A hand on a stiff arm needs force | UR5e+LEAP: blind 0/3 seeds, force channels 4/11; masking collapses all 4 (p < 1e-15) | real but seed-fragile |
| On weight sorting, current-based force decides the outcome | svc 0.43 vs blind 0.17 (3 seeds); tray accuracy 0.89–0.99 vs ~0.5; masking → chance | strong that *current* suffices; the "beats the oracle" part is a representation effect (§3.1, §6) |

**How it differs from the closest work.** Visible Touch (arXiv 2609.14156) renders *tactile-sensor* readings
into the image (+15.7 pt on LIBERO BC-T). Current as Touch (2607.03529) uses LEAP/Dex3 motor current as a
contact signal on hardware. FACTR 2 (2606.12406) learns a free-space torque model from current and shows it helps
BC on arms. SVC is the only one that (a) needs no extra sensor *and* no learned estimator, (b) outputs a
*localised posterior with identifiability bounds*, and (c) runs a head-to-head against an ideal F/T + tactile
oracle in RL across embodiments. That last point is the real contribution. It is also where the evidence is
thinnest.

---

## 2. Why the idea is sound

- **The signal is free and always there.** No wiring, no calibration of a new sensor, same bus as position.
  FACTR 2 and Current as Touch reach the same conclusion on real hardware (see sources).
- **The physics is classical and checkable.** Momentum observer (Haddadin et al. 2017) and the Contact Particle
  Filter (Manuelli & Tedrake 2016) are established; our extensions (online friction, friction-cone likelihood
  solved for all candidates, CRLB floor) are incremental and testable.
- **Handing it to a policy as an image** lets every pretrained image policy or VLA use it without architectural
  change. Visible Touch's LIBERO result with real tactile data says the interface itself is worth ~+16 pt; ours
  gets a similar gain without the sensor.
- **The negative results are informative.** "When Does Touch Matter?" (2609.24068) independently finds touch adds
  little while the grasp is observable and forgiving, and matters as grasp sensitivity compounds. That is our
  gripper-vs-hand split.

---

## 3. Questioning it — weaknesses, ranked by how much they threaten a claim

### 3.1 The weight-sorting win is confounded by feature engineering  **(most serious, new)**
- `svc` gets an explicit, latched payload-mass estimate m̂, and a wrench with the payload's weight already
  subtracted (`svc/rl/svc_channel.py:126-153`). The `oracle` gets only the *instantaneous* true wrench, and the
  policy is a memoryless MLP (`svc/rl/train_ppo.py:142`, `net_arch=[256,256]`, no frame stack, no recurrence).
- On a task whose only decision is "how heavy was it?", svc is handed the answer as a scalar, while the oracle
  must read it from a noisy, acceleration-contaminated wrench at every step. "svc beats the ideal sensor" is
  therefore not evidence that the *estimate* is better. It is evidence that the *representation* is.
- **Tested today (§6): confirmed.** Masking only m̂ and the other 3 derived features sends tray choice to chance.
  Masking only the wrench leaves it at 0.96–0.98.
- **Fix.** Add `oracle_plus` = oracle + the same derived features computed from ground truth (true m, contact
  onset, true contact flag). Also run `svc_basic` on weight sort. Then the comparison separates estimation error
  from representation. Optionally give every set a 4–8-step history (frame stack) so instantaneous channels can
  integrate.

### 3.2 Policies are memoryless
- Force is temporal: onset, slip, weight while lifting, jamming. With an MLP on one frame, any channel whose useful
  information is in its history is handicapped. That handicap falls hardest on `current` and `oracle`, which have
  no filtered state, and least on `svc`, which carries filtered state inside the estimator.
- It also plausibly explains why `current` stalls on weight sort (0.00 placed in 2 of 3 seeds, 95–100 % timeouts):
  raw torques of every joint at one instant are a hard, high-dimensional input.
- **Fix.** `VecFrameStack(n=4)` or an LSTM policy (sb3-contrib `RecurrentPPO`) for *all* observation sets, on the
  two discriminating tasks (UR5e+LEAP grasp, weight sort). This is a fairness fix, not a tuning trick.

### 3.3 Too few seeds for the positive RL claims
- UR5e+LEAP: 3 seeds per cell, success either ~0 or ~0.5 per seed. That is a Bernoulli-at-the-seed-level outcome,
  and the bootstrap intervals reach 0. Weight sort: 3 seeds.
- Agarwal et al. (NeurIPS 2021) show that with few runs, point estimates mislead. They recommend stratified
  bootstrap CIs, IQM and *probability of improvement*.
- **Fix.** 5–10 seeds for the two discriminating cells only (blind vs svc vs oracle_plus). Report
  "seeds that learn the full task" with an exact binomial / Fisher test, plus rliable probability of improvement.
  Cheaper than more seeds everywhere.

### 3.4 Peg insertion is not force-necessary as configured  **(new result, loose end)**
- Seed 0: blind 0.96, current 0.99, oracle 0.99, svc 0.98 inserted. A blind policy solves it, so the task cannot
  separate channels.
- Probable cause (`svc/rl/peg_env.py`): the policy starts holding the peg over the hole, the camera reports the
  hole with 3 mm noise against 1.5 mm clearance, and the compliant residual control lets the peg slide in. The
  ±5 mm prior is mostly removed by the camera estimate. The rule-policy check (0.60 straight down) measured a
  *non-learning* policy. RL learned a search that needs no force.
- **Fix.** Make search force-necessary: remove or degrade the hole estimate (e.g. 8 mm noise, or none after
  contact), add hole-position variation larger than any blind sweep can cover within the time limit, add a time
  cost so a blind spiral is too slow, and tighten clearance to 0.5 mm. Validate with a *trained* blind policy, not
  only with a rule. (The literature's standard blind baseline is a dense spiral, which always succeeds given
  enough time; arXiv 2404.03943.)

### 3.5 The oracle is not a clean upper bound
- On weight sort the oracle sorts *below chance* (tray accuracy 0.33) and masking it changes nothing: it never
  learned to use its channel. On UR5e grasp it learned in only 1 of 3 seeds, worse than `current` (2 of 3).
- An "upper bound" that underperforms the method makes the sensor-gap-recovery story hard to read. Causes are
  §3.1 and §3.2, plus scaling (true wrench ÷ 5 N with impulsive spikes vs a smooth estimate).
- **Fix.** Define two oracles: `oracle_raw` (what an F/T + skin would give) and `oracle_plus` (§3.1). Clip or
  low-pass the raw oracle exactly as a real F/T driver would. Optionally use an asymmetric actor-critic (critic
  gets the true state, as in TacSL / PTLD) to remove critic-side learning difficulty from the comparison.

### 3.6 The UR5e result for the *improved* channel is negative and only explained by a hypothesis
- svc (improved) learned 0 of 3 UR5e seeds while svc_basic learned 1 of 2. The paper attributes this to the
  pose-bias fit occasionally diverging (1 of 12 replays > 20 N).
- **Fix.** Add the "safeguard" the paper already names (freeze the bias fit when its innovation exceeds kσ, or
  cap its output), re-run the replay benchmark (`tab:svcplus`) and 3 seeds. Until then the paper should not
  recommend the improved channel for stiff arms.

### 3.7 Imitation result: is it contact information or just a visual cue?
- The sensorless point overlay (0.914) beats the ground-truth overlay (0.804). The paper's explanation (raw
  contacts flicker) is plausible but untested. An alternative: a smooth blob near the fingers acts as a
  *gripper-state / phase marker*, independent of contact content.
- Controls that would settle it, all cheap on LIBERO:
  1. **Smoothed oracle** — ground-truth contact through the same filter and drawing as SVC. If this ≥ 0.91, the
     gain is information; if not, it is the rendering.
  2. **Shuffled overlay** — the SVC overlay from a *different* demonstration's time step (same statistics, wrong
     content). If it still helps, the gain is not contact.
  3. **Timing-only overlay** — blob at a fixed position, opacity = P(contact). Separates *when* from *where*.
- **Also.** One benchmark (LIBERO-Object), one architecture (BC-T), 128×128 views. AxisGuide (2606.06761) argues
  overlays occlude detail and shift the image distribution. A **channel-concatenated** contact map is the natural
  ablation. Add LIBERO-Goal or -Spatial and one more policy (Diffusion Policy) if time allows.

### 3.8 The estimator is evaluated in the simulator it was designed in
- The observer uses the nominal model, and the plant is domain-randomised, which is good. But the noise, friction,
  quantisation and current lag are *our* model of a Dynamixel. Robotis publishes no current-accuracy specs, and
  users report noisy, speed-asymmetric current on MX-series servos (ROBOTIS forum; Bonn RoboCup 2016).
- **Fix in sim.** A sensitivity sweep. Make the sensor model harsher (2–4× noise, current asymmetric in the sign
  of velocity, backlash, k_t drift ±30 %, 10–20 ms latency) and plot estimator F1 and RL success vs severity.
  "Where does it break?" is a stronger claim than "it works at nominal".
- **Fix in the comparison.** Add a *learned* estimator baseline in the style of FACTR 2's NEXT: an MLP from (q,
  q̇, i, short history) to external torque, trained on free-motion data only. If it matches the model-based
  observer, say so. If the observer wins under randomisation, that is a result.

### 3.9 Evaluation design warts
- **Scene depends on episode index.** `GraspEnv.reset` draws an extra random number once the handover bank holds
  8 states (`svc/rl/grasp_env.py:364`). All observation sets share the same chunking, so comparisons stay fair,
  but a seed does not define a scene. That already broke the first ablation pass.
  **Fix:** always draw that number (or use a separate RNG), then re-evaluate every run once. Cheap:
  ~10 min per gripper run, ~40 min per hand run, CPU only.
- **Residual-on-plan bounds what sensing can do.** The policy follows a scripted plan with a ±7 cm offset. That
  is honest and is what made learning possible, but it limits how much any sensor can matter. Say this
  explicitly, and keep one free-control task (peg) where it does not apply.
- **Rule-policy feasibility checks use 8–12 episodes.** Raise them to 100; they are cheap.
- **One algorithm, one reward.** The reward-variant and SAC blocks did not run. Either run SAC on the two
  discriminating cells, or state that all conclusions are PPO-specific.

### 3.10 Smaller loose ends
- Weight sort crushes 0.20–0.29 even for svc: grip is not regulated, because the gripper servo gives
  ~constant 2–4 N. Either report crushing as task difficulty or give the policy a grip-current limit (see §5).
- ViperX+LEAP: only seed 0 learned (svc_basic 0.54, oracle 0.45). Blind and current are 0 of 2 each, but svc
  and oracle seed 1 also failed. Same seed fragility as the UR5e.
- Bibliography: the 2026 arXiv entries still say "Authors to be verified" (`report/paper/refs.bib`). Visible
  Touch's authors are Metin Alp Dogan, Edward Sun, Feng Xu et al. (UCLA). Add FACTR 2, "When Does Touch Matter?",
  rliable and NoContactNoWorries.

---

## 4. Fix list, ordered by value per GPU-hour

| # | Fix | Cost | Threat removed |
|---|---|---|---|
| 1 | Partial-masking test on weight sort (m̂ vs wrench) | **done**: confirmed (§6) | §3.1 |
| 2 | `oracle_plus` + `svc_basic` on weight sort, 3 seeds | **queued** (§7) | §3.1, §3.5 |
| 3 | History (10 steps): `svc_h10`, `cat`, `oracle_plus_h10` on weight sort + UR5e grasp | **queued** (§7) | §3.2, §3.5 |
| 4 | 5–10 seeds for blind / svc / oracle_plus on the two discriminating cells; rliable stats | 12–21 runs | §3.3 |
| 5 | LIBERO controls: smoothed oracle, shuffled, timing-only, channel-concat | 4 conditions × 5 seeds, BC-T | §3.7 |
| 6 | Peg redesign + trained-blind check | 1 blind run first, then 4 sets | §3.4 |
| 7 | Bias-fit safeguard, replay benchmark, UR5e 3 seeds | 3 runs | §3.6 |
| 8 | Sensor-severity sweep (estimator + one RL cell) | CPU for the estimator | §3.8 |
| 9 | Learned-estimator baseline (NEXT-style) | CPU/GPU, small | §3.8 |
| 10 | Deterministic reset + re-evaluate everything | CPU, ~1 day on 6 cores | §3.9 |

With two concurrent GPU jobs on this cluster, items 2 + 7 fit in about one day, 3 + 4 in about three to four
days, and 5 needs the LIBERO setup.

---

## 5. Things that would carry over to hardware (proposals only)

- **Calibration is a 10-minute free-motion recording.** The friction RLS and pose-bias fit only use contact-free
  steps, so a robot can calibrate itself at startup (FACTR 2 reports ~10 min of free-motion data is enough for its
  learned model). A self-calibration routine is worth building into `svc/` now, in sim.
- **The posterior's uncertainty is a safety signal.** σ_F and the CRLB floor say when *not* to trust force.
  Gating the policy's force input on confidence, or slowing down when it is low, is testable in sim with the
  severity sweep (§3.8).
- **Current-limited grip.** Dynamixel current-based position mode limits current while moving to a goal. That
  turns the gripper's constant 2–4 N into a commandable force. Simulating it is a one-line actuator change, and
  it would give weight sort and the gripper a grip-force lever they do not have now (§3.10).
- **The image overlay works with pretrained VLAs** without fine-tuning the architecture. That is the cheapest
  path to use on real arms.

---

## 6. Partial-masking test (run 2026-11-13)

Same 150 full-task episodes per seed (`svc/rl/ablate_force.py --part`, env rebuilt per eval chunk). Each cell
shows placed / tray accuracy (right tray among objects put on a tray).

| svc seed | as trained | all force masked | only m̂, onset, P, σ masked | only wrench + grip masked |
|---|---|---|---|---|
| 0 | 0.50 / 0.99 | 0.10 / 0.45 | 0.07 / 0.37 | 0.43 / 0.98 |
| 1 | 0.34 / 0.89 | 0.13 / 0.45 | 0.24 / 0.49 | 0.18 / 0.96 (timeouts 0.52) |
| 2 | 0.45 / 0.99 | 0.06 / 0.53 | 0.08 / 0.41 | 0.31 / 0.96 |

**Verdict.**
- **The sorting decision is the m̂ feature, entirely.** Remove it and tray choice is chance. Remove the wrench
  and tray choice is untouched.
- **The wrench is still used for handling.** Without it, timeouts rise (seed 1: 0.26 → 0.52).
- **What this does and does not show.** m̂ is computed from motor current, so "servo current is enough to sort
  by weight" stands. "The current-based channel beats an ideal F/T sensor" does not: the oracle was never given
  an equivalent feature. The oracle also ignores its channel (masking changes nothing in all 3 seeds).
- **`current` seed 2 learned to place (0.22) but sorts at chance (0.41).** Raw torques at one instant were not
  enough for a memoryless policy.
- This makes fix #2 (`oracle_plus`: true mass as a feature) the most important next run, followed by frame
  stacking (#3).

Seed 2 (new today) confirms the 2-seed numbers. svc 0.50 / 0.34 / 0.45 placed (mean 0.43) vs blind
0.15 / 0.25 / 0.12 (mean 0.17). svc tray accuracy is 0.89–0.99 against blind 0.31–0.66.

---

## 7. Beating Current as Touch (added 2026-11-13, afternoon)

**What CaT actually does** (arXiv:2607.03529, Ma, Yao, Wei, Li, Szafir, Ding, UNC): no force model at all. Raw,
unfiltered per-joint current plus joint position over the last 10 frames (and an object/goal pose) go into an
ACT-style imitation policy trained from teleoperation on hardware (LEAP on Franka, Dex3 on Unitree G1). It
predicts a compliance reference position for a fixed PD loop. An offline-smoothed current is an auxiliary
target during training only. Headline gains over the same policy without current: card picking 55.8 → 76.9 %
strict success, bottle holding at 250 g 16.7 → 100 % stable, foam cups deformed 15–17 → 0 %. It does not report
contact location, force magnitude, uncertainty or payload mass. Its own limitations: it depends on the hand's
hardware (it notes the LEAP's abduction motors help), on demonstration quality and coverage, and it only
partly generalises past the training load (350 g, out of distribution: 41.7 % stable).

**Two errors we had been making about it.** The paper said CaT uses current "for RL". It is imitation from
teleoperation, and that is now fixed. The bib entry had placeholder authors, and those are now filled in. Our
`current` set was also a weak stand-in for CaT. It gives one frame of current to a memoryless policy, while CaT's
key design choice is the history.

**Where we can beat it, in simulation.**

| CaT weakness | Our answer | Test |
|---|---|---|
| Learns everything from current, needs task-specific demos | Physics model + estimator: wrench, grip, m̂, P(contact), σ_F come for free on any task | `cat` vs `svc` / `svc_h10` under the same PPO, same tasks |
| Partial generalisation past the training load (350 g: 41.7 %) | m̂ is a measurement, not a learned correlation, so it should extrapolate | eval-only on out-of-range masses once the runs finish (CPU) |
| No location / uncertainty, so no use outside its policy | Localised wrench + σ for overlays, gating, logging | already shown (LIBERO overlay, estimator figures) |
| Hardware-dependent current quality | We can sweep the sensor model's severity | sensor-severity sweep, review §3.8 |

**Code (new file `svc/rl/obs_variants.py`, wired through `svc/rl/tasks.make`):**
- `cat`: CaT's input recipe, raw current plus q over 10 control steps (0.5 s at 20 Hz), under our PPO.
- `svc_h10`: our channel with the same 10-step memory.
- `oracle_plus`: oracle plus ground-truth m, force jump and contact flag, the fair upper bound.
- `oracle_plus_h10`: `oracle_plus` with the same 10-step memory.

Tested on 2026-11-13:
- Shapes are correct on ViperX and UR5e + LEAP.
- The true mass appears once the object is held and lifted.
- A 20k-step train → eval → force-mask loop runs end to end.
- `ablate_force.py` masks the whole history block, and for `cat` the current part only.

**Queued (ahead of the old backlog, which now waits behind these):**

| Job | Chain | Runs | Expected |
|---|---|---|---|
| 36398 | A100 | weight sort s0: cat, svc_h10, oracle_plus, svc_basic | starts ≤ 21:45 today, ~8 h |
| 36400 | H100 | weight sort s1: same | starts ≤ 22:50 today, ~8 h |
| 36399 | A100 | weight sort s2: same | Sat afternoon |
| 36401–2 | H100 | UR5e + LEAP grasp s0: cat, svc_h10, oracle_plus, oracle_plus_h10 (12 M steps, two copies) | Sun |

**Out-of-range masses: already run (login node, 6 single-core processes, 100 episodes per range and seed, 3 seeds).**

| obs | in range | lighter light (0.02–0.05 kg) | heavier heavy (0.35–0.40 kg) | narrow gap (0.12–0.17 vs 0.20–0.25) |
|---|---|---|---|---|
| svc | placed 0.37, tray acc 0.97 | 0.37, 0.97 | 0.35, 0.98 | 0.31, 0.79 |
| oracle | 0.07, 0.38 | 0.07, 0.33 | 0.05, 0.32 | 0.08, 0.29 |
| current | 0.05, 0.12 | 0.05, 0.13 | 0.05, 0.13 | 0.05, 0.13 |
| blind | 0.13, 0.43 | 0.12, 0.41 | 0.14, 0.47 | 0.15, 0.46 |

The mass cue extrapolates. Tray accuracy is unchanged outside the training ranges, and it falls only where the
sort gets genuinely harder (the narrow gap). Current as Touch reports 41.7 % stable at its out-of-range load. The
`cat` runs will show whether a learned map from current history does as well in the same test.

**What would count as beating CaT here:**
- `svc_h10` ≥ `cat` on weight-sort success, with a hierarchical bootstrap interval excluding 0.
- `svc` / `svc_h10` within noise of `oracle_plus`.
- `svc` degrades less than `cat` on out-of-range masses.

If `cat` matches `svc_h10`, the honest conclusion is that a learned map from current history is enough for RL,
and our edge is what the model adds outside the policy: location, uncertainty, mass, and use without retraining.

None of these finish before the deadline. Submit with the fixed related work and the Limitations note, and update
the paper after.

---

## Sources
- Visible Touch: Rendering Contact for Visuomotor Policies — https://arxiv.org/pdf/2609.14156
- Current as Touch: Proprioceptive Contact Feedback for Compliant Dexterous Manipulation — https://arxiv.org/pdf/2607.03529
- FACTR 2: Learning External Force Sensing for Commodity Robot Arms Improves Policy Learning — https://arxiv.org/pdf/2606.12406
- When Does Touch Matter? Charting the Vision-Interaction Gap in Cluttered Dexterous Grasping — https://arxiv.org/pdf/2609.24068
- NoContactNoWorries: Estimating Contact through Vision and Proprioception — https://arxiv.org/pdf/2606.24450
- AxisGuide (channel concatenation vs overlays) — https://arxiv.org/pdf/2606.06761
- Manuelli & Tedrake, Contact Particle Filter — https://groups.csail.mit.edu/robotics-center/public_papers/Manuelli16.pdf
- Sensorless contact estimation with deep learning — https://arxiv.org/pdf/2309.16219
- Fine robotic manipulation without F/T sensor — https://arxiv.org/html/2301.13413v2
- Agarwal et al., Deep RL at the Edge of the Statistical Precipice / rliable — https://arxiv.org/pdf/2108.13264
- PTLD: privileged tactile latent distillation — https://arxiv.org/pdf/2603.04531
- Isaac Lab, leveraging privileged information (asymmetric actor-critic) — https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/transfer-policies-from-simulation-to-reality/05-bridging-the-gap-policy-robustness/01-leveraging-privileged-information.html
- ManiFeel visuotactile benchmark — https://arxiv.org/pdf/2505.18472
- Peg-in-hole search and force-based insertion — https://arxiv.org/pdf/2404.03943, https://arxiv.org/pdf/2604.19677
- Dynamixel current as torque (ROBOTIS forum) — https://community.robotis.us/t/torque-sensor-on-dynamixel-xm-series/290 ; MX-64 current noise (Bonn) — https://www.ais.uni-bonn.de/robocup.de/2016/papers/RoboCup_Symposium_2016_Fabre.pdf

## 8. Results that landed the night of 2026-11-13

### 8.1 Current-as-Touch-style input under the same PPO (weight sorting, ViperX, 8e6 steps)

| obs | full task placed | full task tray acc. | handover placed | handover tray acc. |
|---|---|---|---|---|
| cat s0 / s1 (10 frames raw current + q) | 0.00 / 0.00 (timeout 1.00) | – | 0.13 / 0.21 | 0.61 / 0.58 |
| current s0-s2 (1 frame) | 0.00 / 0.00 / 0.22 | – / – / 0.41 | 0.09-0.23 | 0.39-0.47 |
| blind s0-s2 | 0.12-0.25 | 0.31-0.66 | 0.23-0.29 | 0.43-0.59 |
| svc s0-s2 | 0.50 / 0.34 / 0.45 | 0.99 / 0.89 / 0.99 | 0.49-0.50 | 0.95-1.00 |
| oracle_plus s1 (true wrench + true mass) | 0.37 | 0.93 | 0.41 | 0.98 |

The learned map from raw current history collapsed on the full task (both seeds time out) and sorts near chance
after a handover; svc matches the fair upper bound. Caveat for the paper: PPO, not ACT behaviour cloning, so this
shows the input is hard to *learn from by RL*, not that the information is absent. The supervised probe
(svc/rl/eval_lockin.py `learned`, a regressor fitted with mass labels) is what tests information content.

### 8.2 Negative result: lock-in (dither) probing of the payload's inertia (svc/rl/lockin.py)

Idea: superimpose a known vertical dither, demodulate the software wrench at that frequency; inertia (∝ ω²) is
outside the DC band where gravity-model error, bias drift and friction live; two tones separate inertia from
position-phase errors; an in-band tare in the carry pose removes the arm-model inertia x k_t error.
Result: no correlation with mass (corr -0.1, 40 scripted episodes; fixed seed + DR, mass swept 0.05 / 0.15 / 0.3 kg:
estimate flat). Diagnosis with MuJoCo's true contact force on the jaws: at 8 Hz a 0.3 kg object transmits 70 N/m
instead of m ω² = 758 N/m (the compliant parallel-jaw grasp isolates the object above ~4 Hz); at 1.5-2.5 Hz the
carry's own motion swamps the 5-75 N/m signal. The ViperX position servos also roll off (15 mm commanded at 6 Hz ->
1.6 mm). Kept as a documented negative result; not used in any policy.

### 8.3 Sensorless grip-load coupling (svc/rl/glc.py, svc/rl/eval_glc.py), 2026-11-14

Human-grasp-inspired 200 Hz grip controller from motor current: preload -> load-phase coupling -> hold with grip
tracking the load (feedforward from the planned acceleration) -> slip reflex raising the grip/load ratio; target set
by a risk law (first: argmin c_slip P(slip) + c_crush P(crush); final: minimum-effort chance constraint
P(slip) <= 5 %, capped by P(crush) <= 5 %). Scripted episodes, same plan for the arm, only the grip differs.

| test (n) | position grasp, oracle-tuned | grip-load coupling from current | GLC on true values |
|---|---|---|---|
| ViperX gripper, weight sort, full plan (30) | held 0.43, crush 0.50 | held 0.37-0.57, crush 0.37-0.53 (versions) | held 0.07-0.13 (slips) |
| ViperX gripper, hold 6 s + pour to 2x (40) | held 0.62, crush 0.28, lost 0.10 | held 0.55, crush 0.25, lost 0.20 | held 0.35, lost 0.53 |
| UR5e + LEAP, grasp, full plan (20) | held 0.65, crush 0.20 | held 0.60, crush 0.25 | held 0.45 |
| UR5e + LEAP, hold 6 s, static (30) | held 0.50, crush 0.23, lost 0.27 | held 0.47, crush 0.37, lost 0.17 | – |
| UR5e + LEAP, hold 6 s + pour to 2x (30) | held 0.47, crush 0.27, lost 0.27 | held 0.53, crush 0.30, lost 0.17 | – |

Result: parity with an oracle-tuned position grasp (all differences within n = 20-40 noise), not a win. Why (traced
contact by contact): in this simulator grip failures are not friction-load failures. (1) Gripper: the working grip
(2-4 N) is below every break threshold; "crushes" are one-sided contact spikes (up to 324 N on one pad) when the
object wedges against floor / stand, which no grip law sees in time. (2) Hand: the gentle reference grips are
5-18x the friction minimum (soft contacts), so a 2x pour barely changes what is needed; true finger forces reach
150-285 N by wedging under the arm's lift while the finger motors sit at their 0.93 N m limit, so current (and the
svc finger-force estimate, 77 N read vs 151 N true) cannot see them. (3) A controller fed the true μ and mass slips
(GLC oracle): MuJoCo's effective friction under sustained tangential load is below the geom μ. Kept as a documented
component with a parity result; the friction-load advantage it targets would need a contact model calibrated to
Coulomb friction (or hardware).
