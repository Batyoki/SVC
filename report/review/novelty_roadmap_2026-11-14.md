# Where SVC can beat Current as Touch and the vision-plus-touch papers: novelty roadmap (2026-11-14)

The rule is software (simulation) now, with every direction designed so it carries over to the ViperX 300 s and LEAP
hardware later. Each direction lists its hardware step. Nothing here has been run on GPU. The one CPU pilot (§3.2)
is marked as such.

---

## 1. Where the field stands (checked 2026-11-14)

| Paper | What it needs | What it outputs | Gap we can attack |
|---|---|---|---|
| Current as Touch (2607.03529) | Real teleop demos per hand; raw current + q, 10 frames | A compliance target inside one ACT policy | Learned per hand and task. Partial out-of-range generalisation (41.7 % stable at 350 g). No location, force, mass or uncertainty. Current quality depends on the hand |
| Visible Touch (2609.14156) | A tactile sensor | Contact drawn into the image (LIBERO BC-T, miniVLA, π0.5) | Needs tactile hardware at train *and* test time |
| TAP-VLA (2606.29089) | Tactile shear sensor | Shear field drawn on the image | Same: needs the sensor |
| TactX (2606.31236) | Paired data across three tactile sensors | Shared learned latent; zero-shot swap between those sensors (27.5 → 45.9 %) | Swap needs paired training data and only covers tactile sensors |
| FACTR 2 / NEXT (2606.12406) | About 10 min of free-motion data per arm | Learned external-torque estimate for BC and teleop | Force at the end effector only, no contact location. Learned, so it may not extrapolate |
| CoPRE (2609.27381) | Proprioceptive history, no labels | Contact yes/no (74 % recall at 3.5 N on ARX) | Detection only: no where, how hard or confidence |
| NoContactNoWorries (2606.24450) | RGB-D + hand current, contact labels | Per-finger contact (vision alone F1 0.51 under occlusion) | Needs labelled training data; no force or location |
| Adaptive vision-torque fusion (2604.01414) | Joint torque | Learned gate that ignores torque in free motion (+14 %) | The gate is learned, with no calibrated confidence |
| Visual predicted force (2610.04741) | Force calibration data + a Fin Ray gripper | Force from visible finger deformation | Needs a force sensor for calibration and a soft gripper |

**Pattern.** Every competitor either needs a sensor somewhere (tactile skin, F/T for labels, contact labels) or learns
an end-to-end map that is tied to one robot and one task. Nobody has a *physical* contact representation that is the
same no matter which sensor fills it.

## 2. What we have that none of them have

1. A **physics posterior on the robot's surface**: contact probability, location, normal, force and covariance, plus a
   Cramér–Rao bound saying *where contact is identifiable at all*. Nobody else has calibrated confidence or an
   identifiability map.
2. **Perfect paired ground truth in simulation**: true tactile and wrench alongside current on three embodiments. This
   allows controlled sensor-swap experiments that hardware papers cannot do.
3. **Evidence that the physics channel extrapolates**: tray accuracy is unchanged on out-of-range masses (0.97–0.98).
   The CaT-style input (`cat`) sorts at 0.58–0.61 under the same PPO.
4. **An image interface that already works**: LIBERO-Object 0.72 → 0.91 (5 seeds, p = 0.014).

---

## 3. Directions, ranked by (novelty × chance of a clean result) / cost

### 3.1 One contact image, any sensor: train with one, deploy with another (D1)  ★ top pick

**Claim.** The SVC overlay is defined on the robot's surface by physics, not learned. So true tactile, F/T, motor
current, or a camera prediction all draw the *same* image. A policy trained with one source runs with another
**zero-shot and without paired data**. The most valuable case is *train in simulation with perfect contact, deploy
on hardware with current*, which gives sim-to-real for touch without a touch sensor.

**Why it is new.**
- Visible Touch and TAP-VLA need the tactile sensor at deployment.
- TactX needs paired data and only swaps between tactile sensors.
- CaT has to be retrained per hand from real demos.
- None of them can train on simulator-perfect contact and deploy on current.

**Maths.** The mismatch between sources is the estimator's error distribution (location, force and detection
errors), which we have measured per robot. Add **noise-matched overlay augmentation**: during training, perturb the
true-contact overlay with errors sampled from the estimator's measured error model. The policy then sees at training
time the distribution it will see at deployment.

**Test (eval-only first, cheap):** cross-evaluate the LIBERO policies we already have.

| trained on → tested with | oracle overlay | svc overlay | no overlay |
|---|---|---|---|
| oracle (3 seeds) | 0.83 (have) | **new** | **new** |
| svc_point (5 seeds) | **new** | 0.91 (have) | **new** |

Pass if *oracle → svc* keeps most of its success. Pass for the stronger claim if *oracle + noise-matched
augmentation → svc* reaches svc_point's 0.91 without ever using current during training.

**Cost.**
- Eval-only, GPU, about 6–12 cells. Mechanism: a new launcher that sets `SVC_CONDITION` for the test independently of
  the training condition.
- One training run for the augmentation variant (about 8 h per seed).
- **Needs GPU approval.**

**Hardware later.** Train the overlay policy in simulation or on the ViperX with oracle-free data, then deploy with
current. Optionally add a cheap tactile skin to show three-way swapping.

### 3.2 Current teaches the camera to feel (D2), demoted after the pilot

**Claim.** Train a camera contact model **using only labels from motor current**: no tactile sensor, no F/T, no
hand labels, ever. Use the Cramér–Rao bound to keep only labels where current is identifiable. The two modalities
fail in different places:
- current is blind on the palm and upper arm, and when finger motors saturate;
- the camera is blind under occlusion.

Fused, they should cover more than either.

**Why it is new.**
- NoContactNoWorries trains the same fusion with ground-truth labels.
- Visual predicted force needs an F/T sensor for calibration.
- Lee et al. 2019 used F/T labels.
- We found no paper that supervises vision with physics-derived current labels gated by identifiability.

**CPU pilot (LIBERO-Object, run 2026-11-14), details in §5. Mixed.**
- On the fingers, a camera trained on current labels equals one trained on true labels (F1 0.928 vs 0.932).
- On the palm, where current is blind, current labels cannot teach the camera (0.09 vs 0.63 with true labels).
  Confidence gating makes it worse.
- The complementary-coverage half of the claim fails in this pilot, so D2 is demoted. The LEAP version below would
  only be worth running with a bias-aware positive-unlabelled loss.

**Full test.** Do it on the LEAP hand, where finger saturation hides force from current (the grip–load diagnosis,
§8.3 of the critical review). Report per-region F1 against ground truth for:
- current;
- camera trained on current labels;
- camera trained on true labels (upper bound);
- the fusion.

Pass if the fusion beats current alone in the regions current cannot identify, and the camera trained on current
labels is close to the one trained on true labels.

**Hardware later.** Directly usable: the robot labels its own camera data while it works.

### 3.3 Physical measurement vs a learned current map (D3): probe run, claim weakened

**Claim.** CaT's out-of-range weakness is structural: a learned correlation cannot extrapolate. A physical estimate
(m̂ = −F_z/g after taring) does extrapolate. We have this under PPO:
- `cat` collapses;
- `svc` ≈ `oracle_plus`;
- out-of-range masses leave tray accuracy unchanged.

**Supervised probe: run 2026-11-14, full table in §6. The claim does not survive as stated.**
- The probe is a regressor on CaT's exact input (raw current + q, 10 frames), trained *with* mass labels on the
  clean training range.
- On clean sensors it reads mass **as well as or better than** m̂: sort accuracy 0.84–0.93 vs 0.78–0.84. That
  includes the out-of-range masses. The information is in raw current, and a supervised map extrapolates over this
  range.
- **It collapses under one realistic error: encoder zero offsets** (0.5° per joint, as after re-mounting or
  recalibrating a horn). Accuracy falls to 0.55–0.66 while m̂ is unaffected (0.78–0.84). Lag, stale packets, current
  bias and k_t drift do not hurt it.
- **But training with offset augmentation fixes it fully** (0.79–0.86).

**What survives.** The physical estimate needs no mass labels and no foreknowledge of which sensor errors the
hardware will have. A learned map needs labels plus augmentation for every error that matters. That is a
convenience and robustness argument, not "physics extrapolates and learning does not". The PPO collapse of `cat`
(sorting 0.58–0.61) is therefore an optimisation or representation effect, not missing information. The paper must
say so.

**Hardware later.** Bottle-pouring hold on the ViperX: CaT's own out-of-range test, done with a physical estimate.

### 3.4 Sensing-aware actuation: keep the contact visible to current (D4)

**Claim.** Proprioceptive touch fails in two places:
- when a motor **saturates**, current stops carrying force;
- when a stiff position servo hides small forces in tiny tracking errors.

Both are *software settings* on a Dynamixel: current limit, PID gains and current-based position mode. Choose them
online from the Fisher information of contact force through the servo, so contact stays measurable during the phases
that matter. This turns CaT's "depends on the hand's hardware" limitation into a design rule and a controller.

**Maths.**
- Observation model i = clip(k_p·e + τ_dyn, ±i_max)/k_t.
- Fisher information is 0 under saturation. In the linear range it scales with k_t² / σ_i².
- Pick the lowest stiffness that still meets the task's tracking bound, subject to P(saturation) < ε.

**Our own evidence.** In the grip–load runs the LEAP finger motors sat at their limit while true finger forces
reached 150–285 N. Current could not see them.

**Test (CPU).** On the LEAP hand (UR5e and ViperX), compare fixed gains with sensing-aware gains:
- force-estimation error and detection F1 against ground truth;
- crush and lost rates on the hold-and-pour test.

**Hardware later.** It is only register writes. This is the cheapest hardware-ready contribution.

### 3.5 Haptic exploratory procedures from current (D5)

**Claim.** Humans identify object properties with stereotyped movements (Lederman & Klatzky 1987):
- *lift* for weight;
- *press* for hardness;
- *wield* for centre of mass;
- *lateral motion* for friction.

Each maps onto a short arm or gripper motion whose current response gives a physical number:
- m̂ from the lift (have);
- stiffness k̂ = ΔF/Δx from a squeeze ramp, with force from current and displacement from the encoder;
- centre-of-mass offset from the wrist torque in two tilts;
- μ̂ from the slip onset under a slow pull.

A policy conditioned on these numbers can sort or handle by property. CaT's foam-cup result is a stiffness problem
that CaT learns implicitly.

**Novelty.** Medium. Gripper stiffness estimation exists on its own. The new part is all four procedures from
current alone, with confidence, feeding a policy, and checked out of range.

**Cost.**
- Needs compliant objects in simulation (per-object `solref` stiffness; MuJoCo supports direct stiffness and damping).
- One new sorting task (soft vs rigid).
- CPU for identification, GPU only if a policy is trained.

### Parked (and why)

- **Physics vs learned estimators (NEXT, CoPRE) as a benchmark.** In simulation the physics model is exact, so the
  comparison is biased towards us. Do it on hardware, where FACTR 2's argument about inaccurate models can be
  tested fairly.
- **Uncertainty-gated fusion vs the learned gate of 2604.01414.** Worth one line. Our LIBERO `svc_posterior`
  (uncertainty drawn) did worse than `svc_point` (0.81 vs 0.91), so drawing uncertainty is not obviously good.
- **More grip control.** Both grip techniques (lock-in, grip–load coupling) were limited by contact artefacts in the
  simulator (critical review §8).

---

## 4. Order of work

**Before the 11-18 deadline (CPU, no approval needed):**
1. D3 supervised probe and degradation sweep: done (§6). The claim is weakened to "label-free and robust without augmentation".
2. D2 LIBERO pilot: done (§5), mixed. Not extended before the deadline.
3. Deck, paper, report and website: add the `cat` result, the negative grip results, and this roadmap as future work.

**First GPU job (approved 2026-11-14, queued as job 36404 on the A100 chain, ahead of the RL backlog):** D1 cross-evaluation of existing policies, eval only, 16 cells. It is
the cheapest test of the biggest claim.

**After the deadline:**
- D1 noise-matched augmentation training;
- D4 sensing-aware gains on LEAP;
- D2 on LEAP;
- D5 compliant objects.

**Hardware phase:**
- D4 (register writes) and D3 (bottle pouring) first: no new hardware.
- Then D1 sim-to-real with current.
- Then a cheap tactile skin for the three-way swap.

---

## 5. D2 pilot result (CPU, LIBERO-Object, 2026-11-14)

**Setup.** Script: `ctv_pilot.py`, in the session scratchpad. Output: `ctv_pilot.json`.
- Small CNN on agentview + wrist images at 64×64; frames at 10 Hz.
- 400 training demos (demo index < 40), 100 test demos (≥ 40), 7,456 test frames.
- 6 epochs per label source.
- Score is F1 against true contact.

| Method | left finger | right finger | palm (hand body) |
|---|---|---|---|
| current only (SVC posterior, p > 0.5) | **0.975** | **0.950** | 0.293 (P 0.66, R 0.19) |
| gripper width, threshold fitted on true labels | 0.902 | 0.903 | 0.433 |
| camera ← true labels (needs a sensor) | 0.932 | 0.922 | **0.627** |
| camera ← current labels | 0.928 | 0.919 | 0.092 |
| camera ← confident current labels (p > 0.9 / < 0.1) | 0.895 | 0.883 | 0.024 |
| fusion: current OR camera (confident labels) | 0.961 | 0.953 | 0.295 |
| fusion: mean probability | 0.962 | 0.948 | 0.163 |

**Verdict: mixed. The interesting half failed.**
- **Where current is identifiable, its labels are as good as true labels for teaching a camera:** 0.928 vs 0.932 on
  the fingers. That stands on its own: a robot can label its own camera data. But the camera then adds nothing to
  current there (fusion ≤ current).
- **Where current is blind (palm), its labels cannot teach the camera.** The camera reaches 0.63 with true labels but
  only 0.09 with current labels. Gating by confidence made it worse (0.02): fewer, more biased positives. Current
  only sees palm contacts that push hard, so the labelled positives are not a random sample of palm contacts. That
  breaks the assumption that positive-unlabelled learning relies on.
- D2 drops from second to fourth in the ranking. It is worth a sentence in the paper ("current labels match true
  labels for training a visual contact detector where current is identifiable"). It is not a headline.

---

## Sources

- Current as Touch: https://arxiv.org/abs/2607.03529
- Visible Touch: https://arxiv.org/pdf/2609.14156
- TAP-VLA, tactile annotation prompting: https://arxiv.org/pdf/2606.29089
- TactX, shared tactile representations across sensors: https://arxiv.org/abs/2606.31236
- FACTR 2: https://arxiv.org/html/2606.12406v1
- CoPRE: https://arxiv.org/pdf/2609.27381
- NoContactNoWorries: https://arxiv.org/pdf/2606.24450
- Learning When to See and When to Feel: https://arxiv.org/html/2604.01414
- Robot Learning with Visual Predicted Force: https://deeplearn.org/arxiv/838807/robot-learning-with-visual-predicted-force
- Making Sense of Vision and Touch (Lee et al. 2019): https://arxiv.org/pdf/1810.10191
- Real-time force regulation for whole-hand grasping: https://arxiv.org/pdf/2609.30082
- TA-VLA, torque-aware VLA: https://www.researchgate.net/publication/395388004_TA-VLA_Elucidating_the_Design_Space_of_Torque-aware_Vision-Language-Action_Models
- Survey of tactile- and force-aware robot learning: https://arxiv.org/pdf/2608.07558
- Lederman & Klatzky (1987), Hand movements: a window into haptic object recognition, Cognitive Psychology 19(3)

---

## 6. D3 supervised probe (CPU, ViperX weight sort, 2026-11-14)

**Setup.** `svc/rl/probe_cat.py` on `svc/rl/eval_lockin.py run --est passive` episodes. Output:
`data/lockin/probe_cat.json`.
- Scripted plan replay. For each episode: true mass, m̂, and the last 10-step (current, q) window of the lifted hold.
- Fit set: 241 lifted episodes, clean, training range (seed0 30000–30250).
- Test: 100 episodes per cell (seed0 20000), with 80–83 lifted.
- Sort accuracy uses a 0.185 kg split.
- The **offset-augmented MLP** adds 241 fit episodes with encoder offsets.

| realism | range | physical m̂ | MLP on CaT input | ridge on CaT input | MLP + offset augmentation |
|---|---|---|---|---|---|
| clean | train | 0.81 | 0.84 | 0.82 | 0.79 |
| clean | lighter light | 0.84 | 0.84 | 0.84 | 0.80 |
| clean | heavier heavy | 0.78 | **0.93** | 0.81 | 0.90 |
| lag + stale | train / lighter / heavier | 0.79 / 0.83 / 0.76 | 0.84 / 0.83 / 0.91 | 0.78 / 0.82 / 0.79 | 0.81 / 0.83 / 0.88 |
| current bias | train / lighter / heavier | 0.81 / 0.84 / 0.78 | 0.85 / 0.86 / 0.90 | 0.76 / 0.78 / 0.82 | 0.81 / 0.81 / 0.93 |
| current bias ×3 (55–58 lifted) | train / lighter / heavier | 0.78 / 0.81 / 0.75 | 0.65 / 0.74 / 0.82 | 0.75 / 0.74 / 0.84 | 0.65 / 0.69 / 0.78 |
| k_t drift | train / lighter / heavier | 0.82 / 0.86 / 0.79 | 0.84 / 0.84 / 0.91 | 0.84 / 0.86 / 0.84 | 0.84 / 0.87 / 0.90 |
| **encoder offsets 0.5°** | train / lighter / heavier | **0.81 / 0.84 / 0.78** | **0.65 / 0.66 / 0.66** | **0.55 / 0.64 / 0.57** | 0.79 / 0.82 / 0.85 |
| all stacked, without offsets | train / lighter / heavier | 0.80 / 0.83 / 0.78 | 0.81 / 0.86 / 0.89 | 0.75 / 0.82 / 0.79 | 0.84 / 0.88 / 0.88 |
| all stacked | train / lighter / heavier | **0.80 / 0.83 / 0.76** | **0.61 / 0.65 / 0.65** | **0.53 / 0.53 / 0.53** | 0.81 / 0.84 / 0.86 |

Mean absolute errors follow the same pattern:
- m̂: 0.07–0.11 kg everywhere.
- MLP: 0.06–0.09 kg, rising to 0.18–0.21 kg with encoder offsets.

**Notes.**
- m̂ sorts only about 0.8 here, against 0.97 tray accuracy in the RL runs. These are scripted replays that include
  crushed and short-hold episodes, so m̂ often comes from a brief hold. Both estimators see the same episodes.
- **`load_friction` is a no-op in the RL environments.** It is implemented only in `svc/sim/probe.py` (estimator
  data collection), so its rows equal clean. The "all" preset in RL runs therefore never included load-dependent
  friction. This needs a note wherever wave-A "all" results are quoted for RL.

---

## 7. D1 cross-sensor test: verification and status (2026-11-15)

**Code.**
- `svc/cross_eval.py`: one cell; the test contact source is set apart from the training source.
- `slurm/xeval_pack.sbatch`: K cells per GPU job.
- Reads a staged copy in `data/xeval_stage/` (14 GB of datasets plus 10 checkpoints). The originals sit on the login
  node's local NVMe, which compute nodes cannot read.

**Checks run before trusting it.**
1. **The overlay really swaps.** Same demo, replayed live under each source (LIBERO-Object task 0, demo 0, CPU
   software rendering):
   - perfect touch and current overlays differ in 3.2 % of pixels;
   - both draw contact on the same frames (92 and 93 of 148);
   - current's drawing is smaller (1.5 % vs 2.8 % of pixels).
   Live drawings match the stored training images as closely as the plain images do (mean |Δ| 8.2–8.5 vs 8.35).
   So drawing adds no mismatch beyond what replaying the demo already causes.
   Figure: `overlay_swap_frame.png` (scratchpad), frame 125.
2. **End to end on CPU.** The oracle s0 policy run with the current overlay, 2 episodes per task:
   - it loaded and evaluated;
   - per-task loss −25.6 to −27.6 (a trained policy);
   - success 0.75 over 20 episodes.
3. **Silent-failure guard.** On a failed checkpoint load, LIBERO prints `[error] cannot load pretrained model` and
   then **evaluates the untrained policy anyway**. The CPU smoke test hit this (a GPU-saved checkpoint loaded on
   CPU). `cross_eval.py` now aborts on that line.
4. **Thread oversubscription.** `slurm/common.sh` sets OMP/MKL threads to all job CPUs in every process. Job 36404
   (K = 8 × 9 processes, 64 threads each) drove node1 to load 260 on 128 cores and ran about 10× slower. It was
   cancelled after 2 h 54 min with no cell finished. `xeval_pack.sbatch` now sets one thread per process. The
   resubmission is job 36408, K = 7, 64 CPUs, at the head of the A100 chain. The same setting probably slowed the
   11-01 eval pack (34533).

**Matched baselines** (original runs, 20 episodes × 10 tasks per seed):
- svc_point → svc_point: 0.935, 0.940, 0.900, 0.880, 0.915 (mean 0.914);
- oracle → oracle: 0.695, 0.930, 0.870, 0.765, 0.760 (mean 0.804);
- plain: 0.719.

The current-trained policy beats the perfect-touch-trained one. That is a hint that the estimator's noise acts like
augmentation.

### 7.1 Results (job 36408, 2 h 21 min, 2026-11-15)

LIBERO-Object, BC-Transformer. Each cell is 20 episodes × 10 tasks per seed, with the same seeds and weights as the
original runs. Only the contact source drawn at test time changes. The script is `analysis/xeval_table.py`, which
writes `data/xeval_stage/xeval_results.json`.

| trained on | tested with | per seed (s0–s4) | mean |
|---|---|---|---|
| current (svc_point) | current (matched) | 0.935 0.940 0.900 0.880 0.915 | **0.914** |
| current (svc_point) | **perfect touch (oracle)** | 0.890 0.940 0.880 0.920 0.925 | **0.911** |
| current (svc_point) | nothing (plain) | 0.450 0.120 0.430 (s0–s2) | 0.333 |
| perfect touch (oracle) | perfect touch (matched) | 0.695 0.930 0.870 0.765 0.760 | 0.804 |
| perfect touch (oracle) | **current (svc_point)** | 0.675 0.890 0.705 0.720 0.615 | **0.721** |
| perfect touch (oracle) | nothing (plain) | 0.415 0.005 0.520 (s0–s2) | 0.313 |
| no overlay (plain) | nothing | 0.800 0.705 0.675 0.570 0.845 | 0.719 |

**Paired differences, with 95 % hierarchical bootstrap intervals over seeds then tasks:**

| comparison | change | 95 % CI |
|---|---|---|
| current-trained: swap to perfect touch vs matched | **−0.003** | [−0.034, +0.031] |
| perfect-trained: swap to current vs matched | **−0.083** | [−0.157, −0.023] |
| current-trained: overlay removed | −0.592 | [−0.810, −0.408] |
| perfect-trained: overlay removed | −0.518 | [−0.922, −0.250] |
| deployed on perfect touch: current-trained minus perfect-trained | **+0.107** | [+0.022, +0.195] |
| deployed on current: perfect-trained minus current-trained | −0.193 | [−0.286, −0.103] |
| perfect-trained, deployed on current, minus the plain policy | +0.002 | [−0.157, +0.161] |

**Verdict: half of D1 holds strongly, and it is the more useful half. The other half fails as predicted.**
1. **A policy trained on motor current is sensor-agnostic.** Swapped to perfect contact at test time, it loses
   nothing (0.914 → 0.911, CI contains 0). It also beats a policy trained on perfect contact, *on perfect contact*
   (+0.107, CI excludes 0). Training on the current-based estimate gives a better *and* transferable policy. The
   estimator's errors act as built-in augmentation.
2. **A policy trained on perfect contact does not survive the swap to current.** It drops 0.804 → 0.721 (CI
   excludes 0), down to the level of a policy with no overlay at all. Naive "train on perfect simulator touch,
   deploy on current" fails. This is exactly the gap that noise-matched augmentation (§3.1) is meant to close. It is
   now the one remaining D1 experiment.
3. **The policies really use the contact image.** Removing it drops both to 0.31–0.33, far below the plain policy
   (0.72). This rules out "the overlay is ignored, and success comes from something else".

**The claim this supports (new relative to Visible Touch, TAP-VLA, TactX and CaT).** *Physics-grounded contact
images make the sensor interchangeable in one direction: a policy trained on cheap motor current runs unchanged,
with no loss, when given ideal tactile or F/T contact, and it outperforms a policy trained on the ideal sensor.*
- Visible Touch and TAP-VLA need the tactile sensor at train and test time.
- TactX needs paired data.
- CaT cannot be fed any other sensor.

**Recipe for sim-to-real.** Simulate the *estimator*, not the ideal sensor. Run the current-based estimator on
simulated current during training, which is what `svc_point` already does. Do not draw perfect contact.

**Caveats.**
- One benchmark (LIBERO-Object), one policy class, 5 seeds (3 for the overlay-removed cells).
- "Perfect contact" is simulator ground truth drawn with our renderer, not a real tactile sensor's output.
- The plain-overlay cells use the G0 plain runs for s0–s2 and `libero_svc_more` for s3–s4.

### 7.2 Closing the failed direction: noise-matched perfect contact (queued 2026-11-15 23:30)

**Idea.** Train on perfect contact, but draw it through a statistical model of how the current-based estimator
errs. The policy then already sees at training time what current will show it at deployment. Current is not needed
during training: only a short calibration recording to fit the model.

**Code.**
- `svc/data/noise_matched.py`: `fit`, `render` and `check`.
- `svc/train_xsensor.py`: train on one source; LIBERO's own final evaluation is on another.
- `slurm/train_xsensor.sbatch`: trains, then runs `cross_eval` on perfect contact.
- `configs/sweep/libero_nm.yaml`.
- The fitted model is `data/calib/noise_matched_libero_object.json`.
- The dataset is `data/xeval_stage/policy_datasets_v2/libero_object/oracle_nm` (7.0 GB).

**The error model** has three parts per group (left finger, right finger, palm). It was fitted on demos 30–49 and
checked on demos 0–29.
- **Confidence while in contact:** the empirical quantile function of p_contact, per tercile of contact force
  (current only sees contacts that load the motors). An AR(1) Gaussian latent gives misses and false alarms their
  persistence (ρ 0.85–0.96).
- **Location:** offset from the true point. Robust median/MAD, AR(1) with ρ 0.70–0.88. False alarms sit at the
  link point plus a fitted offset.
- **Force:** log magnitude ratio (μ −0.12 to 0.29, σ 0.28–0.86) plus direction noise fitted to the median angle
  (14–23°), AR(1).

**Synthetic vs real estimator, on held-out demos** (`check`):

| group | F1 real / synth | recall | false alarm | median location error, mm |
|---|---|---|---|---|
| left finger | 0.977 / 0.973 | 0.958 / 0.954 | 0.002 / 0.006 | 40.7 / 40.8 |
| right finger | 0.941 / 0.955 | 0.894 / 0.918 | 0.006 / 0.004 | 37.1 / 36.9 |
| palm | 0.278 / 0.227 | 0.187 / 0.139 | 0.034 / 0.017 | 17.6 / 18.8 |

**Dataset check** (wrist camera, 4 tasks, 12 demos each):

| overlay | mean pixels drawn | frames with drawing |
|---|---|---|
| perfect | 3.14 % | 58 % |
| perfect + noise model | 0.80 % | 43 % |
| real current | 0.96 % | 49 % |

All three datasets keep the same demos (174 in those 4 tasks), and the structure matches the oracle dataset (0
problems over 10 files). Figure: `report/figures/noise_matched_frames.png`.

**Queued.**
- Job 36413 on the H100 chain: seeds 0–1, after 35193.
- Job 36414 on the A100 chain: seeds 2–4, after 35209.
- Both sit ahead of the RL backlog. Each trains 50 epochs, evaluates on the live current overlay (the deployment
  test), then on perfect contact.
- Expected results 11-16, roughly 14:00–18:00.

**Pass criteria.**
- Trained on noise-matched perfect contact, deployed on current: ≥ 0.80 (the perfect-trained policy on perfect
  contact), and ideally close to 0.914 (the current-trained policy).
- The same policy on perfect contact should not lose more than about 0.03.

### 7.3 Noise-matched results: final, 5 of 5 seeds (2026-11-16 18:15)

Job 36413 (H100, seeds 0–1) finished in 7 h 09 min. Job 36414 (A100, seeds 2–4) finished in 11 h 04 min, inside its
12 h limit. Neither had load errors. Table: `analysis/nm_table.py`, which writes `data/xeval_stage/nm_results.json`.

| trained on | tested with | s0 | s1 | s2 | s3 | s4 | mean | sd |
|---|---|---|---|---|---|---|---|---|
| perfect + noise model | current | 0.690 | 0.885 | 0.910 | 0.575 | 0.935 | **0.799** | 0.158 |
| perfect | current | 0.675 | 0.890 | 0.705 | 0.720 | 0.615 | 0.721 | 0.103 |
| current | current | 0.935 | 0.940 | 0.900 | 0.880 | 0.915 | **0.914** | 0.025 |
| perfect + noise model | perfect | 0.640 | 0.915 | 0.920 | 0.580 | 0.930 | 0.797 | 0.172 |
| perfect | perfect | 0.695 | 0.930 | 0.870 | 0.765 | 0.760 | 0.804 | 0.094 |
| current | perfect | 0.890 | 0.940 | 0.880 | 0.920 | 0.925 | 0.911 | 0.025 |

Paired differences over all 5 seeds (hierarchical bootstrap, 95 % CI):
- Noise-matched policy, current minus perfect: **+0.002 [−0.033, +0.040]**. The plain perfect-trained policy dropped
  −0.083 [−0.157, −0.023]. Seeds 2 and 4, which had dropped −0.165 and −0.145, now change by −0.010 and +0.005.
- Deployed on current, noise model minus plain perfect training: **+0.078 [−0.077, +0.244]**. Per seed: +0.015,
  −0.005, +0.205, −0.145, +0.320. The gain sits on the seeds that had dropped, and seed 3 lost.
- Deployed on current, noise model minus training on current: **−0.115 [−0.254, +0.003]**.
- Deployed on perfect, noise model minus plain perfect training: −0.007 [−0.133, +0.112].

**Overlay coverage check** (CPU, `novel/coverage_nm.py` in the scratchpad, 10 tasks × 8 scoring demos, pixels that
differ from the plain dataset):

| dataset | wrist pixels drawn | frames with a drawing |
|---|---|---|
| perfect (oracle) | 3.10 % | 58 % |
| current (svc_point) | 0.85 % | 47 % |
| perfect + noise model | 0.93 % | 46 % |

**Reading, final.**
1. **The source-swap drop is explained by the estimator's error statistics.** Training on perfect contact passed
   through the fitted error model removes it completely (+0.002 vs −0.083). The sensor-agnostic interface can
   therefore be reached from either side: train on current, or train on perfect contact with fitted noise.
2. **The higher, steadier level of current-trained policies is not explained.** The noise-matched policy sits at
   the perfect-trained level (0.80 vs 0.80) with an even larger seed spread (sd 0.16 vs 0.025); two of its five
   seeds fall to 0.58–0.69. The gap to training on current, −0.115, just touches 0 at the upper CI end.
3. **Overlay coverage is now ruled out as the cause.** The noise-matched overlay draws as few pixels as the
   current-based one (0.93 % vs 0.85 %, 46 % vs 47 % of frames) and still does not reach its level.
4. **Remaining hypotheses:**
   - error *timing*: the noise model flickers 1.8× as often as the real estimator on the fingers (table above);
   - errors that follow the robot's own motion: the real estimator's false alarms and confidence dips may come from
     unmodelled dynamics during fast moves and gripper closing (not measured yet). A noise model driven by ground
     truth cannot produce them, and they could act as an extra, consistent cue.

**One mismatch found** (CPU, 80 held-out demos, scratchpad `novel/temporal.py`). The model matches rates
(F1, recall, false alarms, location error), but not the timing of errors:

| | ground truth | real estimator | noise model |
|---|---|---|---|
| left finger, on/off switches per episode | 2.7 | 3.0 | 5.3 |
| right finger, on/off switches per episode | 2.7 | 4.1 | 7.5 |
| palm, on/off switches per episode | 1.4 | 3.4 | 3.6 |

Its misses are scattered, while the real ones come in long runs (onset lag +1/+2 frames for the real estimator).

**Practical recipe.** Train on the estimator's real output computed from simulated current. Simulation always has
it, it gives the best and most stable policies (0.914, sd 0.025), and they keep working on a perfect source.

**Possible next tests** (each needs approval; one 5-seed batch, about 7 h on two GPUs):
- noise model v2: misses drawn as runs with the real run-length distribution, instead of an AR(1) latent. It tests
  the timing hypothesis.
- "motion-correlated errors": add to the perfect overlay only the real estimator's false alarms (the times it fires
  without true contact). It tests the second hypothesis.

### 7.4 Audit (2026-11-16)

A full audit of the code, pipeline, statistics and every headline number is in `report/review/audit_2026-11-16.md`
(flaws ranked, claim-by-claim verification, what was implemented in new files, what needs approval). Two estimator
guards it found missing are implemented as `svc/estimator/svc_estimator_v2.py` and measured by
`analysis/audit_estimator_v2.py`; the weight-sort re-analysis by tray accuracy is `analysis/audit_rl_weight_sort.py`.
Proposed GPU test for D1: an oracle overlay without the Panda hand group (the oracle draws it in 22 % of frames, the
estimator detects it in 6 %) and one at opacity 0.85, 5 seeds each.
