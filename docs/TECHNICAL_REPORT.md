# SVC — Sensorless Visible Contact: technical report

*B.Tech project (BTP), IIT Dharwad. State as of 2026-10-30. Code: `/export/home/kote/yash/BTP`.*

This document records what was built, how it works, how each result was produced, what went wrong along the way
and how it was fixed, and how to rerun everything. Figures are in `figures/` (PDF for the paper, PNG for slides),
and every number they show is in `figures/numbers.json`. `python analysis/make_figures.py` rebuilds them all.

---

## 1. The idea in one paragraph

Visuomotor robot policies see the world through cameras, but **contact** — which finger is touching, where, and how
hard — is mostly invisible in an image: it happens behind the object, under the fingertip, or at a scale of
millimetres. Tactile skins and force/torque sensors measure it but are expensive, fragile and absent on most
low-cost arms. Every Dynamixel servo, however, reports its **present current**, and current is torque. SVC
estimates the contact from that signal alone. It takes servo current and joint state, subtracts the torque the
robot's own dynamics explain, and is left with the external torque. It then finds which point on the robot's
surface, pushed by a force inside the friction cone, best explains that torque. Finally it **draws the result
into the camera image** as a probability-weighted blob with a force arrow, so an unmodified image-based policy can
"see" the contact. No tactile hardware is needed, and the estimator never looks at the scene.

![concept](../figures/fig_concept.png)
*Figure 1 — the pipeline (top) and real data from it (bottom): elbow current, the estimated vs true external
torque at the elbow, and the camera image before/after the SVC overlay (ViperX 300s, held-out probe episode).*

### Questions the project answers

| id | question | how it is tested | status |
|---|---|---|---|
| H1 | Can contact location be estimated from servo current alone, on different embodiments? | held-out probe episodes with simulator ground truth; F1, false alarms, location error, calibration | **done** (VX300s, LEAP, Panda) |
| C2 | Where on a robot is contact identifiable at all, and does motion help? | Cramér–Rao bound (CRLB) maps over the end-effector surface | **done** |
| G0 | Does a policy benefit from *visible* contact at all (perfect information)? | LIBERO-Object BC-Transformer, plain images vs ground-truth (oracle) overlays, 3 seeds | **done: +16 points** |
| Main | How much of that benefit does the *sensorless* overlay recover, and is the uncertainty display useful? | 8 input conditions × 3 seeds; sensor-gap recovery R | **running** (jobs 34507–34517) |

---

## 2. System overview

```
servo current i, joint q, q̇ ──► momentum observer ──► residual r ≈ τ_ext ──► friction-cone fit at every
     (what the bus reports)       + online friction ID     (+ noise σ)           candidate surface point
                                                                                      │ likelihood
                                                                                      ▼
  camera image ◄── project Gaussian + force arrow ◄── particle filter per jaw / finger / palm
       │             (P(contact) → opacity)              → P(contact), location, force, covariance
       ▼
  visuomotor policy (LIBERO BC-Transformer)
```

Only `configs/robot/<robot>.yaml` (joint list, contact groups, servo constants) and the MJCF model change between
embodiments. Three are implemented:

| embodiment | model | joints seen by the estimator | contact groups | role |
|---|---|---|---|---|
| Trossen ViperX 300s (MERLIN follower arm) | MuJoCo Menagerie `trossen_vx300s` | 7 (6 arm + 1 gripper; the two jaws are one servo, folded into one coordinate) | left jaw, right jaw, palm | parallel-jaw gripper |
| LEAP hand (right) | Menagerie `leap_hand` | 16 XC330 servos | index, middle, ring, thumb, (palm) | dexterous hand |
| Franka Panda in LIBERO | robosuite 1.4 model | 9 (7 arm + 2 fingers) | left finger, right finger, hand | policy-learning benchmark |

---

## 3. Simulation of the sensing (what the estimator gets)

All estimator inputs are produced the way a real Dynamixel bus would deliver them (`svc/sim/current.py`).

* **Current**: `i = τ_m / k_t + noise`, quantised to the register resolution. `τ_m` is the torque the motor actually
  produced, including any gravity compensation the model applies on the motor's behalf. Constants are taken from
  the servo datasheets:
  * VX300s: XM540 2.4 N m/A, XM430 1.8 N m/A; the gripper is a rack drive at about 90 N/A; LSB 2.69 mA.
  * LEAP: XC330 0.52 N m/A; LSB 1 mA.
* **Position / velocity**: quantised to the encoder resolution, velocity with additive noise.
* **Domain randomisation of the true robot** per episode (`svc/sim/domain_rand.py`). The estimator always keeps
  the nominal model, so model error is part of every test:

  | parameter | range (× nominal) |
  |---|---|
  | joint damping | 0.7–1.3 |
  | Coulomb friction (frictionloss) | 0.5–2.0 |
  | armature | 0.8–1.2 |
  | link mass & inertia | 0.9–1.1 |
  | torque constant k_t | 0.9–1.1 |
  | sensor noise scale | 0.5–2.0 |

* **Ground truth** (`svc/sim/ground_truth.py`): every MuJoCo contact on a robot body, aggregated per contact group
  (force-weighted position, total force, normal), plus the true external joint torque `τ_ext`. Ground truth is
  used only for scoring and for the oracle condition.

### Probe episodes (`svc/sim/probe.py`, `configs/task/probe_*.yaml`)

To test the estimator on contacts all over the surface, each episode:
1. moves freely for 0.6 s (contact-free data, used for σ calibration and as negatives);
2. picks 3 targets, each a random surface point of a random group plus a reachable arm pose (IK);
3. places a box obstacle exactly there and approaches;
4. presses 4–15 mm, holds, optionally slides up to 12 mm, and retracts.

| | VX300s | LEAP |
|---|---|---|
| episodes | 200 (680 MB) | 200 (980 MB) |
| physics / logging | 2 ms / every 2 steps (4 ms) | same |
| split | σ calibration 0–49, tuning 50–99, **test 100–199** | same |

---

## 4. The estimator (`svc/estimator/`)

### 4.1 Momentum observer — external torque without accelerations (`observer.py`)

With generalised momentum `p = M(q) q̇`,

  `r(t) = K ( p(t) − p(0) − ∫ (τ_known + Ṁq̇ − (C q̇ + g) + r) ds )`,  so that  `ṙ = K (τ_ext − r)`.

* `τ_known = k_t·i + τ_passive − τ_friction(nominal)`.
* `M` and the bias `C q̇ + g` come from MuJoCo's own routines (`mj_fullM`; `svc/estimator/dynamics.py` handles
  both MuJoCo 3.2 and 3.10 signatures). `Ṁq̇` is computed by finite difference.
* Gain `K = 40 s⁻¹`, i.e. a 25 ms time constant.

**Problem found:** `r` contains `K·M·q̇` directly, so encoder velocity noise reaches the output almost unfiltered.
On the Panda this gave a 4 N m residual floor, about 4 N m on the base joint. **Fix:** a first-order output
low-pass (`filter_tau = 25 ms`) cut it to 1.0 N m. LEAP's light fingers have little velocity noise and the filter
only added lag, so LEAP uses `filter_tau = 0`.

### 4.2 Online friction identification (`friction.py`)

Friction is the largest model error on geared servos; on the VX300s elbow it is about 0.9 N m. While a joint
slides, the friction error is `d_j = −Δf_c,j tanh(q̇_j/ε) − Δb_j q̇_j = φ_jᵀθ_j`. A per-joint recursive
least-squares fit (forgetting factor 0.9995) estimates `θ_j`. The regressor is low-passed with the observer gain
so that it matches the observer's own lag. The fit runs only where it is valid:
* only on steps where no contact is detected (`P(contact) < 0.2` for every group);
* only where the joint is clearly sliding (`|q̇| > 2ε`); inside the stiction band friction can be anything
  in ±f_s;
* not within 5 mm/mrad of a joint limit, where the unmodelled limit torque would be fitted as friction.

The identified correction `φᵀθ̂` is added to `τ_known`.

**Validation** (`analysis/check_friction_id.py`, against the true randomised friction):
* elbow Coulomb correlation 0.98, with error 5× below the true deviation;
* damping correlation 0.94–0.97.

**Gripper exception:** the VX300s gripper has too little free motion to identify, and ID there *raised* its σ
from 0.33 to 0.44. Excluding it (`friction_id_exclude: [left_finger]`) improved jaw F1 by +0.05 to +0.06
(paired comparison on 100 test episodes; Figure 5a).

### 4.3 Residual noise model σ (`calibrate_sigma_split`)

* σ is per joint and has two values: one for moving joints and a larger one inside the stiction band.
* Both come from the contact-free probe episodes 0–49, using the ground-truth quiet mask and skipping a 1 s
  warm-up: σ = std + |mean| of the residual.
* The two are blended per step by `w = tanh(|q̇|/2ε)`.
* VX300s moving σ ≈ 0.05–0.35 N m (largest on shoulder, elbow and gripper). Values are in `data/calib/<robot>.yaml`.

### 4.4 Friction-cone likelihood (`likelihood.py`)

For a candidate contact point `x` with outward normal `n` and point Jacobian `J(x)`:

  `e(x) = min_{f ∈ FC(n, μ)} ‖ Σ_r^{-1/2} ( r − J(x)ᵀ f ) ‖²`,   `L(x) ∝ exp(−e(x) / 2T)`.

* The friction cone (μ = 0.6) is linearised into 6 edges, `f = Dλ` with `λ ≥ 0`, and only *pushing* forces
  are admissible.
* This gives a batched non-negative least-squares problem, solved for all candidates at once with FISTA
  (80 iterations).
* The fit returns the best force and the torque it explains.
* `T` is a likelihood temperature, tuned per robot, that absorbs model error.

### 4.5 Detection: is there a contact on this group?

* **Evidence gap:** `gap = e_null − min_x e(x)`, where `e_null = ‖Σ^{-1/2} r‖²` is the no-contact error.
* **Probability:** a zero-anchored Hill curve, `P = gap^k / (gap^k + θ^k)` with `k = max(θ/scale, 4)`. It is 0.5
  at the threshold θ and exactly 0 when there is no evidence.
* **Why not a logistic:** it gave P = 0.27 for zero evidence at LEAP's θ = 4, even on the fixed palm that no
  joint can sense. That drew a "ghost blob" into every overlay frame; the Hill curve removes it (Figure 5b).
* **Smoothing:** an EMA (0.5) is applied to P.
* **Several groups in contact at once:** each group explains the residual left over by the others. This runs as
  two Gibbs sweeps, with groups ordered by how much of the full residual each can explain alone.

### 4.6 Localisation: particle filter on the surface (`particle_filter.py`, `svc/robots/surface.py`)

* **Surface samples:** each group's collision surface is sampled area-uniformly (1200–1500 points per robot)
  with a k-nearest-neighbour graph. Particles live on these samples, so "move along the surface" is a hop on
  the graph.
* **Filter:** 300 particles per group, plus 2% fresh particles each step. Weights are the cone likelihood, with
  systematic resampling when ESS < 50%.
* **Anchors:** a fixed set of farthest-point "anchors" is always evaluated too. Detection therefore does not
  depend on where the particles happen to be, and particles re-seed near an anchor that beats them all.
* **Outputs per group:** P(contact), MAP point and normal, particle mean and covariance, force, and a CRLB
  covariance at the MAP point (§5). The overlay uses `cov + cov_crlb`: particle spread plus the
  identifiability floor.

### 4.7 Optional learned term (`learned.py`, `scripts/train_learned.py`)

* **Model:** a small Conv1d+GRU over the last 32 steps of (r, q, q̇) predicts P(contact) and a categorical
  over anchors.
* **Combination:** it multiplies the physics likelihood as `L_phys · L_θ^β`.
* **Status:** with a proper episode-level split, validation loss rises from epoch 0. The earlier good numbers
  came from a leaky window-level split. The model needs much more data, so it is **off** (β = 0) in every
  result here; training now keeps the best epoch.

### 4.8 Tuning protocol

* Per robot, the temperature T ∈ {1, 10} and threshold θ ∈ {16, 32, 64, 128} are chosen on validation episodes.
* The rule is the highest F1 with false alarms ≤ 5%. An earlier "best F1" rule picked a setting with 27% false
  alarms.
* Chosen settings: VX300s T1/θ16; LEAP T10/θ4; Panda-LIBERO T10/θ64 (Figure 4).

---

## 5. Observability (C2) — where can contact be identified at all? (`svc/observability/`)

For a point contact with local surface coordinates `u ∈ R²` and force `f ∈ R³`,
`τ_ext = J_p(x)ᵀ f`, so `∂τ/∂u_i = J_rᵀ (t_i × f)` and `∂τ/∂f = J_pᵀ`.

* Stacking the whitened sensitivities over several poses gives the Fisher information. Its inverse, with a weak
  prior, is the Cramér–Rao bound on the contact-position covariance (`fisher.py`).
* `scripts/observability_map.py` evaluates it at every surface sample for a single pose, for 5 poses (motion),
  and with a frictionless normal-force prior.

![observability](../figures/fig_observability.png)
*Figure 2 — median CRLB position std per group. Motion helps everywhere (VX300s jaws 34 → 25 mm; LEAP thumb
31 → 17 mm); the thumb, with 4 independent joints, is the most identifiable finger.*

Two findings:
1. **Proximal links are hard.** On LEAP, distal links have 4 joints upstream and are localised at 12–18 mm;
   middle and proximal links (1–3 joints) at 21–33 mm. The LEAP palm is fixed, so no joint can sense it: it has no
   observability map, and with the Hill curve its P(contact) stays 0.
2. **The CRLB is not a lower bound for this estimator** (median error/CRLB ≈ 0.6): the estimator also uses the
   mesh prior (contacts must be on the surface) and temporal filtering, which the per-step bound ignores. It is
   therefore used as an identifiability *floor* in the drawn covariance, not as a claim about error.

---

## 6. Results: the estimator on held-out data (H1)

![process](../figures/fig_process_vx300s.png)
*Figure 3 — one held-out VX300s probe episode (the median-error episode): (a) servo current, the only input;
(b) residual vs true external torque; (c) P(contact) per group with true contact shaded; (d) location error
while detected.*

![accuracy](../figures/fig_estimator_accuracy.png)
*Figure 4a — accuracy per contact group on held-out data (mean, 95% CI).*

| robot | group | F1 | false alarms | location error (median per ep.) | episodes |
|---|---|---|---|---|---|
| VX300s | left jaw | 0.687 | 1.4% | 27.6 mm | 79 |
| | right jaw | 0.615 | 1.2% | 25.4 mm | 78 |
| | palm | 0.761 | 2.6% | 19.2 mm | 73 |
| LEAP | index | 0.961 | 0.9% | 20.0 mm | 45 |
| | middle | 0.945 | 1.2% | 18.6 mm | 29 |
| | ring | 0.939 | 1.0% | 20.0 mm | 54 |
| | thumb | 0.947 | 1.7% | 20.5 mm | 61 |
| Panda (LIBERO, demos 13–49) | left finger | 0.942 | 0.7% | 39.9 mm | 369 |
| | right finger | 0.913 | 0.5% | 34.6 mm | 370 |
| | hand | 0.351 | 2.6% | 29.6 mm | 224 |

How to read the table:
* **Scoring:** a step counts as detected if P(contact) > 0.5. F1 and false alarms are per step; false alarms are
  a share of the no-contact steps.
* **Location error** is the median distance from the MAP point to the true contact point while detected.
* **Calibration:** coverage of the 90% ellipsoid of `cov + cov_crlb` is 0.7–0.8 (target 0.9), so the drawn
  uncertainty is slightly overconfident. Calibrating its scale on validation episodes is an open item.
* **Detection vs physics** (`analysis/error_vs_physics.py`): missed contacts are almost all below 2 N, as
  expected.

Why the jaws are harder than the fingers:
* the gripper is driven by a single servo, so a jaw contact excites only the gripper coordinate plus the arm's
  joints, which are much stiffer and noisier (σ 0.1–0.35 N m);
* each LEAP finger has 4 dedicated, light servos (σ ≈ 0.02–0.11 N m), and a fingertip contact moves all four.

On the LIBERO Panda the fingers are detected well (precision 0.99), but hand contacts are rare and carry little
torque, so the hand is mostly detected only on firm contacts (recall 0.28). This is reported as a limitation,
not tuned away.

![tuning](../figures/fig_libero_tuning.png)
*Figure 4b — LIBERO threshold trade-off on tuning demos 3–12. θ = 64 is the highest-F1 setting within the 5%
false-alarm budget.*

![ablations](../figures/fig_ablations.png)
*Figure 5 — design choices on the same held-out episodes: (a) excluding the gripper from friction ID;
(b) Hill-curve P(contact) removes zero-evidence ghost blobs; (c) LIBERO tuning cuts hand false alarms from 37% to
2.6% and finger false alarms from 7.8% to under 1%.*

### Media

* `data/showcase/<robot>/`:
  * an HD video (1920×1080, H.264): SVC view, ground-truth view, P(contact) and error traces, residual bars;
  * stills of the median-error episode, picked by `scripts/make_showcase.py`;
  * the video covers the longest stretch with a contact that is both real and detected (±1.5 s), with the
    camera aimed there.
* `figures/conditions_<robot>/*.png`: the same contact moment at 960×720 under every image condition
  (`analysis/render_condition_figure.py`), for slides.

![conditions vx300s](../figures/conditions_vx300s.png)
![conditions leap](../figures/conditions_leap_right.png)
*Figure 6 — the image conditions on a held-out contact (top: VX300s palm contact; bottom: LEAP ring fingertip).*

---

## 7. From estimate to pixels: the policy-input conditions (`svc/render/`)

* **Projection:** the camera is a pinhole in OpenCV convention. A 3-D Gaussian (mean μ, covariance Σ) projects
  to a 2-D Gaussian through the projection Jacobian (`camera.py`).
* **Blob** (`overlay.py`): alpha-blended at `max_alpha · P(contact) · exp(−½ d_M²)`. Since 2026-10-30 it fades
  to exactly 0 on the 2σ ellipse; before, a truncated Gaussian left a visible square edge.
* **Force arrow:** 1 cm per N, capped at 8 cm. In LIBERO it is also capped at 15% of the image width, because
  the wrist camera sits centimetres away.

| condition | what the policy gets | role |
|---|---|---|
| `plain` | camera images only | baseline |
| `markers` | a dot at each group's reference point, always on | controls for "a coloured dot helps attention" |
| `current_in_state` | plain images; servo current + residual appended to the low-dim state | the non-visual way to give the same information |
| `ec2c` | plain images; command–execution mismatch appended to state (OSC goal error in LIBERO) | cheap proprioceptive contact cue |
| `binary` | markers filled when P(contact) > 0.5 | detection without location |
| `svc_point` | fixed-size blob at the MAP point, opacity = P, force arrow | location without uncertainty |
| `svc_posterior` | blob with the full covariance (`cov + cov_crlb`), opacity = P, force arrow | **the method** |
| `oracle` | fixed-size blob at the true contact, force arrow | upper bound (perfect sensing) |

![libero conditions](../figures/fig_libero_conditions.png)
*Figure 7 — what the LIBERO policy sees (128×128, upscaled here), held-out demo 13 of task 0, both fingers in
contact.*

---

## 8. LIBERO integration (`svc/data/libero_replay.py`, `libero_online.py`, `libero_train.py`)

### 8.1 Data
* **Source:** LIBERO-Object, 10 pick-and-place tasks × 50 human demos (7 GB, downloaded from HuggingFace).
* **Simulation:** robosuite 1.4.1 / MuJoCo 3.2.7 in its own environment (`svc-libero`). Physics runs at 500 Hz
  and the policy at 20 Hz (25 physics steps per action).
* **Panda spec:** `configs/robot/panda_libero.yaml`, using robosuite 1.4 names (`gripper0_finger_joint1/2`).

### 8.2 Replay → σ → estimates (`slurm/libero_pipeline.sbatch`)
1. **Replay.** Each demo's actions are replayed from its initial state. Every physics step logs servo-level
   signals:
   * current from the actuator torque;
   * quantised q and noisy q̇;
   * ground-truth contacts;
   * at each policy step, the camera poses and the OSC goal error (`ec2c`).

   Replay success and the qpos-only maximum state error are recorded. 42 of 500 demos fail or diverge
   (error > 0.25) and are dropped for every condition alike; the failures are spread across tasks.
2. **Calibration.** σ comes from contact-free steps (`data/calib/panda_libero_libero_object.yaml`).
3. **Estimation.** The residual is computed every physics step and localisation once per policy step
   (`pf_every = 25`), with tuning on demos 3–12 and evaluation on demos 13–49. Estimation runs on CPU with
   `MUJOCO_GL=glx`.

### 8.3 Condition datasets (`render` mode)
* Each task's HDF5 file is copied, and every frame of both cameras (`agentview_rgb`, `eye_in_hand_rgb`, 128 px,
  stored upside down) is redrawn with the condition, using the replay's camera pose at that step.
* State conditions add an `svc_state` vector to the observation.
* Each condition is about 7 GB. Datasets go in `data/policy_datasets/` (G0) and `data/policy_datasets_v2/`
  (main sweep: capped arrows, fade-out blobs).
* **Consistency check:** dataset joint states and the replay agree to median 0.6°, p90 1.6° on the worst joint.
  The best alignment is at zero lag; one step off doubles the error. So overlays are drawn on the frame they
  belong to.

### 8.4 Training and evaluation
* **Trainer:** LIBERO's own (`libero.lifelong.main`), unmodified: multitask BC-Transformer (ResNet image
  encoders + transformer over time + GMM action head), 50 epochs, default optimiser and batch size, on all 10
  tasks at once. Train loss is the GMM negative log-likelihood, which is why it is negative (≈ −25).
* **Wrapper** `svc/libero_train.py` changes three things only:
  1. evaluation uses `SVCRenderEnv` (`svc/data/libero_online.py`), which runs the same estimator **live** during
     rollouts (logging every physics step) and draws the condition into the policy's images;
  2. state conditions add `svc_state` to the policy's low-dim inputs;
  3. robomimic datasets are made picklable for spawned DataLoader workers.
* **Evaluation:** after training, 20 rollouts per task from LIBERO's fixed initial states, max 600 steps.
  The success rate is LIBERO's own task predicate.
* **Train/eval consistency** was verified by replaying a demo's actions through LIBERO's own evaluation path and
  comparing frames: the overlays match in position, colour and timing (Figure 8).

![train vs eval](../figures/fig_train_eval_consistency.png)
*Figure 8 — columns: training image (front), evaluation image (front), training (wrist), evaluation (wrist); one
row every 20 steps of a demo. The overlay appears at the same steps (60–120) in training and evaluation.*

---

## 9. Results: does visible contact help a policy? (G0)

![g0](../figures/fig_g0_plain_vs_oracle.png)
*Figure 9 — LIBERO-Object success, plain images vs ground-truth contact overlays (3 seeds × 10 tasks × 20
rollouts).*

| condition | seed 0 | seed 1 | seed 2 | mean ± sd |
|---|---|---|---|---|
| plain | 0.800 | 0.705 | 0.675 | **0.727 ± 0.065** |
| oracle | 0.905 | 0.900 | 0.855 | **0.887 ± 0.028** |

* **Overall:** +16 points.
  * Welch t-test over seeds: p = 0.036.
  * Wilcoxon over tasks: p = 0.02.
  * Rollouts: 532/600 vs 436/600.
* **Per task:** the oracle wins 8 of 10 tasks (task 0 +0.48, task 9 +0.37) and loses one (task 7 −0.13).
* **Consistency:** seed-to-seed spread halves (sd 0.065 → 0.028).
* **Conclusion:** perfect visible contact does help this policy, so the main sweep is meaningful. The question
  is how much of the 16-point gap the sensorless overlay recovers.

---

## 10. Main sweep (running)

* **Config:** `configs/sweep/libero_svc.yaml`, 8 conditions × seeds {0, 1, 2} on LIBERO-Object. Data:
  `policy_datasets_v2`; the arrow cap is set through `SVC_ARROW_MAX_FRAC=0.15`.
* **Plain runs:** G0's are reused (identical data and settings), leaving 21 runs in 11 SLURM jobs
  (render 34506, training 34507–34517).
* **Timing:** two runs per GPU, about 7.5 h per job. The cluster allows one job per GPU partition, so the sweep
  takes about 30 hours.
* **Checkpoints:** each run saves weights every 10 epochs.
* **Primary metric:** sensor-gap recovery `R_c = (S_c − S_plain) / (S_oracle − S_plain)`. R = 0 means no better
  than plain; R = 1 means as good as perfect sensing.
* **Figure:** `python analysis/make_figures.py --only sweep` builds `figures/fig_main_sweep.*` (success per
  condition and R per condition) as soon as runs finish; it skips conditions that have no results yet.

Comparisons the sweep is designed to answer:

| comparison | question |
|---|---|
| `svc_posterior` vs `plain` | does sensorless visible contact help? |
| `svc_posterior` vs `oracle` | how much is lost to estimation error? |
| `svc_posterior` vs `svc_point` | is drawing the uncertainty useful? |
| `svc_*` vs `binary` | does location matter beyond "in contact"? |
| `svc_*` vs `current_in_state` | is the *visual* channel better than raw proprioception for the same information? |
| `markers` vs `plain` | control: does just drawing dots change anything? |

---

## 11. Engineering log: problems found and how they were fixed

| problem | symptom | fix |
|---|---|---|
| Velocity noise in the observer | 4 N m residual floor on the Panda | output low-pass `filter_tau = 25 ms` (→ 1.0 N m); off for LEAP |
| Friction model error | ~0.9 N m residual on the VX300s elbow | online friction ID on contact-free sliding motion |
| Friction ID on the gripper | σ rose 0.33 → 0.44, jaw F1 dropped | joint-limit gating (not enough) → exclude the gripper |
| Ghost blobs | P = 0.27 with zero evidence (logistic) on LEAP's fixed palm | zero-anchored Hill curve |
| Tuning rule picked 27% false alarms | — | rule: best F1 with false alarms ≤ 5% |
| LIBERO hand false alarms 37% | noise peaks in max-over-candidates | tuned θ = 64 / T = 10 on demos 3–12 |
| Learned term looked good | the window-level split leaked episodes | episode-level split + early stopping; term disabled |
| Replay state error included velocities | false divergence flags | compare qpos only, record replay success |
| robosuite 1.4 vs 1.5 | different joint names, no `step2`, different `mj_fullM` signature | separate `panda_libero` spec; optional hook; `_full_mass` wrapper |
| LIBERO import | no top-level `__init__.py` | editable install with `editable_mode=compat` |
| DataLoader workers | h5py handles unpicklable; workers lost robomimic's obs registry | `__getstate__`/`__setstate__` patches applied at module level |
| Hydra output in the wrong place | runs wrote into `BTP/experiments` | launcher runs with `cwd = run_dir` |
| G0 weights not saved | `eval_every = epochs+1` saves only epoch 0 | `eval_every = 10` (weights every 10 epochs); G0 success numbers stay valid (final in-memory policy evaluated) |
| Wrist-camera arrows | 8 cm arrows spanned half the 128 px wrist image | cap at 15% of image width (v2 datasets) |
| Square blob edges | truncated Gaussian at 2σ | fade to 0 on the ellipse |
| `markers`/`binary` render crash | a point millimetres in front of the wrist camera projects outside int32 | skip non-finite / far off-image points (`_drawable`) |
| Render failure not caught | the job reported "completed", so dependent training would start on missing data | render job fails if any condition fails |
| Showcase framing | one fixed camera for a whole probe episode missed the gripper; stills without overlay | window around the longest detected contact; stills only when real and detected |

---

## 12. Reproducing everything

### 12.1 Environments (`environment/setup_*.sh`)
| env | contents |
|---|---|
| `svc` | MuJoCo 3.10, robosuite 1.5.1, ManiSkill 3, torch 2.11 (CUDA 12.8), hydra; this package (`pip install -e .`) |
| `svc-libero` | LIBERO, robosuite 1.4.1, MuJoCo 3.2.7, torch 2.4.1 (CUDA 12.1), robomimic; BC-Transformer |
| `svc-lerobot` | LeRobot 0.4.4 (ACT, Diffusion Policy), gym-aloha; built, not used yet |

Rendering needs `MUJOCO_GL=egl PYOPENGL_PLATFORM=egl` on a GPU node. The login node has no GL; LIBERO estimation
without cameras runs there with `MUJOCO_GL=glx`.

### 12.2 Cluster (SLURM)
* **Nodes:** node1 has 4× A100, node2 has 2× H100.
* **Limits:** one GPU job per user per partition (`gpu-a100`, `gpu-h100`, `gpu`), 12 h maximum; GPU jobs
  need `--gres=gpu:1`; CPU jobs are capped at 10 minutes.
* **Packing:** many commands go into one job through `slurm/parallel.sbatch` (xargs -P), and two policy runs
  share one GPU (`slurm/train_pair.sbatch`).
* **Paths:** `/tmp` is node-local, so scripts submitted with `srun` live under `/export`.
* **Small GPU tasks** can run as an extra step inside a running job: `srun --jobid=<id> --overlap ...`.

### 12.3 Commands, in order
```bash
conda activate /export/home/kote/.conda/envs/svc && cd /export/home/kote/yash/BTP
pytest -q                                                                    # 13 tests
# --- estimator (per robot: vx300s/probe_vx300s, leap_right/probe_leap)
python scripts/collect_probe.py robot=vx300s task=probe_vx300s n_episodes=200
python scripts/calibrate_sigma.py robot=vx300s task=probe_vx300s n_episodes=50   # episodes 0-49
# tuning grid: one eval_estimator run per (T, θ) on episodes 50-99 into data/tuning/vx300s/T<T>_th<θ> (outputs/cmds/tune.txt)
python analysis/tuning_table.py data/tuning/vx300s --groups                      # pick T, θ
python scripts/eval_estimator.py robot=vx300s task=probe_vx300s estimator=vx300s episode_offset=100 n_episodes=100 est_dir=data/estimates/vx300s/test
python scripts/observability_map.py robot=leap_right task=probe_leap
python analysis/check_friction_id.py vx300s probe_vx300s 100 20
python analysis/error_vs_physics.py data/estimates/leap_right/test
# --- LIBERO (svc-libero env)
sbatch slurm/libero_pipeline.sbatch libero_object                                # replay -> sigma -> estimates
OUT=policy_datasets_v2 ARROW=0.15 sbatch slurm/libero_render.sbatch libero_object markers current_in_state ec2c binary svc_point svc_posterior oracle
sbatch -p gpu-a100 slurm/train_pair.sbatch libero_svc 3 4                        # sweep indices = condition*3 + seed
python -m svc.train sweep=libero_svc sweep_index=17 dry_run=true                 # print one run's command
# --- media and figures
sbatch ... outputs/cmds/showcase.sh                                              # HD videos + stills (GPU)
MUJOCO_GL=egl python analysis/render_condition_figure.py vx300s leap_right       # condition tiles (GPU)
python analysis/make_figures.py                                                  # all figures + numbers.json (CPU)
```

### 12.4 Where things are

| path | contents | size |
|---|---|---|
| `svc/` | the package (sim, estimator, observability, render, data adapters, LIBERO glue) | ~3.5k lines |
| `configs/` | robots, probe tasks, estimator settings per robot, overlay style, sweeps | |
| `scripts/`, `analysis/`, `slurm/` | entry points, tables/figures, job templates | |
| `data/probe/<robot>` | 200 probe episodes per robot (HDF5: servo signals, ground truth) | 0.7–1.0 GB |
| `data/estimates/<robot>/{train,trainval,test,…}` | estimator outputs + per-episode metrics | 2.0 GB |
| `data/libero_logs`, `data/libero_estimates` | LIBERO replays (500 Hz) and estimates (archived, see below) | 2.4 + 1.5 GB |
| `data/policy_datasets_v2` | main-sweep condition datasets | 49 GB |
| `data/policy_datasets` | G0 condition datasets (archived) | 14 GB |
| `data/policies/<sweep>/<task>__<cond>__s<seed>` | LIBERO run directories (config, logs, checkpoints) | |
| `data/showcase`, `figures/` | final media and figures | small |
| `outputs/slurm` | every job log (`train_<sweep>_<index>_<job>.log` has the success line) | |
| `outputs/checks` | consistency checks (train vs eval images, online estimator probe, render smoke test) | |

**Archive.** Finished, read-only data (34 GB) lives on the login node's local NVMe at
`/mnt/nvme/kote/yash/BTP_archive/data/`, behind symlinks at the old paths: `libero_datasets`, `libero_logs`,
`libero_estimates`, `libero_estimates_untuned`, `libero_tuning`, `tuning`, `policy_datasets` (G0) and
`policies/libero_main`. That disk is local to the login node, so SLURM jobs cannot see it. A job that needs one of
these folders (for example `slurm/libero_render.sbatch` reading `libero_logs`) must first copy it back. The
archive's `README.md` describes every folder and how to restore it; `outputs/cmds/archive_to_nvme.sh` did the move.

---

## 13. Limitations and next steps

* **Simulation only.** The servo model follows the datasheets, and randomisation covers friction, damping, mass,
  k_t and noise. Backlash, cable forces, thermal drift of k_t and real current-sensing bandwidth are not modelled.
  Stage 2 is the MERLIN VX300s + LEAP hardware.
* **Uncertainty calibration.** The 90% coverage is 0.7–0.8; scaling the overlay covariance on validation
  episodes is the next estimator step.
* **Weak contacts on stiff joints** (VX300s jaws, Panda hand) are detected late or missed; this is the
  physical observability limit, not a tuning issue.
* **Learned term:** it needs far more data (or a smaller model) before it is worth evaluating.
* **Policy results so far are one suite** (LIBERO-Object) and one architecture (BC-Transformer). ALOHA/LeRobot
  (ACT, Diffusion Policy) needs scripted demos of our own, because the public datasets cannot be replayed exactly.
* **Pending:** main sweep results and R; policy rollout videos from the saved checkpoints; LEAP-on-arm task;
  VX300s friction identification on hardware.
