# Part 2. The SVC system from 0 to 100: architecture, design decisions and the roads not taken

Part 1 explained the concepts. This part explains how they are assembled into SVC, in the order data flows. Each
stage has four parts: what it does, how it does it (equations and parameters), why it was chosen, and the
alternatives that were considered or rejected and why. Numbers are from the held-out splits unless stated
otherwise.

---

## 0. The one-paragraph version (learn this by heart)

The servos of low-cost robots already report their **current**, and current is **torque**.
1. A **momentum observer** removes the robot's own dynamics (gravity, inertia, Coriolis) and **online-identified
   friction** from that torque. What remains is the torque caused by contact.
2. For every candidate point on the gripper's or hand's surface, a **friction-cone fit** asks which physically
   possible push there would explain that remaining torque.
3. A **particle filter** per finger, jaw or palm tracks the answer over time: whether there is contact, where it
   is, how hard it is, and how sure the estimate is (including a Cramér–Rao bound on what is identifiable at all).
4. The estimate is used three ways:
   - **drawn into the camera image**, so an unmodified imitation policy can see touch (LIBERO-Object
     0.72 → 0.91);
   - as a **software force/torque sensor** (weight within 17–70 g, grip ±0.06 N);
   - as the **force channel of RL policies**, in place of an F/T sensor and tactile skin (weight sorting 0.43 vs
     0.17 blind).
5. A policy trained on the current-based image runs **unchanged** when given perfect contact (−0.003). It even
   beats a policy trained on perfect contact (+0.107). The contact image is therefore a sensor-agnostic
   interface.

Everything is in MuJoCo simulation, with a datasheet servo model, domain randomisation, and real-bus effects
measured one at a time.

---

## 1. Problem formulation

**Inputs**, available on any commodity servo bus, at about 200 Hz:
- joint positions `q`, quantised (4096 ticks per revolution);
- joint velocities `q̇`, quantised (0.229 rpm);
- motor currents `i`, quantised (2.69 mA), noisy, possibly biased and lagged.

Also available:
- the robot's own description: kinematics, nominal masses, nominal friction and torque constants (its
  URDF/MJCF);
- for the image use only, the camera pose and intrinsics.

**Outputs**, per contact group `g`, every step:
- `p_contact`: the probability that the group is touching something;
- `map_point`: the most likely contact point (world frame), plus its surface normal and index;
- `mean`, `cov`: the posterior mean and covariance of the location (particle cloud);
- `cov_crlb`: the Cramér–Rao bound at the MAP point;
- `force`: the estimated contact force (world frame);
- `gap`: the evidence statistic.

The groups are `left_jaw` / `right_jaw` / `palm` on the ViperX, `index` / `middle` / `ring` / `thumb` / `palm` on
the LEAP hand, and `left_finger` / `right_finger` / `hand` on the Panda.

**Constraints:**
- No extra sensors.
- No knowledge of the scene: the estimator never sees the objects. That is what "sensorless" means here.
- Real-time capable.
- Robot-agnostic: changing robots means changing a YAML file and a model file only.

**What is NOT claimed:**
- that we sense contacts no joint can feel;
- that our numbers come from hardware;
- that the estimator is novel in isolation. It belongs to the Contact Particle Filter family.

The contributions are:
- running this on commodity servo current, across embodiments;
- the identifiability analysis;
- the representation (the contact image) and the evidence about it;
- its use as a software F/T sensor and an RL observation.

---

## 2. Layer 0: the simulated world (`svc/sim`, `svc/robots`)

### 2.1 Robots
Models come from **MuJoCo Menagerie** (curated models of real robots):
- ViperX 300 s (`trossen_vx300s`);
- UR5e;
- LEAP hand (right);
- WidowX 250 s;
- the Franka Panda inside LIBERO, built by robosuite.

**Composites.** `svc/robots/compose.py` builds the UR5e + LEAP and ViperX + LEAP robots with MuJoCo's `MjSpec` API.
Each gets a mount plate (40 g) and a wrist camera (D405 class, 60 g).
- **Why compose rather than use a ready model:** no off-the-shelf model of an arm carrying a LEAP hand exists.
  `MjSpec` lets us attach bodies programmatically and keep the original assets.
- **ViperX + LEAP:**
  - the arm's joint torque limits are set to the Dynamixel **stall torques**, so the simulation can only hold
    what the real motors could;
  - the hand, camera and plate weigh about 0.85 kg, above the ViperX's rated 750 g, and it still carried every
    object in simulation.

**Robot description (`configs/robot/*.yaml` → `RobotSpec`):**
- `joints`: every sensed or coupled joint;
- `couplings`: mimic joints (the ViperX right jaw = −1 × left jaw);
- `groups`: which bodies form each contact group;
- `home` and `sample_ranges`;
- `current`: `k_t` per joint, current resolution, noise;
- `encoder`: resolutions;
- `surface_points`: 1500 per group (1200 for the LEAP hand).

**Why YAML + MJCF:** a new robot is a configuration change, not a code change. That is the "robot-agnostic" claim
made concrete.

### 2.2 The servo model (`svc/sim/current.py: ServoSensors`)
```
i = τ_motor / k_t_true + bias + noise,  quantised to the register resolution
q  = quantised (true q + encoder offset)
q̇ = quantised (true q̇ + noise)
```

- `τ_motor` is what the actuator actually produced. It includes any gravity compensation MuJoCo applies on the
  motor's behalf (`passive_gravcomp`), because on hardware the motor supplies it.
- `k_t_true` is randomised per episode (±10 %); the estimator uses the nominal value.
- **Realism options (`RealismConfig`, all off by default so old episodes reproduce bit for bit):**
  - current lag (first-order, e.g. 5 ms);
  - stale reads (2 %);
  - constant current bias (5 mA) and a random walk;
  - `k_t` drift per minute (heating);
  - encoder zero offsets (±0.5°);
  - load-dependent friction (the estimator benchmark only);
  - a gripper effort limit.

**Why model the servo explicitly:** the claim is about *commodity servo current*, which is noisy, quantised and
biased. Using MuJoCo's clean actuator force would overstate the result.

**Alternative not taken:** a full electrical motor model (inductance, PWM ripple, back-EMF). It adds parameters we
could not validate without hardware. The register-level model captures what the host actually reads.

### 2.3 Domain randomisation (`svc/sim/domain_rand.py`)
Per episode, the *true* simulated robot gets:

| Parameter | Range |
|---|---|
| joint damping | ×0.7–1.3 |
| friction loss | ×0.5–2.0 |
| armature | ×0.8–1.2 |
| link masses and inertias | ×0.9–1.1 |
| `k_t` | ×0.9–1.1 |
| noise scale | ×0.5–2 |

The **estimator keeps the nominal model**, exactly as it would on a real robot whose parameters are not known
precisely.

**Why:** this is the cheapest honest proxy for the model error a real robot has. Without it the observer residual
would be almost zero away from contact, and every number would be optimistic.

### 2.4 Ground truth (`svc/sim/ground_truth.py`)
- From MuJoCo's contact list: every robot-vs-world contact gives its position, its normal (out of the robot), and
  the force on the robot.
- **Robot self-contacts are skipped.**
- Per group: an `active` flag, a force-weighted centroid, the total force and the normal.
- The true external torque is `τ_ext = Σ Jpᵀ f + Jrᵀ t`.

Ground truth is used only for scoring, for the oracle conditions, and for supervision of the switched-off learned
term. The estimator never sees it.

### 2.5 The probe benchmark (`svc/sim/probe.py`)
**Why a custom benchmark:** no public dataset has servo-level current together with ground-truth contacts on the
fingers of a low-cost arm.

**What it does:** each episode picks up to 3 targets.
- A target is a contact group, weighted uniformly, with the palm at half weight.
- Then a random pose of the joints upstream of it.
- Then a random surface point on that group.
- Then an **obstacle (box, sphere or cylinder) is placed so its surface passes exactly through that point**,
  facing it.

The robot then approaches 3 cm, presses 4–15 mm, holds, slides up to 12 mm, and retracts. Trajectories are
min-jerk. A contact-free period at the start provides negatives and calibration data.

**Why place obstacles after choosing the point:**
- every target is reachable;
- contact locations cover the whole surface uniformly, including hard-to-reach spots;
- random scenes would mostly test easy fingertip contacts.

**Scenarios:**
- `press`: quasi-static, the default;
- `impact`: hitting the obstacle at speed, measuring latency;
- `push`: an external force pushes random surface points while the arm holds or moves, 20 % of them outside the
  friction cone (pulls and shear). These test the method's assumptions.

**Rates:** physics 500 Hz (2 ms), proprioception 200 Hz, camera 10 Hz.

**Splits** (fixed before any tuning; the same idea for every robot):

| Episodes | Use |
|---|---|
| 0–49 | noise calibration |
| 50–99 | tuning (threshold, temperature), rule: best F1 with false alarms ≤ 5 % |
| 100–199 | held-out test; every reported number comes from here |

**Alternative not taken:** random clutter scenes. These are realistic but biased toward easy contacts, and give
no control over coverage. We use LIBERO for realistic, task-driven contacts instead.

---

## 3. Layer 1: the estimator (`svc/estimator`), stage by stage

`SVCEstimator.step(q, q̇, i)` is a pure function of the streams plus the nominal model. The same code runs:
- offline on logs (`svc/estimator/offline.py`);
- online inside LIBERO (`svc/data/libero_online.py`);
- inside every RL environment (`svc/rl/grasp_env.py`).

### 3.1 Stage A: nominal dynamics (`NominalDynamics`)
- **What:** at every step, from the measured `(q, q̇)`, compute `M(q)`, the bias `C q̇ + g`, passive forces, nominal
  joint friction, and Jacobians of any surface point.
- **How:** a private MuJoCo model of the **robot alone**:
  - built from the robot file, never from the scene;
  - with contacts disabled;
  - `mj_fwdPosition` and `mj_fwdVelocity` fill the terms, `mj_fullM` gives `M`;
  - everything is projected into the reduced coordinates with the coupling matrix `A`: `M_red = Aᵀ M A`.
- **Why MuJoCo for the estimator's model:** it uses the same kinematic description as the simulation, but with
  nominal parameters. That rules out implementation mismatch while keeping parameter mismatch through domain
  randomisation. On hardware you would load the same MJCF or URDF.
- **Alternative:** Pinocchio or RBDL (dedicated rigid-body libraries). They are faster for pure dynamics, but would
  add a second model format to keep consistent.

### 3.2 Stage B: the momentum observer (`MomentumObserver`)
```
τ_known = k_t · i + τ_passive − τ_friction_nominal + friction_correction
r       = K (M q̇ − p₀ − ∫(τ_known + Ṁ q̇ − (C q̇ + g) + r) dt),  K = 40 /s
out     = low-pass(r, 25 ms)
```

- **Why this observer:** no acceleration, one gain, a first-order response to contact, and decades of use in
  collision detection (Haddadin 2017).
- **Why K = 40:** a 25 ms time constant is fast compared with contact events (a press lasts hundreds of ms), and
  slow enough to average current noise. Impact latency was measured at 12 ms median; a slow press takes 32 ms.
- **Why the extra 25 ms output filter:** encoder velocity noise enters `r` through `K·M·q̇`. The output filter cut
  the Panda residual floor from 4 N·m to 1 N·m.
- **Alternatives:**
  - a higher-order observer, or a Kalman filter on an augmented state: more tuning, little gain;
  - inverse dynamics with filtered `q̈`: noisier;
  - a learned torque model (FACTR 2 style): needs training data per robot and may not extrapolate.

### 3.3 Stage C: online friction identification (`FrictionID`)
- **What:** per joint, fit the friction *error* `d = −Δf_c tanh(q̇/ε) − Δb q̇` by recursive least squares, then add
  the fitted correction to `τ_known`.
- **Subtle points:**
  - **A second, uncorrected observer** (`raw_observer`) provides the fitting target. Otherwise the correction
    would feed back into its own target.
  - The observer residual is a K-low-passed version of the disturbance, so **the regressor is low-passed with the
    same K** before fitting. That matches the dynamics of target and regressor.
  - **Only contact-free steps** are used. "Free" means no group currently believes P > 0.2; for calibration it
    comes from ground truth.
  - **Not in the stiction band** (|q̇| < 2ε), where friction is unidentifiable.
  - **Not within 5 mrad of a joint limit.** The limit's constraint torque is not in the model and would be
    learned as friction; the ViperX gripper spends 7 % of its free motion against a stop.
  - The gripper joint is excluded on the ViperX (too little free motion; identification raised its σ).
  - The forgetting factor 0.9995 gives about 10 s of memory.
- **Why:** friction error is the largest residual term in geared servos (0.9 N·m on the ViperX elbow) and changes
  with temperature and wear, so a one-off calibration would go stale.
- **Alternatives:**
  - offline identification with excitation trajectories: accurate, but needs a calibration routine and goes
    stale;
  - Stribeck or LuGre models: nonlinear, fragile online;
  - learned friction: needs data.

### 3.4 Stage D: noise calibration (`calibrate_sigma_split`)
- **What:** per joint, `σ_move` and `σ_still` from contact-free residuals.
  - `σ = std + |mean|`, a conservative choice that also covers bias.
  - A floor of 1e-3.
  - Joints count as still for |q̇| < ε and moving for |q̇| > 2ε.
- **At run time:** `σ = w·σ_move + (1−w)·σ_still` with `w = tanh(|q̇|/2ε)`.
- **Why two σ:** a stationary joint has unidentifiable stiction torque anywhere in ±f_s, so its residual is
  larger and less trustworthy.
- **Why it matters:** σ weights each joint in the likelihood. A noisy shoulder joint must count for less than a
  clean wrist joint.

### 3.5 Stage E: candidate points (`SurfaceSet`, `svc/robots/surface.py`)
- **What:** per group, 1500 area-uniform samples of the *collision* surface.
  - Primitives (box, sphere, capsule, cylinder, ellipsoid) are converted to meshes; mesh geoms use their
    **convex hull**, because that is what MuJoCo collides with.
  - Each sample stores its owning body, its position and outward normal in the body frame, a kNN graph, and a
    **farthest-point anchor** subset (each sample's nearest anchor is recorded).
- **Why samples instead of the continuous mesh:**
  - particles can be indices;
  - the motion model is a graph hop, so there is no re-projection geometry;
  - Jacobians of all candidates are computed in one batched expression.
- **Why the convex hull:** contacts cannot land anywhere else in MuJoCo. On hardware you would use the real mesh;
  the method does not depend on convexity.

### 3.6 Stage F: the friction-cone likelihood (`fit_cone_forces`)
For each candidate point `x` with normal `n`:

```
e(x) = min over λ ≥ 0 of ‖ diag(1/σ) (r − Jp(x)ᵀ D(n) λ) ‖²
D(n) = 6 edges of the cone with μ = 0.6 (forces pushing into the robot)
```

This is solved for all candidates at once by FISTA (80 iterations, step 1/L with L = the largest eigenvalue of
the m × m normal matrix). It returns the error, the best force `f = Dλ`, and the torque it explains
`τ = Jpᵀ f`.

- **Why the friction cone and not just least squares on f:**
  - Unconstrained least squares can always fit *some* 3-D force at almost any point, including pulling forces
    that the world cannot exert.
  - The cone removes those, which sharpens localisation and gives a physically meaningful force.
- **Why 6 edges and μ = 0.6:** the usual trade-off between accuracy and cost; μ = 0.6 is a typical rubber or
  plastic value. The push scenario deliberately violates the cone with pulls (20 % of pushes) to measure the
  effect. External pulls raised palm false alarms to 9.3 %: a documented limitation.
- **Why FISTA:** see Part 1 §6.3. It is vectorised over hundreds of small QPs per step.
- **Alternatives:**
  - exact NNLS per point: too slow in Python;
  - a smooth cone (SOCP): needs a conic solver;
  - point-force least squares without constraints: worse physics.

### 3.7 Stage G: detection (the evidence gap and the Hill curve)
```
gap = ‖r_g/σ‖² − min over candidates of e(x)
P_inst = gᵏ / (gᵏ + θᵏ),  k = max(θ/s, 4)
P = 0.5·P + 0.5·P_inst
```

- θ = 16 (ViperX), 64 (Panda); scale `s` = 4.
- **Candidates for detection = particles + fixed anchors.** The anchors make the detection decision independent of
  where the particles happen to be, so a contact on a part of the surface with no particles is still detected.
- **Why a gap (GLRT) and not a raw residual-norm threshold:** a residual norm says "something is unexplained". The
  gap says "a *physically valid push on this group* explains it". It rejects residuals from model error that no
  contact on the group could produce, and it decides *which* group.
- **Why the Hill curve:** it gives zero probability at zero evidence, which removed the ghost blobs (Part 1 §6.5).
- **Tuning rule:** best F1 with false alarms ≤ 5 % on the tuning split. The unconstrained rule picked 27 % false
  alarms. This is a deliberate operating-point choice: a false alarm in an overlay is worse than a slightly late
  detection.

### 3.8 Stage H: several groups at once (Gibbs-style sweep)
The groups are ordered by how well each explains the full residual alone. Then, two sweeps: group g is fitted to
`r − Σ (explained torque of the other groups that are currently "on")`.
- **Why:** the two jaws squeezing an object produce two simultaneous contacts. Fitting each group to the full
  residual double-counts.
- **Alternative:** a joint fit over pairs or triples of points. That is combinatorial; with 3 groups × 400
  candidates it is too expensive per step.

### 3.9 Stage I: the particle filter update (`_update_group`)
1. If `P_inst < 0.5`: **reset the filter**. There is no evidence, so forget, and a new contact is found from
   scratch.
2. **Anchor re-seed:** if an anchor beats every particle by more than 2 × scale, move a quarter of the particles
   there. This means fast recovery when the contact jumps, for example from a finger pad to its side.
3. **Weights:** `log w += −e(x)/(2T)`. `T` (temperature) = 1 on the ViperX, 10 on the Panda, where model error is
   larger. Resample systematically when ESS < 0.5 N.
4. **Outputs:**
   - `mean`, `cov`: weighted moments of the particle positions (world);
   - `map_point`: argmax of `loglik + log w`;
   - `force`: that point's cone-fit force;
   - `cov_crlb`: the CRLB at the MAP point, from its sensitivity `G` and the current σ.
- **Prediction step (every step):** 2 graph hops with probability 0.5 each, plus 2 % fresh uniform particles.
- **Why reset on no evidence:** a filter that keeps its old cloud after a release would place the next contact
  near the old one.

### 3.10 Stage J (optional, off by default): camera fusion (`svc/vision/free_space.py`)
A depth camera (ray-cast in simulation, 2 mm noise) labels each surface sample:
- **"free"**: the camera sees empty space just outside the surface. Prior ε = 1e-4.
- **"supported"**: an observed object surface is right next to it. Bonus weight.
- unknown.

The prior enters as a penalty on the cone-fit error: `e'(x) = e(x) − 2T log p(x)`.

**Results:**
- **Location error falls 35–43 %** on every robot: ViperX 20.1 → 13.1 mm, LEAP 19.1 → 11.5 mm, Panda
  31.7 → 18.2 mm.
- Ruling out free space alone does almost nothing, because cameras see only 12–44 % of the space around the
  gripper.
- **"Tip, not create":** letting the camera into *detection* made the unobservable LEAP palm "detected" 40 % of
  the time. So the camera may only raise the evidence gap where current alone already reaches 0.5 × the
  threshold.

**Why it is not in the LIBERO pipeline:** it needs depth and scene geometry, and the policy already sees the
camera image. The fusion numbers are upper bounds (exact obstacle geometry, no occlusion of the depth).

### 3.11 Stage K: identifiability maps (`svc/observability`)
These are not part of the online estimate, but they define what is possible.
- **What:** for every surface sample, the CRLB on location for a 5 N normal press, optionally over several poses
  (motion).
- **Findings:**
  - distal links (4 joints upstream): 12–18 mm;
  - proximal: 21–33 mm;
  - the fixed LEAP palm is unobservable (rank deficient);
  - motion helps (ViperX jaws 34 → 25 mm, LEAP thumb 31 → 17 mm);
  - active probing (choosing poses to maximise information) gave only 0–16 % over random poses, so it was
    dropped.
- **Why compute this:** it separates *method failure* from *physics limits*. Palm and upper-arm misses are the
  physics, not a bug.

---

## 4. Layer 2: rendering the estimate into images (`svc/render`)

### 4.1 The camera
`mujoco_camera` builds an OpenCV-convention pinhole camera from the MuJoCo camera's fovy and current pose. LIBERO
renders images upside down, so we draw on the flipped view and flip back. **This exact detail broke the first
overlays.**

### 4.2 The eight policy-input conditions (`svc/render/conditions.py`)

| Condition | What the policy gets | Purpose |
|---|---|---|
| `plain` | the original images | baseline |
| `markers` | a dot at each group's link origin, always | controls for "any visual cue on the gripper" |
| `current_in_state` | raw current + observer residual appended to the state vector | the non-visual way to give the signal |
| `ec2c` | command-vs-execution mismatch in the state (for the OSC Panda) | another non-visual proxy |
| `binary` | the dot filled when P > 0.5 | contact yes/no, no location |
| **`svc_point`** | a fixed-size Gaussian blob (6 px) at the MAP point, opacity = 0.85·P, plus a force arrow | **the main method** |
| `svc_posterior` | a blob with the full uncertainty (particle cov + CRLB cov) | does showing uncertainty help? |
| `oracle` | the same drawing at the true contact, opacity 1 | the "perfect sensor" reference |

**Why these controls:** each isolates one confound. markers isolates the cue, binary the location,
current_in_state the visual channel. The result: only drawing the *location* in the image helped.

### 4.3 The drawing
- **Blob:** a Gaussian alpha mask that fades to exactly 0 on the 2σ ellipse.
- **Arrow:** 1 cm per newton in the world, capped at 8 cm, and in the v2 style also capped at 15 % of the image
  width.
  - The cap was added because in the 128-px wrist camera, centimetres from the fingers, an 8 cm arrow spanned
    half the image.
  - All current results use the v2 style; the dataset and the live environment must match
    (`SVC_ARROW_MAX_FRAC`).
- **Colours:** one per group (red, blue, green, ...). They are categorical, which tells the policy which finger is
  in contact.

**Alternatives considered:**
- heat maps over the whole surface;
- separate "tactile image" channels (Visible Touch style);
- text tokens for a VLA.

We chose the smallest change that leaves the policy architecture untouched: same image size, same channels.

---

## 5. Layer 3: the imitation-learning pipeline (LIBERO)

### 5.1 Offline: turning 500 human demos into 8 datasets (`svc/data/libero_replay.py`)
1. **`log`:** replay every official demo by its recorded actions from its initial state, inside LIBERO's
   robosuite.
   - A logger hooks `sim.step` (`RobosuiteLogger`) to record servo-style `q, q̇, current`, ground-truth contacts
     and external torque at *every physics step*, independent of the policy rate. That is what a real servo bus
     would deliver.
   - Each log records whether the replay still succeeds and its position error.
   - **Failed or diverged replays are excluded from every condition alike:** 458 of 500 are usable.
2. **`calib`:** the per-joint σ_move and σ_still from contact-free steps of the first 3 demos of every task.
   Contact-free is known from the ground-truth `τ_ext = 0`; the first second is skipped.
3. **`estimate`:** run the estimator on every log (residual every physics step, localisation once per policy
   step).
4. **`render`:** write one copy of each demo HDF5 file per condition, with *only* the images (or the state)
   changed. The actions, states and everything else are bit-identical.

**Tuning:** threshold and temperature on demos 3–12; scores on demos 13–49.

**Why re-render the official demos instead of collecting new ones:**
- the 50 human demos per task are the benchmark;
- re-rendering keeps them;
- any success difference is therefore due to the overlay alone.

### 5.2 Training (`svc/train.py` → `svc/libero_train.py` → LIBERO's own `main.py`)
- A sweep YAML defines tasks × conditions × seeds. `sweep_index` picks one cell (SLURM arrays).
- `backend_command` builds LIBERO's own trainer command, unchanged: multitask BC-Transformer, 50 epochs,
  checkpoints every 10, 20 evaluation episodes per task.
- `svc/libero_train.py` patches **two** things and nothing else:
  1. LIBERO's evaluation environment is replaced by `SVCRenderEnv`, so evaluation rollouts see the condition drawn
     **live** by the online estimator;
  2. state conditions append `svc_state` to the low-dimensional inputs.

  A third, technical patch makes the robomimic dataset picklable for spawned DataLoader workers.
- **Why live evaluation matters:** a policy trained on overlays must be evaluated with overlays computed online,
  from the current the robot draws *under that policy*. Replaying training-time estimates would be cheating.
  `SVCRenderEnv` logs every physics step, runs the estimator exactly as offline, and draws before returning the
  observation.

### 5.3 Results recap (5 seeds, 200 rollouts each)

| Condition | Success |
|---|---|
| plain | 0.719 |
| markers | 0.717 |
| current in state | 0.670 |
| ec2c | 0.745 |
| binary | 0.719 |
| **svc_point** | **0.914** (sd 0.025; p = 0.014 vs plain) |
| svc_posterior | 0.819 |
| oracle | 0.804 (sd 0.094) |

The G0 gate (3 seeds, an earlier separate run): oracle 0.887 vs plain 0.727, Welch p = 0.036.

### 5.4 The cross-sensor experiment (D1, `svc/cross_eval.py`)
Take the trained weights, change only `SVC_CONDITION` at evaluation, and evaluate again.

| Trained on | Tested with | Mean of 5 seeds |
|---|---|---|
| current (svc_point) | current | 0.914 |
| current | perfect | 0.911 (−0.003, CI −0.034 to +0.031) |
| current | none (3 seeds) | 0.333 |
| perfect | perfect | 0.804 |
| perfect | current | 0.721 (−0.083, CI −0.157 to −0.023) |
| perfect | none (3 seeds) | 0.313 |

On perfect contact, current-trained minus perfect-trained = **+0.107 [+0.022, +0.195]**.

**Safety:** LIBERO prints "cannot load pretrained model" and then silently evaluates an untrained policy.
`cross_eval` streams the output and aborts on that line.

### 5.5 The noise-matched experiment (`svc/data/noise_matched.py`, `svc/train_xsensor.py`)
**Idea:** train on perfect contact drawn through a fitted statistical model of the estimator's errors.
- confidence quantiles per force tercile;
- AR(1) persistence (ρ 0.85–0.96);
- robust location offsets;
- force log-ratio and direction noise.

Then deploy on current.
- **Check:** the model matches F1, recall, false alarms and location error on held-out demos.
- **Result, 5 seeds:**
  - the source-swap drop is gone: +0.002 [−0.033, +0.040] (plain perfect training: −0.083);
  - the level stays at the perfect-trained one: 0.80 vs 0.914 for training on current, −0.115 [−0.254, +0.003];
  - seed spread sd 0.16 (current-trained 0.025).
- **Diagnosis:**
  - not coverage: its overlay covers 0.93 % of wrist pixels, current's 0.85 %, perfect's 3.10 %;
  - timing differs: it switches contact on and off 1.8× as often as the real estimator; its misses are scattered,
    the real ones come in runs.
- **Reading:** error statistics explain the swap drop, not the level. Train on the estimator's real output, which
  simulation always has.

Full table: roadmap §7.3.

---

## 6. Layer 4: the software force/torque sensor (`svc/estimator/wrench.py`, `svc/sim/pick_place.py`)

- **Wrench at the grasp point:** `W = (J Jᵀ + λI)⁻¹ J r_arm`. The arm's observer residual is mapped through the
  6 × 6 site Jacobian.
- **Grip:**
  - gripper: the gripper residual / 2 per jaw;
  - LEAP: each finger's 4 residuals through that finger's own 3 × 4 Jacobian, damped.
- **Weighing a held object** needs two tricks:
  - **Dither:** a small oscillation during the carry. Stiction otherwise carries up to +390 g of error, because
    the joints are static and friction can be anywhere in its band.
  - **Tare in the carry pose:** the empty-hand reading in the same pose is subtracted. The UR5e was off by
    ±200 g without it, because pose-dependent model error looks like weight.
- **Results:**
  - ViperX gripper, 5 objects of 30–500 g: weight within 17–38 g per episode, grip ±0.06 N per jaw, jaw detection
    F1 0.98–0.995;
  - LEAP on the UR5e and on the ViperX: 40 of 40 placed, weight within 26–70 g and 20–43 g.
- **LEAP grasping detail:** a top-down pinch failed, because the 10 cm fingers reach the table first. So the hand
  grasps from the side with a power grasp, with objects on stands.

---

## 7. Layer 5: reinforcement learning without F/T or tactile sensors (`svc/rl`)

### 7.1 The question
Can a policy that feels force *through motor current* do as well as one with an ideal wrist F/T sensor and
tactile skin, and better than one with no force?

### 7.2 The environment (`GraspEnv`, gymnasium)
- **Robots:** ViperX + gripper, UR5e + LEAP, ViperX + LEAP.
- **Rates:** physics 2 ms, proprioception and observer 200 Hz, control 20 Hz.
- **Controller:** end-effector targets → damped-least-squares IK → joint position servos with gravity
  feed-forward.
- **Residual control** (all robots in the final runs): a scripted pick-and-place plan carries the arm.
  - `a[3]` sets the progress along it (at least 0.3 steps per step);
  - `a[0:3]` a bounded offset (±7 cm, at most 4 mm change per step);
  - `a[4]` the grip *rate*. "Doing nothing" keeps the grip.
- **What makes force necessary (redesign after matrix v1):**
  - unknown mass ×0.6–1.6 and friction 0.5–1.0;
  - **fragile objects**: they break if the smoothed grip exceeds k × the gentlest scripted grip that holds them;
    k ~ U(1.5, 3) for the gripper, U(2, 4) for the hand, unknown to the policy;
  - **in-hand occlusion**: the camera loses the object within 7 cm of the hand;
  - **uncertain tray height**: ±5 cm, camera error 3 cm, larger than the 2 cm drop limit, so touchdown must be
    felt;
  - unseen object width ±8 % for the hands.
- **Outcomes:** placed, crushed, dropped, lost, timeout, unstable (a MuJoCo NaN reset), plus wrong_bin for weight
  sorting.

### 7.3 Observation sets (identical layouts where possible)

| Set | Force channel |
|---|---|
| `blind` | none. It has q, 0.2·q̇, the end-effector pose, the plan progress or yaw, the grip command, the camera's (noisy, occluded) object position, relative position, size, tray estimate, time, and a visibility flag |
| `svc` | blind + the software F/T wrench (/5 N, /0.5 N·m) + grip(s) + m̂, onset, P(contact), σ_F |
| `svc_basic` | without the five improvements |
| `oracle` | true wrench + true grip forces (ideal F/T + ideal tactile) |
| `oracle_plus` | oracle + true mass, true onset, a true contact flag. The fair upper bound, added after the plain oracle turned out to lack a mass feature |
| `current` | raw `k_t · i` of every joint |
| `cat` | Current-as-Touch-style: raw current + joint positions over the last 10 control steps |
| `svc_h10` | the svc channel over the last 10 steps |

### 7.4 The five channel improvements (`svc/rl/svc_channel.py`)
1. **Payload compensation:** m̂ from the vertical force while held and lifted; report `W − m̂g` and m̂.
2. **Pose-dependent bias fit:** RLS on Fourier features of the arm joints, fitted on contact-free steps before
   the first grasp, then subtracted.
3. **Fast onset:** the unfiltered observer high-passed against a 0.2 s average; the upward part, peak per control
   period.
4. **Grip calibration:** tested, off, because it made the grip error worse.
5. **Confidence:** P(contact) from the residual's chi-square, and σ_F propagated through the Jacobian.

**Measured improvements (basic → improved), scripted replays with identical physics:**

| Robot | Wrench error | Payload error |
|---|---|---|
| ViperX | 1.65 → 0.58 N | 38 → 13 % |
| UR5e | 5.6 → 3.5 N | 39 → 15 % |
| ViperX + LEAP | 4.4 → 1.8 N | 32 → 23 % |

### 7.5 Training and evaluation protocol
- PPO (stable-baselines3), 16 envs, settings in Part 1 §8.5.
- 15 M (gripper) or 12 M (hands) steps, checkpoints every 1 M, stop cleanly before the 12 h SLURM limit, resume.
- **Evaluation:** 150 *full-task* episodes plus 150 *handed-over* episodes, fixed seeds 10000–10149,
  deterministic actions.
  - **Lesson from block A v1:** training success shares measured only the post-grasp part. Always report the
    full task.
- **Force masking (`ablate_force.py`):** re-run the same 150 episodes with the force features set to their
  training mean (0 after VecNormalize), then a McNemar test.
- **Out-of-range mass (`eval_ood_mass.py`):** lighter-than-trained lights, heavier-than-trained heavies, and a
  narrower gap.

### 7.6 Results recap
**Grasp and place:**
- Gripper: no force needed. Placed blind 0.56, svc 0.57, oracle 0.49, current 0.57. Its servo gives 2–4 N
  whatever the command.
- UR5e hand: blind 0 of 3 seeds. 4 of 11 force-channel seeds learn, and all collapse when force is masked
  (0.37–0.59 → ≤ 0.16).
- Improved svc fails on the UR5e (bias fit diverges).

**Weight sorting (ViperX, 3 seeds), placed on the right tray:**

| Set | Placed | Tray accuracy when put down |
|---|---|---|
| svc | 0.43 | 0.89–0.99 |
| oracle + mass | 0.43 | 0.93–0.99 |
| svc_h10 | 0.34 | 0.96–0.98 |
| blind | 0.17 | 0.31–0.66 |
| oracle without mass | 0.08 | 0.30–0.37 |
| CaT style | 0.08 (2 of 3 seeds time out) | 0.50 |
| raw current | 0.07 | — |

- On out-of-range masses svc keeps tray accuracy 0.94–1.00.
- The hands have not learned weight sorting.

---

## 8. Layer 6: infrastructure (why the engineering looks the way it does)

- **Environments:** separate conda environments, because LIBERO pins an old robosuite (1.4) and MuJoCo 3.2.7:
  - `svc`: main;
  - `svc-libero`;
  - `svc-lerobot`;
  - `mesa-gl`: CPU rendering.

  `_full_mass` handles the `mj_fullM` signature change between MuJoCo versions.
- **SLURM cluster:**
  - one GPU job per partition per user, so work is packed into jobs that run several runs side by side;
  - jobs are capped at 64 CPUs, half a node, to avoid disturbing other users (a 128-CPU request once waited 8 h);
  - dependency chains queue the next batch;
  - each process runs with `OMP_NUM_THREADS=1`: `common.sh` gives every process all CPUs, which caused a 10×
    slowdown with load 260.
- **Reproducibility:**
  - every run directory has its config, git hash, logs, checkpoints and evaluation JSON;
  - tables are generated from logs keyed by seed, never typed by hand;
  - every variant is logged, including failures (pilots 1–11, block A v1).
- **Storage:** finished data was moved to the login node's local NVMe when the shared disk reached 89 %. Compute
  nodes cannot see that disk, which is why `data/xeval_stage/` exists.

---

## 9. Design decisions at a glance (the "why not X?" table)

| Decision | We chose | Instead of | Because |
|---|---|---|---|
| Force sensing | servo current | F/T sensor, tactile skin | free, already on the bus, works on low-cost robots |
| External torque | momentum observer | inverse dynamics, learned model | no q̈, one gain, transferable |
| Friction | online RLS, Coulomb + viscous | offline ID, LuGre | adapts to wear and heat, linear in its parameters |
| Location likelihood | friction-cone NNLS | unconstrained LS, learned | rejects pulls, physical force |
| QP solver | batched FISTA | per-point NNLS / OSQP | hundreds of QPs per step in numpy |
| Posterior | particle filter on surface samples | Kalman filter, grid | multimodal on a curved surface; focuses compute |
| Detection | GLRT gap + Hill curve | residual-norm threshold, logistic | group-specific evidence; 0 at 0 evidence |
| Multi-contact | Gibbs-style sweeps | joint combinatorial fit | tractable |
| Uncertainty | particles + CRLB | particles only | never below the physical limit |
| Learned term | off | on | a clean split showed no gain |
| Interface to policies | drawn overlay | state vector, tactile channels | spatially aligned; no architecture change (0.91 vs 0.67 in state) |
| Imitation policy | LIBERO BC-T unchanged | custom policy | removes "tuned for the overlay" doubt |
| RL algorithm | PPO | SAC | parallel, robust; SAC implemented as a check |
| RL control | residual on a scripted path | free Cartesian | free control: 0 of 15 learned |
| Reward | potential-based shaping + outcomes | dense distance | does not change the optimum; avoids hovering |
| Statistics | paired hierarchical bootstrap, Welch, McNemar | single runs, unpaired tests | seed variance is large |

Continue with Part 3: `03_code_walkthrough.md`.
