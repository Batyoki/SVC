# SVC — simulation roadmap and brainstorm (2026-10-30)

What else can be simulated, stressed and tested, with emphasis on the Interbotix / Trossen family.
Every item names what it would show, where it plugs into the code, and its cost on our cluster
(CPU jobs ≤ 10 min, packed with `slurm/parallel.sbatch`; one GPU job per partition, and all three
GPU partitions are busy with the main sweep until roughly 2026-11-01).

Tags: **[CPU]** runs now on probe episodes · **[GPU]** needs rendering or policy training · ★ = highest value per effort.

---

## 0. Where the gaps are today

| what exists | what is missing |
|---|---|
| VX300s probes: quasi-static press → hold → slide on a *fixed* box/sphere/cylinder, one contact at a time, end effector only | impacts, contacts while moving fast, contacts on the forearm/upper arm, two contacts at once, grasped objects, tools, soft objects, varied friction |
| Sensor model: `i = τ_m/k_t + noise`, quantised, ideal timing (`svc/sim/current.py`) | current-loop lag, bus latency/jitter/dropped reads, current offset, temperature drift of k_t, backlash, load-dependent gear friction |
| DR: damping, Coulomb, armature, mass, k_t, noise (`svc/sim/domain_rand.py`) | out-of-range stress tests, unknown payload, joint zero offsets, base tilt |
| Metrics: F1, false alarms, location error, CRLB | time to detect, force magnitude/direction error, calibration of the drawn covariance per robot |
| Policies: LIBERO-Object (Panda) only | **no Interbotix policy task at all** — the `aloha_main` sweep config exists but has no data |

The biggest single gap: SVC is *motivated* by the Interbotix arm (Dynamixel current is the only force
sense it has) but the policy evidence is on a Panda. Section 3 fixes that.

---

## 1. Sensing realism — the Dynamixel sim-to-real gap [CPU]

All of these are a few lines in `ServoSensors.read` / `apply_dr`, switched on per config, and evaluated
with the existing `scripts/eval_estimator.py` on the test split (episodes 100–199).

| # | effect | model | why it matters |
|---|---|---|---|
| 1.1 ★ | **Current-loop / register filtering** | first-order lag τ_i ∈ [2, 10] ms on reported current | real XM servos report a filtered value; delays the observer, inflates σ during motion |
| 1.2 ★ | **Bus timing** | U2D2 sync-read at 100–200 Hz with ±2 ms jitter and 1–2 % dropped packets (hold last value) | the real Interbotix SDK loop is not a clean 200 Hz; tests observer robustness |
| 1.3 | Current offset / bias | constant per-joint offset ~ N(0, 5 mA) + slow random walk | Hall-sensor offset; masquerades as a constant external torque |
| 1.4 | Temperature drift | k_t falls ~0.3 %/°C; heat from I²R over the episode | long sessions: estimator slowly mis-scales force |
| 1.5 ★ | **Load-dependent gear friction** | Coulomb term ∝ (1 + η·|τ_load|) | Dynamixel gearboxes; the one effect our RLS friction model cannot absorb — honest stress test |
| 1.6 | Backlash | dead band 0.1–0.3° between motor and link | shows up at direction reversals; spurious residual spikes |
| 1.7 | Stribeck | velocity-dependent friction near zero speed | stiction band behaviour; tests the split σ |
| 1.8 | Joint zero offsets | ±0.5° per joint | wrong Jacobian → location bias; tests CRLB honesty |
| 1.9 | **PWM / current-based-position mode for the gripper** | saturate gripper effort at the Interbotix default PWM limit | the real gripper runs in PWM mode, so it saturates when it squeezes |

**Deliverable:** a "robustness ladder" figure. Each effect is switched on one at a time and then all
together. For each step, plot ΔF1 and Δ location error per group. This shows which real-world effects
matter and which the estimator already absorbs.

---

## 2. New contact situations [CPU unless noted]

Implemented as new phase types in `svc/sim/probe.py` (the planner/trajectory split makes this clean) or as
a separate episode generator sharing `run_probe_episode`'s logging loop.

| # | situation | how | what it shows |
|---|---|---|---|
| 2.1 ★ | **Impacts / collisions at speed** | obstacle placed on the free-motion path; approach at 0.2–0.8 m/s, no slow-down | safety use case; time-to-detect vs a fixed-threshold momentum observer baseline |
| 2.2 ★ | **Whole-arm contact** | new groups `forearm`, `upper_arm` in `configs/robot/vx300s.yaml`; obstacles placed on links, not just the gripper | the method is not gripper-specific; observability map over the whole arm |
| 2.3 ★ | **Human push** | `data.xfrc_applied` on a random link point (no geometry), smooth force profile 2–15 N | clean ground truth, arbitrary directions, includes pulls (forces outside the cone → tests the cone prior) |
| 2.4 | Two simultaneous contacts | press jaw and forearm at the same time | multi-contact Gibbs; how often both are recovered |
| 2.5 ★ | **Grasp + payload** | free object between the jaws, lift it | the payload weight is a real contact on both jaws; tests that the overlay shows a grasp, not a ghost on the palm |
| 2.6 ★ | **Contact through a held tool** | grasp a stick, poke a surface with its tip | the contact is on the tool, not the robot; the extended surface shows the method's limits; needs the tool added to the surface graph |
| 2.7 | Long sliding / wiping | 5–15 cm tangential drag at constant normal force | particle filter tracks a moving contact; friction-cone edge cases |
| 2.8 | Soft / compliant objects | MuJoCo `solref`/`solimp` from stiff to foam-like | slow force build-up → detection latency; deep penetration |
| 2.9 | Friction sweep | obstacle μ ∈ [0.1, 1.5] vs the estimator's fixed μ = 0.6 | model mismatch of the cone; when does a wrong μ hurt |
| 2.10 | Edges and corners | target surface points restricted to jaw edges and fingertips | the hardest places to localise; separates surface-graph resolution from observability |
| 2.11 | Table contact while placing | press a held object onto the floor | the most common real contact in manipulation |
| 2.12 | Contact under occlusion [GPU] | camera positioned so the contact is hidden behind the object | the overlay draws what the camera cannot see; motivates SVC for policies |

**Interbotix-specific: left jaw vs right jaw.** One Dynamixel drives both jaws through a rack
(`couplings: right_finger: ratio -1`). A squeeze on either jaw gives exactly the same gripper current, so
only the arm joints can tell the two jaws apart. That is why the VX300s jaw F1 (0.69 / 0.62) is the
weakest number in the project.
- **2.13 ★:** measure the left/right confusion matrix.
- Show with the Fisher analysis (`svc/observability/fisher.py`) that it is structurally unobservable
  whenever the push is along the gripper axis.
- Test two fixes: (a) a *symmetric* posterior that draws both jaws; (b) a small wrist wiggle that makes
  the two jaws distinguishable.

  This is a clean, publishable observability result specific to parallel-jaw Dynamixel grippers.

---

## 3. Interbotix development — the core next step

### 3.1 ★★ ALOHA sim tasks (bimanual VX300s) with ACT [GPU]
Everything needed is already installed:
- `gym_aloha` 0.1.5 and LeRobot 0.4.4 in `svc-lerobot`;
- the Menagerie `aloha/` model with `wrist_cam_left` / `wrist_cam_right`;
- `configs/sweep/aloha_main.yaml`, with the `lerobot_act` backend already wired in `svc/train.py`.

Steps:
1. **Robot config `configs/robot/aloha.yaml`.** It covers 2 × 7 joints, groups `{left,right}_{left_jaw,right_jaw,palm}`, and both coupled grippers.
2. **Estimator check on bimanual probes.** This is the first two-arm test. A handover is a contact between the two robots *through* an object.
3. **Scripted demos.** Use gym-aloha's scripted policies for `insertion` and `transfer_cube`, replay them through the estimator, and render all 8 conditions. This is the same pipeline as `svc/data/libero_replay.py`.
4. **ACT training.** 8 conditions × 5 seeds × 2 tasks. Insertion is contact-rich: the peg–socket contact is exactly what SVC should help with.

What it shows: SVC on the robot it was designed for, with wrist cameras, on a contact-rich task.

### 3.2 ★ Single-arm VX300s contact-rich task suite (own designs) [GPU]
These are short, scripted-expert tasks where vision alone is ambiguous, so contact information should
matter more than on LIBERO-Object pick-and-place. Each needs:
- a scene from `build_scene`;
- an IK-scripted expert (`_ik_point` already exists);
- a success check;
- about 200 demos.

| task | why contact matters |
|---|---|
| **Peg-in-hole** (2 mm clearance) | jamming and alignment are felt, not seen |
| **Blind button / switch press** | button hidden by the gripper from the front camera |
| **Wipe a stain with force** | success needs sustained normal force |
| **Drawer / door opening** | handle contact and slip |
| **Push to target with a tall object** | contact face occluded |
| **Grasp-and-verify** (empty vs successful grasp) | jaw current tells if the object is held |

Expected result: a larger R (sensor-gap recovery) than on LIBERO-Object. That would give the paper a
"when does SVC help" axis: task contact-richness.

### 3.3 Cross-embodiment within the Interbotix family [CPU]
Menagerie also ships `trossen_wx250s` (smaller XM430/XL430 motors, k_t ≈ 1.8 / 1.0 N m/A) and
`trossen_wxai`. A robot config plus `calibrate_sigma.py` gives the full H1 table for each.
- **What it shows:** the method transfers across arm sizes and motor classes with no retuning beyond σ.
- **Cost:** about one day, mostly CPU.

### 3.4 Gripper intelligence from current alone [CPU]
These all come from the same jaw residual, with no new sensor:
- grasp success detection;
- object width estimation (from the stall position);
- stiffness estimation (from the slope of current against squeeze);
- slip detection (from residual transients during a lift).

Each is a small classifier or regressor with its own figure, and each is useful on a real Interbotix
gripper.

### 3.5 Safety reflex demo [CPU + GPU render]
Use the impact detection (2.1) to trigger a stop-and-retract in the controller. Measure the peak contact
force with the reflex and without it, and compare against the standard fixed-threshold momentum observer.
The result is a strong presentation video: an arm hits an obstacle, the overlay flashes, and the arm
backs off.

### 3.6 Learned residual for the VX300s [CPU/GPU]
`learned_weight: 0.0` in `configs/estimator/vx300s.yaml`. The learned term (`svc/estimator/learned.py`)
was never switched on for the arm.
- Train it on probe episodes 0–49.
- Test with the term turned on and off. The main target is jaw F1, where the physics model is weakest.

---

## 4. Estimator modifications worth testing [CPU]

| # | change | hypothesis |
|---|---|---|
| 4.1 | μ estimated online, not fixed | helps the 2.9 friction sweep |
| 4.2 | Impact mode: a fast detector branch on the raw momentum residual alongside the Hill curve | detection latency drops during collisions without raising false alarms |
| 4.3 | Adaptive σ from the residual's recent variance | robust to the noise_scale ×4 stress test |
| 4.4 | Particles on the tool surface (in-hand object surface added to the graph) | needed for 2.6 |
| 4.5 | Symmetric jaw posterior | fixes the 2.13 confusion, honestly |
| 4.6 | Inflate the covariance to match coverage | the drawn 90 % region contains the truth 70–80 % of the time; one scalar from the validation episodes |
| 4.7 | Particle-count / pf_every sweep (100–1000, 1–25) | compute vs accuracy curve for a real-time budget |

---

## 5. Policy-side experiments (after the main sweep) [GPU]

| # | experiment | why |
|---|---|---|
| 5.1 ★★ | **Degraded-oracle curve**: oracle with synthetic location noise σ = 0, 1, 2, 4, 8 cm and detection dropout 0–50 % | answers "how good must the estimator be?"; puts SVC's real accuracy on the curve; probably the best paper figure |
| 5.2 ★ | Few-demo regime: 10 / 25 / 50 demos per task | contact cues may matter more when data is scarce |
| 5.3 | Train on oracle, test on SVC (and the reverse) | is training on noisy posteriors needed? |
| 5.4 | Latency injection 0–200 ms on the overlay | real pipelines lag |
| 5.5 | Overlay style ablation: blob only, arrow only, alpha scale | which visual element carries the signal |
| 5.6 | LIBERO-Spatial / LIBERO-10 | generality across suites; LIBERO-10 is long-horizon |
| 5.7 | Second architecture (Diffusion Policy via `lerobot_dp`) | the result is not specific to BC-Transformer |
| 5.8 | Rollout videos from `multitask_model_ep50.pth` with matched seeds: plain fails, SVC succeeds | presentation material |

---

## 6. New metrics and figures

- **Time to detect:** a histogram per group and per scenario, covering impacts and quasi-static presses.
- **Force error:** magnitude and direction error of the estimated force against ground truth. Today it is estimated but never scored.
- **Coverage plot:** fraction of truths inside the k-σ ellipse against k, per robot, before and after 4.6.
- **Robustness ladder (from 1.x):** heatmap of effect × group with ΔF1 in each cell.
- **Interbotix jaw confusion matrix (2.13)**, with a Fisher-information explanation.
- **Failure gallery:** the worst 9 test contacts, each with a reason (unobservable, edge, low force, stiction).
- **"When does SVC help" scatter:** R against task contact-richness (LIBERO-Object, ALOHA insertion, VX300s peg).

---

## 7. Suggested order

| wave | when | items |
|---|---|---|
| A — now (CPU, GPUs busy) | 1–3 days | 1.1, 1.2, 1.5, 1.9 sensor realism → robustness ladder; 2.1 impacts, 2.2 whole-arm, 2.3 human push, 2.5 grasp; 2.13 jaw confusion; force-error and time-to-detect metrics; 3.3 WX250s |
| B — after the sweep (~2026-11-01) | 1 week | 3.1 ALOHA probes + scripted demos + render; 5.1 degraded-oracle curve on LIBERO; 5.8 rollout videos |
| C | 1–2 weeks | 3.2 VX300s task suite (peg-in-hole and blind button first); ACT sweep on ALOHA; 3.5 reflex video; 5.2 few-demo |
| D | if time | 2.6 tool contact + 4.4; 3.4 gripper intelligence; 3.6 learned residual; 5.6 / 5.7 generality |
