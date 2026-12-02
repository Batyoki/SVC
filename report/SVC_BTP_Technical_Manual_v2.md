# SVC BTP: Complete Technical Manual (plain-English edition)

Version 2, 29 Nov 2026. This is a rewrite of the first manual (27 Nov) in simpler language, with nothing taken out and the results from 27–29 Nov added. The first manual is unchanged.

**What this manual is.** It explains every part of the Sensorless Visible Contact (SVC) project, from one step of the physics simulator to the last statistical test. Every result is here, together with what it means and how it compares with the alternatives.

**How to read it.** Each section starts with a short plain summary. Technical details, equations and file names follow for anyone who wants them. Words in *italics* are explained in the glossary (section 18.2).

**What changed in this edition:**

- Plainer wording everywhere. Every number, table and claim of the first edition is kept.
- **A timing correction.** The first edition said the servos are read at 200 Hz (every 5 ms) and the policy acts at 20 Hz (every 50 ms). The code actually runs them at **250 Hz (every 4 ms) and 25 Hz (every 40 ms)**, because the number of physics steps per servo read is rounded: `n_sub = round(2.5) = 2`. Every run used the same timing, so no comparison is affected. The numbers that depend on it are corrected below, and each correction is marked.
- New results (finished 27–29 Nov):
  - Wave B: each servo error at two harsher levels.
  - Wave C: gear backlash, servo PID oscillation and gearbox warm-up.
  - Estimator v3: online learning of the current bias.
  - Trained policies tested under servo errors.
  - Peg insertion v2 on three seeds.
  - RL from scratch at 30M steps.
  - First results of the second imitation architecture (ViLT).
- A new section 19 that tells how the project got here, step by step.

There is **no MPC** (model-predictive control) anywhere in the project. The robot is moved by inverse kinematics, position servos, scripted plans and learned residual policies. Section 4 explains why.

## 1. The project on one page

**The question.** A cheap robot arm has no force sensor. But its motors already report the electric current they draw. Can that current tell the robot when, where and how hard it is touching something? And is it good enough to replace a wrist force/torque (F/T) sensor and tactile skin when a learned policy needs to feel force?

**Why current works at all.** In an electric servo motor, torque is proportional to current: τ = k_t · i, where k_t is the *torque constant*. When something pushes on the robot, the motors must push back to stay at their target positions, and that extra push shows up as extra current. The difficulty is that this extra current is small. It is buried under:

- the current needed to hold the arm up against gravity,
- the current needed to accelerate it,
- the current lost to friction,
- electrical noise,
- rounding of the reading to steps of about 2.7 mA.

**What SVC is.** SVC is an estimator built on physics, not on a neural network. It turns raw servo current into:

- whether the robot is touching something (a probability),
- where on its surface (a 3D point, with an ellipse showing how unsure it is),
- the contact force (direction and size),
- on the gripper, also the grip force and the mass of the held object.

That estimate is then given to learned policies in three ways:

1. drawn into the camera image, for imitation-learning policies;
2. as 11 numbers, for reinforcement-learning (RL) policies;
3. as a software F/T sensor.

**Everything is simulated** in MuJoCo. A servo model adds the real faults of hobby servos: noise, rounding, friction, an imprecise torque constant, lag and bias. No real hardware was used.

**The answer, as of 29 Nov 2026:**

| Claim | Verdict | Key number |
|---|---|---|
| Current alone gives a usable contact estimate | Yes | Detection F1 0.62–0.96 depending on the robot; false alarms ≤ 2.6 %; object weight within 17–38 g |
| Drawing the estimate into the image helps an imitation policy (LIBERO) | Yes | Success 0.719 → 0.914, 5 seeds, p = 0.004 |
| The help is not specific to one imitation architecture | Yes, early | Second architecture (ViLT), 2 of 3 seeds: plain 0.46–0.48 → SVC 0.75–0.86 (section 16.2) |
| SVC beats perfect contact drawn into the image | No, it matches it | 0.914 vs 0.898 when drawn on the same contact groups, p = 0.69. With ViLT, perfect contact is ahead (0.94–0.96 vs 0.75–0.86) |
| SVC beats a real F/T + tactile sensor in imitation | No, they tie when there are plenty of demos | 0.99 vs 0.98 right tray |
| SVC beats a real F/T sensor with few demos or a drifting sensor | Yes | 25 demos: 0.96 vs 0.71; F/T with 1 N drift: 0.99 vs 0.73 |
| SVC beats every baseline in PPO weight sorting | Yes, on one task and one robot | Every SVC seed above every baseline seed, p = 0.004 |
| SVC solves a second force task (peg insertion v2) on every seed | Yes (two of three seeds are still training values) | SVC 0.97–0.98 on all 3 seeds; every other sensor fails on at least one seed |
| Force sensing helps RL grasping | Mixed | ViperX grasp: blind 0.55 ties every sensor |
| Anything learns the hand force tasks by RL | No | Hand weight sort and wipe: 0 for every sensor |
| RL works without a scripted reach | No, not yet | From scratch, 30M steps: 0 placed for every sensor. A curriculum is queued (section 16.3) |
| Trained policies survive servo errors they never saw | Mostly | Backlash and PID oscillation cost nothing; a 20 mA current bias costs about a quarter of the successes (0.40 → 0.29) |

**The one-line claim we can defend:** *contact estimation from current alone can replace F/T + tactile sensing on force-dependent manipulation, beats other current-based inputs, and beats a real F/T sensor when demonstrations are scarce or the sensor drifts.*

The two main weak points:

- nothing ran on a real robot;
- the RL win rests on one fully tested task. Peg v2 is the second; its seeds are still being finished.

## 2. System map

In words: everything starts from the motor current. MuJoCo plays two parts at once: it is the world the robot lives in, and it is the referee that knows the true answer.

```
 MuJoCo physics, 2 ms step
 ├─ True robot, randomised every episode (friction, damping, mass, k_t, noise)
 │    ├─ Ground truth (mj_contactForce): scores every estimate, feeds the "oracle" sensor set
 │    └─ Simulated servo, 250 Hz: i = τ / k_t + noise, rounded to 2.69 mA
 │         (optional bias, lag, drift, stale reads, backlash, PID oscillation, warm-up)
 └─ Nominal robot model: the same robot with catalogue values,
      used by the estimator and the controller (never the true values)

 SVC estimator, every 4 ms (sees only current, joint angles and joint speeds)
   Momentum observer ─▶ Friction learning ─▶ Friction-cone fit ─▶ Detect + locate
   (outside torque r,     (online RLS,          (μ = 0.6, 6 edges,   (Hill curve P(contact),
    K = 40/s, 25 ms)       ~8 s memory,          solved by FISTA)      300-particle filter)
                           plus noise model)

 Three uses of the estimate
   Imitation (LIBERO): blob + force arrow drawn into the camera images → success 0.72 → 0.91
   Reinforcement learning: 11 numbers (force, grip, mass, onset, P, σ) → weight sort 0.97 right tray
   Software F/T sensor: force at the grasp point, zeroed in the carry pose → weighs to 17–38 g

 Control loop, 25 Hz (no MPC): policy action or scripted plan → inverse kinematics on the
   nominal model → gravity feed-forward → MuJoCo position servos
```

## 3. Simulator layer: where and how MuJoCo is used

**In short:** MuJoCo 3 simulates every robot, object and contact. It has three jobs at once:

- **The real world.** It holds the "true" robot, whose parameters are randomised every episode.
- **The ground truth.** It knows the true contact points and forces, which are used to score the estimator.
- **The believed robot.** A second, separate copy of each robot is the estimator's *nominal model*: what the robot is believed to be.

The estimator and the controllers never read anything from the "true" copy except what a real servo would report.

### 3.1 Robots and where their models come from

| Robot | Model source | Joints | Used for |
|---|---|---|---|
| ViperX 300 s + parallel gripper | MuJoCo Menagerie `trossen_vx300s` | 6 arm + 1 gripper (the two jaws are coupled with ratio −1 and driven by one servo) | Main robot: probes, pick-and-place, all RL results and all imitation-on-RL results |
| LEAP hand on a UR5e | Assembled with MjSpec from the Menagerie UR5e and the LEAP hand (`svc/robots/compose.py`, `assets/ur5e_leap.xml`) | 6 arm + 16 hand | Hand probes and hand RL |
| LEAP hand on the ViperX | Assembled the same way | 6 + 16 | Hand RL on a cheap arm |
| Franka Panda | Built by robosuite 1.4 inside LIBERO (there is no standalone model file) | 7 + 2 fingers | LIBERO imitation study |
| WidowX 250 s | Menagerie | 5 + gripper | Transfer check only |

Each robot has a YAML file in `configs/robot/`. It lists:

- the robot's joints;
- its **contact groups**: named sets of links that count as one touch surface. These are left jaw, right jaw and palm on the ViperX; four fingers and the palm on the LEAP; two fingers and the hand on the Panda;
- its home pose;
- how far each joint may move when probing;
- its servo constants.

### 3.2 Building a scene

`svc/sim/scenes.py` builds every scene in code, using MuJoCo's **MjSpec** interface:

1. Load the robot model.
2. Add obstacles and objects: a box, sphere or cylinder, fixed or free to move, each with a mass and a friction value.
3. Add cameras (a position plus a point to look at; 58° field of view; 256 × 256 pixels) and lights.
4. Compile.

The scene is rebuilt for every episode, which is how obstacles end up in new places each time.

### 3.3 Physics settings

| Setting | Value | Why |
|---|---|---|
| Timestep | 2 ms (500 Hz) | Keeps contact stable with stiff position servos |
| Friction cone | Elliptic | Matches the estimator's friction-cone model; the pyramid-shaped alternative distorts sideways forces |
| impratio | 10 on the Menagerie ViperX; 100 on the assembled LEAP models | A higher value stops fingers sliding through objects; the LEAP also needed a few no-slip iterations |
| Integrator | MuJoCo's default (Euler); only `ur5e_leap.xml` sets `implicitfast` | Nothing project-specific |
| Gravity | 9.81 m/s² | Standard |

**Timing of one control period (corrected in this edition).** The first edition said one control period is 50 ms at 20 Hz, made of 10 servo reads of 5 ms (200 Hz), each covering "2–3" physics steps of 2 ms (`n_sub = round(1 / (200 × 0.002))`).

In the code, `round(2.5)` gives 2, so each servo read covers exactly **2 physics steps = 4 ms (250 Hz)**. One control period is therefore **10 servo reads = 40 ms (25 Hz)**. After each servo read, the servo model produces its readings and the estimator updates once. The labels "200 Hz" and "20 Hz" in older files mean these same 250 Hz and 25 Hz runs.

### 3.4 How MuJoCo models the servos

The Menagerie ViperX uses MuJoCo **position actuators**. Each one acts like a spring and damper pulling the joint toward a target: force = kp · (target − q) − kv · q̇, limited to a force range. The gains come from the Menagerie:

| Joint | kp | Force limit |
|---|---|---|
| Waist | 25 | ±35 (class default) |
| Shoulder | 76 | ±57 N m |
| Elbow | 106 | ±25 N m |
| Forearm roll | 35 | ±10 N m |
| Wrist angle | 8 | ±35 |
| Wrist rotate | 7 | ±35 |
| Gripper (jaw slide) | 300 | target range 0.021–0.057 m |

These gains are soft, so under gravity the joints would sag. A real Dynamixel holds its target much more stiffly. To mimic that, the controller adds **gravity feed-forward**: it moves the commanded target by g(q)/kp, where g(q) is the gravity torque of the *nominal, empty* robot (section 4).

The motor torque that MuJoCo produces (`qfrc_actuator`), plus any gravity compensation MuJoCo applies through passive forces, is what the simulated servo reports as current (section 5).

### 3.5 Ground truth

`svc/sim/ground_truth.py` finds the true contacts:

1. Go through MuJoCo's active contacts (`data.contact`).
2. Keep those between a robot body and anything that is not the robot.
3. Call `mj_contactForce` to get the 6D contact force in the contact's own frame.
4. Rotate it into the world frame and flip its sign, so it is the force *on the robot*.
5. Record the body, its contact group, the point, the outward normal and the force.

Adding up JᵀF over all contacts gives the **true external joint torque**: the outside torque on each joint, which is exactly what the estimator tries to recover.

The estimator never sees any of this. Ground truth is used only for two things: scoring the estimator, and feeding the `oracle` sensor set (the "perfect sensor" baseline).

### 3.6 Domain randomisation: the true robot differs from the believed one

At the start of every episode, `svc/sim/domain_rand.py` changes the *simulated* robot, while the estimator keeps the nominal values. This builds the gap between simulation and reality into the simulator itself.

| Parameter | Range (× nominal) | What it represents |
|---|---|---|
| Joint damping | 0.7–1.3 | Viscous friction varies from unit to unit and with temperature |
| Coulomb friction (frictionloss) | 0.5–2.0 | Gear friction, the biggest unknown on hobby servos |
| Armature (rotor inertia) | 0.8–1.2 | Inertia of the gearbox as seen at the joint |
| Link mass and inertia | 0.9–1.1 | CAD model vs real mass |
| Torque constant k_t | 0.9–1.1 | Unit-to-unit motor variation |
| Current noise | 0.5–2.0 | Electrical noise level |

MuJoCo's guard against bad numbers (NaN) is also watched. If the solver produces a bad acceleration (about 1 episode in 300), the episode ends as "unstable" with no reward, so the policy never trains on broken physics.

## 4. Control: how the robot is actually moved

**There is no MPC (model-predictive control) in this project.** Every motion goes through the same four-level stack, from slow to fast:

1. **Decide where the hand should be** (every 40 ms, 25 Hz; called 20 Hz in older files). This comes from a scripted plan, a learned policy, or both together (*residual control*).
2. **Inverse kinematics** turns that hand pose into joint targets.
3. **Gravity feed-forward** shifts those targets so the soft simulated servos hold position like stiff real ones.
4. **MuJoCo's position servos** (500 Hz physics) push each joint toward its target.

### 4.1 Inverse kinematics (damped least squares)

`GraspEnv._ik` runs 3 iterations of damped least squares (DLS). It starts from the current joint targets and works on a scratch copy of the **nominal** robot. Like the estimator, the controller does not know the randomised true robot. Each iteration computes:

```latex
\Delta q = J^\top (J J^\top + \lambda I)^{-1} \begin{bmatrix} e_p \\ 0.3\, e_r \end{bmatrix}, \quad \lambda = 10^{-3}
```

In words: find the small joint change Δq that best reduces the hand's position error e_p and orientation error e_r (from a quaternion difference).

- J is the 6 × 6 Jacobian of the grasp site from `mj_jacSite`. A Jacobian says how the hand moves when each joint moves.
- The orientation rows are weighted by 0.3, so position wins when both cannot be met.
- The damping λ keeps the step small near singular poses, where the arm loses a direction of motion.
- Joint limits are enforced after each step.

### 4.2 Gravity feed-forward

```latex
u_j = q^{des}_j + \frac{g_j(q^{des})}{k_{p,j}}
```

In words: for each joint, the commanded target is the desired angle plus just enough offset for the soft servo spring to hold the arm's own weight.

g(q) is computed for the nominal *empty* robot. So when the robot holds an object or presses on something, the extra load is **not** compensated. The joint sags slightly and the servo pushes back. That push-back is exactly the extra motor torque, and so the extra current, that SVC measures.

### 4.3 Scripted motions

Two scripts produce all the motion that is not learned.

**Probe episodes** (`svc/sim/probe.py`):

1. Choose a surface point on a contact group, and a random pose.
2. Place an obstacle so that point will touch it.
3. Run smooth minimum-jerk segments:
   - 0.6 s moving without contact;
   - 1.0 s approach;
   - 0.6 s press, 4–15 mm deep;
   - 0.5 s hold;
   - 0.5 s slide, 0–12 mm;
   - 0.5 s retract.

There are two other probe scenarios:

- **Impact:** hit the obstacle at speed, moving 8–15 cm in 0.06–0.15 s.
- **Push:** no obstacle; an outside force of 2–15 N is applied to a random surface point. 20 % of pushes deliberately pull or shear outside the friction cone, and 30 % happen while the arm is moving.

**Pick-and-place** (`svc/sim/pick_place.py`) is a top-down grasp in 13 phases:

free → move → tare → descend → close → settle → lift → carry → weigh → lower → open → retreat → home.

- In the **tare** phase the empty hand is held in the carry pose, so the software F/T sensor can be zeroed.
- In the **weigh** phase the object is held still, so its mass can be read.
- The gripper is told to close to a width smaller than the object. The squeeze is then kp × (contact gap − 0.021 m).
- The gentlest grip that still holds each object is stored per robot and object in `svc/rl/grip_ref.py`. The RL tasks use it to define "fragile".

### 4.4 Learned control and residual control

The RL policy outputs 5 numbers between −1 and 1 every control step (40 ms; called 50 ms in older files). There are two ways to use them:

| Interface | a[0:3] | a[3] | a[4] | Used where |
|---|---|---|---|---|
| Free Cartesian | Move the hand target by up to 1.5 cm per step | Turn rate, 0.12 rad per step | Grip rate, 0.08 per step | Early gripper runs: learned the full task in 0 of 15 seeds |
| Residual on the scripted plan | Offset from the plan, 4 mm per step, at most ±7 cm (+12 cm toward tray B) | Speed along the plan, at least 0.3 plan steps per step | Grip rate | All reported RL results |

In residual control, the scripted plan supplies the arm's path. The policy decides:

- how fast to move along it;
- how far to leave it, for example to reach tray B, or to lower further onto a tray whose height is unknown;
- how hard to grip.

This is residual RL in the sense of Johannink et al. 2019 and Silver et al. 2018.

### 4.5 Why no MPC

- **The question is about sensing, not control.** Every sensor set must be judged with the same controller. A strong MPC would partly hide what each sensor adds.
- **The servos take position commands.** Hobby Dynamixels accept position targets, not torques, so an MPC that works at torque level would not carry over to the target hardware anyway.
- **Contact makes MPC hard.** Grasping with unknown mass, unknown fragility and unknown tray height is a messy, uncertain contact problem. A learned residual is a cheaper way to get adaptive behaviour.
- **Where an MPC could fit later:** as the base controller under the residual policy on real hardware, or to use SVC's force estimate for gentle placing. This is future work, not something that was done.

## 5. The simulated servo: how "motor current" is produced

**In short:** the whole project depends on this one model being honest. `svc/sim/current.py` (`ServoSensors.read`) runs every 4 ms (5 ms in the first edition; see section 3.3). It returns what a Dynamixel servo bus would return: position, velocity and present current.

### 5.1 The pipeline, in the order the code applies it

1. **True motor torque.** τ_m is MuJoCo's actuator force on each joint (`qfrc_actuator`), plus any gravity compensation MuJoCo applies through passive forces, reduced to the servo's joints. On the ViperX, the two coupled jaws become one gripper motor.
2. **Torque to current.** i = τ_m / k_t,true, using this episode's randomised torque constant (0.9–1.1 × nominal).
3. **Optional real-servo effects.** These are all off by default and switched on only in robustness tests:
   - the torque constant drifting as the winding heats;
   - a delay (first-order lag) in the current register;
   - a constant Hall-sensor bias plus a slow random walk;
   - new in Wave C: gear backlash, the servo's own PID oscillating, and gearbox friction rising as it warms up (section 5.4).
4. **Noise.** Add Gaussian noise with σ = nominal × the episode's noise scale (0.5–2 ×).
5. **Rounding.** Round to the register step: i = round(i / LSB) × LSB.
6. **Encoder.** Round the position to the encoder step, plus an optional zero offset. Velocity gets noise and is rounded too.
7. **Optional stale packets.** With probability p the computer receives the previous packet again, while the motor keeps acting.

The estimator only ever sees the output of step 7.

### 5.2 Servo constants

| Robot / servo | k_t (N m/A) | Current step (LSB) | Noise σ |
|---|---|---|---|
| ViperX waist, shoulder, elbow (XM540-W270) | 2.4 | 2.69 mA | 5 mA |
| ViperX wrist joints (XM430-W350) | 1.8 | 2.69 mA | 5 mA |
| ViperX gripper (XM430 on a rack) | 90 N/A (1.8 N m/A over a 0.02 m pinion) | 2.69 mA | 5 mA |
| LEAP hand fingers (XC330) | 0.52 | about 1 mA | per config |
| Panda (LIBERO) | 1 (the commanded joint torque is used directly) | 1 mN m | 0.05 N m |

**A sense of scale:**

- One 2.69 mA step on the elbow is 2.4 × 0.00269 ≈ 6.5 mN m of torque.
- A 1 N push 25 cm from the elbow is 250 mN m, about 38 steps.
- A 0.1 kg object in the gripper adds about 1 N of weight.

So small forces can be measured on the big joints. But the 5 mA noise (about 12 mN m) and the friction errors are about as large as the smallest forces we care about.

The Panda is a different case. robosuite drives it with an operational-space torque controller, so there is no servo current at all. Its "current" is the commanded joint torque with Franka-like noise. This is a fair stand-in for an arm with torque sensing, not for a hobby servo, and the paper says so.

### 5.3 Where the error in the current comes from

The motor torque that the estimator must explain is:

```latex
\tau_m = M(q)\ddot q + C(q,\dot q)\dot q + g(q) + \tau_{fric}(\dot q) - \tau_{ext}
```

In words, the motor torque is the sum of:

- the torque to accelerate the arm (M q̈);
- the torque from its motion (Coriolis and centrifugal terms, C q̇);
- the torque to hold it against gravity (g);
- the torque to overcome friction;
- minus the outside torque τ_ext from contact.

Only τ_ext is what we want; everything else is a nuisance. The estimator knows only the nominal M, C and g. This table lists what it cannot know exactly:

| Error source | Typical size (ViperX elbow) | How SVC deals with it |
|---|---|---|
| Coulomb friction, 0.5–2 × nominal | The largest term at slow speed, comparable to a 1–2 N push | Online friction learning (RLS) |
| Viscous damping, 0.7–1.3 × | Grows with speed | The same RLS |
| Mass and inertia, ±10 % | A few % of the gravity torque | Absorbed in the noise model, and in the pose-bias fit (RL) |
| k_t, ±10 % | 10 % of the whole torque | Not estimated; shows up as a bias proportional to gravity |
| Noise and rounding | 12 mN m and 6.5 mN m | Filtering in the momentum observer; the noise model σ |
| Bias, lag, drift, stale packets (optional) | See section 13.1 (Waves A and B) | Tested, not modelled. Bias is now partly modelled by estimator v3 (section 13.7) |
| Backlash, PID oscillation, warm-up friction (optional, new) | See section 13.1 (Wave C) | Tested, not modelled |

### 5.4 The real-servo effects tested (RealismConfig)

| Effect | Parameter | Physical cause |
|---|---|---|
| Current lag | first-order delay τ (Wave B: 10, 20 ms) | Filtering of the current register in the servo's firmware |
| Stale reads | probability (5, 10 %) | Bus timing jitter and dropped packets |
| Current bias | σ per joint + random walk (10, 20 mA) | Hall-sensor offset |
| k_t drift | fraction per minute (10, 30 %/min in Wave B) | The winding heating up |
| Encoder zero offset | σ per joint (1, 2°) | Calibration error |
| Load-dependent friction | Coulomb friction grows by a fraction per N m (0.2, 0.4) | Gear friction rises under load |
| Gripper effort limit | max N | Squeeze limit in PWM mode |
| **Gear backlash (new, Wave C)** | `backlash_ms` (10, 30 ms) | Free play in the gears: each time the torque changes direction (above 0.05 N m), the current reads zero for that long |
| **Servo PID oscillation (new, Wave C)** | `pid_hunt_amp` at `pid_hunt_hz` (5, 15 mA at 8 Hz) | The servo's own position loop "hunting" around its target, adding a small sine wave to the current |
| **Gearbox warm-up friction (new, Wave C)** | `friction_temp_per_min` (+100, +300 % per minute) | Friction changing as the gearbox warms up |

- **Wave A** tested each effect at one level.
- **Wave B** (finished 28 Nov) tested each at two harsher levels, plus a "mid" and a "high" stack of all of them together.
- **Wave C** (finished 28 Nov) tested the three new effects, each at two levels, plus one stack of everything from Waves A and C.

Results are in section 13.1.

## 6. Data generation: what episodes exist and how they are split

Five kinds of data are produced, each by a different generator. All of them use the same physics, servo model and randomisation.

| Data | Generator | Size | What is logged | Used for |
|---|---|---|---|---|
| Probe episodes | `svc/sim/probe.py` (press, impact, push) | 200 per robot, 3 contacts each | q, q̇ and i at 250 Hz (labelled 200 Hz); true contacts; camera frames at 10 Hz (optional) | Calibrating, tuning and testing the estimator |
| Pick-and-place episodes | `svc/sim/pick_place.py` | Per object and robot (for example 40 on the LEAP) | The same, plus the true wrench at the pinch point | Software F/T and weighing accuracy |
| RL rollouts | `svc/rl/*_env.py` | 8M–30M steps per run | Episode outcomes, progress.csv, checkpoints, videos | PPO training |
| Imitation demos (RL tasks) | `svc/il/record_demos_v3.py` (a PPO teacher acting) | 1284 demos for ViperX weight sort | Every sensor's reading on the same episode | Students that differ only in their input |
| LIBERO demos | Official LIBERO-Object (10 tasks × 50 demos), replayed | 500 demos, re-rendered per condition | Panda torques, true contacts, images | Imitation study |

### 6.1 Splits that keep the tests honest

| Split | Episodes / seeds | What it is used for |
|---|---|---|
| Calibration | Probe episodes 0–49 | The noise model σ (mean + standard deviation of the contact-free residual) |
| Tuning | Probe episodes 50–99 | The hand-picked constants (thresholds, filter K, particle settings) |
| Test | Probe episodes 100–199 | Every estimator number in this manual |
| RL evaluation | Seeds 10000–10149, deterministic reset | Every RL number (eval_v2): the same 150 episodes for every policy |
| Imitation demos | Seeds 0–2999 | Never overlaps the evaluation seeds |

No test episode influenced any constant. This was checked afterwards with a sensitivity sweep (section 13.1): moving the hand-picked constants changes F1 by at most 0.017 on the ViperX and 0.032 on the LEAP. So the result does not depend on lucky tuning.

The servo-error tests (Waves A, B and C) use test episodes 100–159. The estimator v3 audit uses episodes 100–139.

### 6.2 How a probe episode places its contacts

The generator works backwards, so that contacts cover the whole surface evenly:

1. Pick a contact group (each equally likely, the palm at half weight) and a point on its surface mesh (1200–1500 sampled points per group).
2. Pick a random arm pose within the probe ranges, and solve inverse kinematics so the point can be reached.
3. Place a box, sphere or cylinder so its face meets that point along the surface normal, and add it to the scene.
4. Move there, press 4–15 mm, hold, slide 0–12 mm, and pull back.

Each contact gets up to 60 tries. There are three contacts per episode, separated by motion without contact. Those contact-free stretches give the negatives (no-contact steps) used to count false alarms.

## 7. The estimator, step by step

**In short:** `svc/estimator/svc_estimator.py` runs once per servo read, every 4 ms (5 ms in the first edition). Each step goes through the stages below in order. The constants are the `EstimatorConfig` defaults unless the robot's YAML file overrides them. Every result in this manual uses this version (v1). Versions v2 and v3 are described in sections 13.6 and 13.7.

### 7.1 Momentum observer: outside torque without accelerations

Getting the acceleration q̈ by differentiating noisy, rounded joint positions twice would blow up the noise. The momentum observer (Haddadin, De Luca and Albu-Schäffer 2017) avoids this. Instead it watches the generalised momentum p = M(q) q̇:

```latex
r(t) = K\Big( p(t) - p(0) - \int_0^t \big(\tau_m + C^\top \dot q - g(q) - \tau_{fric} + r\big)\, ds \Big)
```

In words: compare how the momentum actually changed with how much it should have changed from the motor torque and the known forces. The difference must come from outside, and r is that outside torque.

Putting in the true dynamics shows that r follows the outside torque through a simple first-order filter:

```latex
\dot r = K(\tau_{ext} - r) \quad\Rightarrow\quad r \to \tau_{ext} \text{ with time constant } 1/K
```

- With K = 40 /s, the time constant is 25 ms: r catches up with a change in the outside torque in about 25 ms.
- A second low-pass filter (τ_f = 25 ms) smooths the rounding steps. Its discrete factor is α = dt / (τ_f + dt). The first edition gave 0.17 at dt = 5 ms; at the real dt = 4 ms it is 4 / 29 ≈ 0.14.
- **Measured delay on test episodes: 12 ms for impacts, 32 ms for slow presses.**
- M, C and g come from MuJoCo functions (`mj_fullM`, `mj_rne`) on the nominal model, evaluated at the measured joint angles q.

The residual r is the estimated **outside joint torque**: one number per joint. Every later stage works on r and on how uncertain it is.

### 7.2 Online friction identification

Gear friction is the biggest unknown (randomised 0.5–2 ×). While the robot runs, the estimator learns corrections to each joint's Coulomb friction (a constant drag) and viscous friction (drag that grows with speed). It uses recursive least squares (RLS), and only steps believed to be contact-free:

```latex
r_j \approx \phi_j^\top \theta_j, \quad \phi_j = \big[-\tanh(\dot q_j/\epsilon),\ -\dot q_j\big], \quad \theta_j = [\Delta F_{c},\ \Delta F_{v}]
```

In words: on joint j, any leftover torque while nothing is touching is explained as a little more or less Coulomb friction (ΔF_c, which depends on the direction of motion) and viscous friction (ΔF_v, which depends on speed).

- The regressor φ goes through the same filter K as the observer, so the two line up in time.
- The forgetting factor is 0.9995 per step, so the memory is about 1 / (1 − 0.9995) = 2000 steps. The first edition gave this as about 10 s at 200 Hz; at the real 250 Hz it is about 8 s.
- An update is allowed only when all three hold:
  - every entry of the covariance P is below 0.2;
  - |q̇| > 2ε, so the joint is outside the stiction band, where friction is ambiguous;
  - the joint is away from its limits.
- On test episodes, the learned elbow Coulomb friction correlates 0.98 with the true randomised value.

### 7.3 Noise model

Even with no contact, the residual is not zero, because the model is never exact. On calibration episodes 0–49, the estimator records σ = standard deviation + |mean| of r for each joint. It records this separately for moving joints and for nearly still joints (inside the stiction band).

While running, the two are blended with the weight w = tanh(|q̇| / 2ε). This σ sets how much each joint is trusted in every later stage.

### 7.4 Friction-cone likelihood: could a push at point x explain r?

Take a candidate surface point x with outward normal n. The environment can only push on the robot inside a friction cone; it cannot pull. The cone is approximated by 6 edges with friction coefficient μ = 0.6:

d_k = −n + μ (t₁ cos θ_k + t₂ sin θ_k)

The best allowed force is a non-negative mix of these edges:

```latex
e(x) = \min_{\lambda \ge 0} \big\| \Sigma^{-1/2} \big(r - J_x^\top D_x \lambda\big) \big\|^2, \qquad L(x) \propto \exp\!\big(-e(x)/2T\big)
```

In words: for point x, find the push that best explains the measured joint torques r, weighting each joint by how much it is trusted. e(x) is how badly even the best push fits. L(x) turns that misfit into a likelihood: a small misfit means a high likelihood that the contact is at x.

- J_x is the translational Jacobian of point x, from `mj_jac`.
- This non-negative least-squares problem is solved for all candidate points at once with FISTA: 80 iterations, step size 1/L where L is the largest eigenvalue, and a ridge of 10⁻⁶.
- For every point it gives both the misfit e(x) and the force f(x) = Dλ that best explains the residual.

### 7.5 Detection: is there a contact at all?

The "no contact" explanation says the force is zero, which leaves a misfit e_null = ‖Σ⁻¹ᐟ² r‖². The **gap** Δ = e_null − min_x e(x) measures how much better the best contact explains the data than no contact at all. The gap is turned into a probability with a Hill curve:

```latex
P = \frac{\Delta^k}{\Delta^k + \theta^k}, \quad k = \max(\theta/4, 4)
```

- The threshold θ is 16 on the ViperX, 4 on the LEAP and 64 on the Panda, tuned on episodes 50–99.
- P is smoothed with an exponential moving average (EMA) of 0.5.
- It works like a chi-square test. With no contact, e_null is roughly chi-square with one degree of freedom per joint, so a gap of 16 is far outside what noise alone produces.

### 7.6 Several contact groups at once

Each contact group (left jaw, right jaw, palm, each finger) has its own estimate. When two groups touch at the same time, their forces must explain r together. Two Gibbs sweeps do this: fit group A on whatever group B's current force leaves unexplained, then fit B on what A leaves, and repeat twice.

### 7.7 Surface particle filter: where on the surface?

Each group carries 300 particles, which are guesses of the contact point. They live on a nearest-neighbour graph over 1200–1500 sampled surface points. Every step:

1. **Predict.** Each particle hops to a neighbouring point with probability 0.5, up to 2 hops, because contacts slide. 2 % jump anywhere, so the filter can recover from locking onto the wrong place.
2. **Anchor reseed.** A quarter of the particles are placed again at the best-scoring points ("anchors") whenever an anchor beats every particle.
3. **Update.** Weight each particle by L(x).
4. **Resample** (systematically) when the effective number of particles drops below half.
5. **Reset** the filter when P drops below 0.5, meaning the contact has ended.

The outputs are:

- the weighted mean (the contact point);
- the particle covariance (the uncertainty ellipse);
- the single most likely point and its force.

### 7.8 Camera prior (optional fusion)

If a camera sees the object, its estimated position y (simulated as the truth plus 5 mm noise) becomes a prior on the contact point:

e′(x) = e(x) − 2T log p(x | y)

with a 6 mm tolerance and a floor ε = 10⁻⁴, so no point is ever ruled out completely.

The rule is **"tip, not create"**. The camera may move the estimated location only where the current already says there is a contact (gap above 0.5 θ). It can never create a detection on its own. Free space is rendered with 128 × 128 rays at 25 Hz.

### 7.9 Cramér–Rao bound: where can contact be located at all?

`svc/observability/fisher.py` asks a different question: how well could *any* method locate the contact from these joint torques? It computes the Fisher information of the contact location and force:

G = [J_rᵀ(t₁ × f), J_rᵀ(t₂ × f), J_pᵀ]

with priors of 3 cm on location and 20 N on force. Its inverse is the best covariance any unbiased estimator could reach: the Cramér–Rao lower bound (CRLB).

This shows which errors come from the physics and not from the algorithm. If a point's Jacobian rows are nearly parallel to another point's, no method can tell the two apart.

### 7.10 Software F/T sensor

The arm's residual is mapped to a force and torque (a *wrench*) at the grasp point:

```latex
W = (J J^\top + \lambda I)^{-1} J \hat\tau, \quad \lambda = 10^{-4}
```

In words: find the force and torque at the grasp point that would produce the estimated joint torques τ̂. The small λ keeps this stable.

It is zeroed (*tared*) in the carry pose with the hand empty, in the pick-and-place "tare" phase. Constant model errors in that pose then cancel.

### 7.11 A worked example (arithmetic for illustration, not a measured result)

The ViperX holds a 0.20 kg object still in the carry pose.

1. The extra weight is 0.20 × 9.81 ≈ 1.96 N downward at the gripper.
2. The gravity feed-forward knows only the empty arm, so the joints sag until the servos supply the extra torque. On a joint 0.3 m from the gripper horizontally, that is about 1.96 × 0.3 ≈ 0.59 N m.
3. On a 2.4 N m/A servo, that is 0.59 / 2.4 ≈ 0.25 A: about 91 register steps of 2.69 mA. This is easy to see above 5 mA of noise.
4. The observer's r on that joint rises to about 0.59 N m, with a 25 ms time constant.
5. The software F/T maps the arm's r through the Jacobian to about 2 N of vertical force, minus the tare.
6. The RL channel's mass estimate is that force divided by g: about 0.2 kg. It is smoothed while the object is held and lifted (section 8).

The hard cases are the opposite. A 0.3 N touch on the jaw tip at slow speed is inside the friction uncertainty. That is why jaw detection F1 is only 0.62–0.69, while the palm reaches 0.76.

## 8. The RL force channel: the 11 numbers a policy sees

**In short:** for RL, the particle filter is not needed, because the contact is wherever the object is held. What a policy needs is a clean, small force signal. On the ViperX gripper, the `svc` sensor set adds **11 numbers** to the blind observation. All of them are computed from current, joint angles q and joint speeds q̇ only (`svc/rl/svc_channel.py`):

| # | Number | How it is computed | Scaling in the observation |
|---|---|---|---|
| 1–3 | Force at the grasp point (x, y, z) | Software F/T (section 7.10), tared, with the pose bias and the payload weight removed | ÷ 5 N |
| 4–6 | Torque at the grasp point | Same | ÷ 0.5 N m |
| 7 | Grip force | Gripper current × k_t (90 N/A), after the gripper's own observer | ÷ 5 N |
| 8 | Payload mass m̂ | Vertical force ÷ g, smoothed with EMA α = 0.02 per servo step (about 0.2 s at 4 ms per step; the first edition said 0.25 s at 5 ms). Updated only while the object is held (grip > 1 N) and lifted (hand 2 cm above where the grip started) | × 2 (kg) |
| 9 | Contact onset | The unfiltered observer state, compared against its own 0.2 s average; upward part only; peak over the control period | × 0.2 (N) |
| 10 | P(contact) | Chi-square of the residual against the calibrated σ, through the same Hill curve as the detector (θ = 16, scale 4) | as is |
| 11 | Force uncertainty σ_F | The joints' noise σ carried through the Jacobian pseudo-inverse | × 0.2 (N) |

On the LEAP hand, item 7 becomes 4 grip forces, one per finger (each finger's 4 currents through its own Jacobian), so the channel has 14 numbers.

### 8.1 Why each extra exists (each one fixed a failure seen in RL traces on 5 Nov)

1. **Payload compensation.** Once an object is lifted, its weight dominates the measured force. On the UR5e, −3.6 N was carried, so touching down on the tray read as a *drop* in force rather than a contact. Subtracting m̂g leaves only the contact force, and reporting m̂ gives the weight directly. **m̂ is the number that solves weight sorting.**
2. **Pose-dependent bias fit.** The nominal model's gravity and friction errors depend on the pose. So a tare in one pose leaves a 4–6 N sideways bias in another (UR5e carry, against a true 0.3 N). An RLS fit on contact-free steps before the first grasp learns r_free(q) ≈ Φ(q)θ, using Fourier features of the joint angles (forgetting 0.999, ridge prior 100), and subtracts it. A prior of 0.01 overfit (15–23 N carry error), and 1 broke the ViperX + LEAP payload; 100 was best on both.
3. **Fast onset.** The filtered observer (about 6 Hz bandwidth) under-reads impacts: at touchdown it read 33 N against a true 280 N, one or two control steps late. The unfiltered, high-passed signal catches the onset. It keeps the upward part only, because a support pushing back pushes upward; using the full magnitude gave 25 % false alarms during carry on the ViperX.
4. **Grip calibration.** A gain per finger, fitted on rollouts. **Switched off:** it made the median grip error worse on both hand robots (UR5e 4.4 → 7.5 N; ViperX + LEAP 5.6 → 6.9 N).
5. **Confidence.** P(contact) and σ_F let the policy tell a real contact from noise.

`svc_basic` is the version with none of these extras (contact flag and force only). It places 0.06 in weight sorting against 0.40 for `svc`. So the extras, mainly m̂, carry the RL result.

### 8.2 The other sensor sets, for comparison

| Set | Force part | Size (ViperX) | What it stands for |
|---|---|---|---|
| `blind` | none | 34 | A robot with no force sensing |
| `svc` | the 11 numbers above | 45 | Ours |
| `svc_basic` | wrench + grip only | 41 | Ablation |
| `oracle` | true wrench at the grasp point + true jaw contact force | 41 | An ideal wrist F/T sensor + tactile skin |
| `current` | raw k_t · i of every joint, scaled | 41 | "Just give the policy the current" |
| `cat` | raw current + joint positions, 10-step history | 167 | The Current as Touch input recipe |
| `svc_h10` | svc with a 10-step history | 144 | Does history help? |
| `oracle_plus` | true force + true mass | 45 (same layout as svc, true values) | Privileged ceiling |

`svc` and `oracle` use the same layout for the wrench and grip, so one network can be trained on one and tested on the other.

## 9. The RL environment, in full

One gymnasium environment (`svc/rl/grasp_env.py`, class `GraspEnv`) is behind every task. The tasks are subclasses of it.

### 9.1 One control step (40 ms; called 50 ms in the first edition)

1. Clip the policy's 5 actions to [−1, 1].
2. Grip command += 0.08 × a[4] (0.02 on the hand), kept within [0, 1]. It maps linearly from the open jaw target to the closed one. Doing nothing keeps the grip as it is.
3. Arm targets come from either:
   - residual control: move along the scripted plan by max(0.3, 1 + a[3]) plan steps, add a bounded offset, and solve DLS inverse kinematics; or
   - free Cartesian control.
4. Apply gravity feed-forward and set MuJoCo's `ctrl`.
5. Physics: 10 servo reads, each after 2 MuJoCo steps of 2 ms (the first edition said "2–3"). The servo model and the estimator run at every read (250 Hz; labelled 200 Hz).
6. Read the true contacts (for scoring and for the oracle), compute the reward and check the outcome.
7. Build the observation.

### 9.2 The observation (ViperX; blind part = 34 numbers)

| Part | Numbers | Notes |
|---|---|---|
| Joint positions q | 7 | as the servos report them |
| Joint speeds 0.2 · q̇ | 7 | |
| Hand position | 3 | forward kinematics of the measured q |
| Yaw (cos, sin), or [1, plan progress] under residual control | 2 | |
| Grip command | 1 | |
| Camera object position | 3 | truth + 5 mm noise per step; frozen at the last view once the hand is within 7 cm (the hand hides the object) |
| 10 × (object − hand) | 3 | |
| 10 × object size | 3 | nominal size; the true width is jittered and not shown |
| Tray / goal information | 3 | tray height known only to ±3 cm; camera noise 1.5–3 cm, given once per episode |
| Fraction of episode time used | 1 | |
| Visible flag | 1 | 0 while hidden |

Then comes the force part of the chosen sensor set (section 8.2). Inputs are normalised on the fly by VecNormalize (clipped at 10).

### 9.3 Why force should matter: the task is built to need it

| Hidden quantity | Range | What goes wrong without force |
|---|---|---|
| Object mass | ×0.6–1.6 (grasp); 50–120 g vs 250–350 g (weight sort) | Cannot tell light from heavy; cannot tell when the object has been lifted |
| Object friction | 0.5–1.0 | Too light a grip slips; too hard a grip crushes |
| Fragility | breaks above k × the gentlest holding grip, with k drawn uniformly from 1.5–3 | A full squeeze breaks it most of the time |
| Tray height | ±3 cm; the camera reports it with 1.5–3 cm error | Releasing too high drops (breaks) the object; pressing too hard is penalised. Feeling the touchdown is the reliable way |
| Object visibility | Hidden once within 7 cm of the hand | Blind policies cannot watch the lift, a slip or the touchdown |

The hiding (occlusion) and the 3 cm tray uncertainty were added after the first RL matrix. In that first matrix, blind policies placed as often as the oracle, because they could see everything.

### 9.4 Reward ("shaped", the default)

- **Potential-based shaping** (Ng, Harada and Russell 1999): r += 2 × (0.99 Φ′ − Φ). The potential Φ rises in stages:
  - approach: 1 − tanh(5d);
  - grasp: 1.5, plus up to 1 for lifting;
  - lifted and over the tray: up to 3 more;
  - resting on the tray: 5.5–6.

  Shaping of this kind cannot change which policy is best; it only makes the best policy easier to find.
- **Outcomes:** placed +10, crushed −5, dropped −3, lost −3, timeout without ever lifting −1.5.
- **Costs per step:**
  - time: 0.01;
  - squeezing: 0.5 × clip(grip / break force − 0.7, 0, 2);
  - pressing into the tray: 0.05 × min(tray force / weight − 2, 10) while the object is held.
- A failure also pays the time cost of the remaining steps, so failing early never saves cost.

The grip force used to decide crushing is smoothed with an EMA (0.9 / 0.1 per control step: about 10 steps, so about 0.4 s at 40 ms per step; the first edition said 0.5 s). A brief contact impulse therefore does not count as a squeeze.

Seven other reward variants exist: sparse, no_squeeze, gentle, success_heavy, dense, no_miss and pre_fix. All reported results use "shaped". Peg v2 uses `peg_search` (time cost 0.05).

### 9.5 Outcomes

- **placed**: on the right tray;
- **wrong_bin**: on the wrong tray (weight sort only);
- **crushed**;
- **dropped**: released more than 2 cm above the tray surface;
- **lost**: fell out of the hand;
- **timeout**: 15 s;
- **unstable**: a MuJoCo NaN, not counted.

### 9.6 Resets: where an episode starts

Learning the whole 10 s task from nothing collapsed to "do nothing". So training episodes start part of the way through the scripted pick-and-place:

- **demo_reset 0.8.** 80 % of episodes are handed over at a random point of the plan, half of them before the lift, so the grasp itself is still learned. The other 20 % start right after the tare, with the empty hand in the carry pose, so the policy must grasp.
- **Handover bank.** 48 saved states per type are reused 75 % of the time instead of replaying the script, because a replay costs as much as a whole episode.
- **Evaluation (eval_v2).** Fixed resets from seeds 10000–10149: half the full task, half handovers.
- **From scratch** (`train_replay=False`, new on 26 Nov). No scripted start and no plan: the policy starts at the ready pose and must do everything itself.
- **Reverse curriculum from scratch** (`scratch_handover`, new on 28 Nov; queued, not yet run). The policy has no plan to follow. Early in training, 80 % of episodes start from a scripted handover state with the plan removed. That share is lowered steadily to 0 by 12M steps (`--anneal scratch_handover=0.8:0.0:12e6`), so by the end every episode starts from the ready pose. The idea is to learn the end of the task first and then move the start earlier (section 16.3).

### 9.7 The tasks

| Task | What the policy must do | Status |
|---|---|---|
| Grasp (`grasp`) | Pick up a fragile object of unknown mass and friction, and place it on a tray of unknown height | ViperX: tie (blind 0.55); LEAP: seed luck |
| Weight sort (`weight_sort`) | Objects that look the same; light ones to tray A, heavy ones to tray B, 12 cm further | The main RL result (SVC wins) |
| Peg insertion v1 (`peg_insert`) | Put a held peg into a hole with 1.5 mm clearance; hole position known to ±5 mm | Solved blind (0.96), so it tests nothing |
| Peg insertion v2 (`peg_insert_v2`) | Hole offset ±12 mm, camera noise 8 mm, 8 s time limit, time cost 0.05, jams above 15 N | Force clearly matters; SVC is the only sensor that works on all 3 seeds (section 13.5) |
| Wipe (`wipe`) | Wipe a surface with controlled force | Nothing learned by any sensor set |

## 10. PPO: how the RL model is built, trained and scored

### 10.1 The model

The algorithm is Proximal Policy Optimization (PPO; Schulman et al. 2017) from Stable-Baselines3 2.4.1, using `MlpPolicy` (`svc/rl/train_ppo.py`).

- **Actor** (chooses the actions): observation → 256 → 256 → 5 action means (SB3's default tanh activations). It also has one learned log standard deviation per action, the same in every state, starting at −0.5 (σ ≈ 0.61). In training, actions are drawn from that Gaussian; in evaluation, the mean is used.
- **Critic** (estimates how good a state is): a separate 256 → 256 → 1 network.
- **Input normalisation:** VecNormalize keeps a running mean and variance of every observation (clipped at ±10) and of the return, for reward scaling. These statistics are saved with every checkpoint (`vecnorm.pkl`) and frozen during evaluation.

### 10.2 Hyperparameters (identical for every sensor set)

| Setting | Value |
|---|---|
| Parallel environments | 16 (SubprocVecEnv, one process each) |
| Rollout length | 256 steps per environment (4096 per update) |
| Minibatch | 4096 (one minibatch per epoch) |
| Epochs per update | 5 |
| Learning rate | 3 × 10⁻⁴, constant |
| Discount γ / GAE λ | 0.99 / 0.95 |
| Clip range | 0.2 |
| Entropy bonus | 0 |
| Value loss weight | 0.5 |
| Gradient clip | 0.5 |
| Budget | 8M steps (weight sort, grasp, peg); 30M from scratch; 20M for the curriculum |
| Checkpoints | every 1M steps, plus when the time limit is reached; `--resume` continues from the last one |

The networks are small, so training runs **on the CPU** (`device="cpu"`). The cost is the simulation, not the gradients. The GPU jobs are used for their 64 CPU cores. Four runs are packed into one 64-core job (`slurm/parallel.sbatch`, 16 environments each), and 8M steps take about 6–7 hours at that density.

New on 28 Nov: `--anneal KEY=START:END:STEPS` changes an environment setting linearly during training. It is checked every 50k steps, through the environment's new `set_cfg` method. It is used only by the curriculum.

### 10.3 Evaluation

- **eval_v2** (`svc/rl/eval_v2.py`): 150 episodes from fixed seeds 10000–10149, with fixed resets, the policy using its mean action. Every policy faces exactly the same 150 situations.
- Half the episodes are the full task from the tare; half are handovers.
- Reported:
  - the placed fraction;
  - right-tray accuracy: of the objects put on any tray, the share on the correct one;
  - the breakdown of failures.
- **Extra evaluations:**
  - force masking: the force input set to zero at test time;
  - unseen masses;
  - from-scratch evaluation of policies trained with the script;
  - videos of the last episodes of each run.
- **New on 28 Nov: servo errors at test time** (`svc/rl/eval_realism.py`). The same 150 episodes, with a servo error switched on that the policy never saw in training:
  - `backlash30`: gear backlash, 30 ms;
  - `hunt15`: PID oscillation, 15 mA;
  - `bias20`: current bias, 20 mA;
  - `stack`: the sensor-side errors of Wave A, plus backlash 10 ms and oscillation 5 mA.

  The bias and stack conditions are also run with estimator v3 (`_v3`). Results are in section 13.5.

### 10.4 Statistics

The unit of evidence is the **training seed**, not the episode. 150 episodes from one seed all come from one policy, so they are not independent evidence about the method.

The main test is a one-sided exact permutation test over seeds. Every way of splitting the 2n seed scores into two groups is listed, and p is the share of splits at least as extreme as the real one.

| Seeds per side | Smallest possible p |
|---|---|
| 3 vs 3 | 1 / 20 = 0.05 |
| 5 vs 5 | 1 / 252 = 0.004 |

This is why seeds 3 and 4 were added to the weight-sort matrix: with only 3 seeds, no result could ever do better than p = 0.05.

Supporting tests:

- Welch's t-test;
- Wilcoxon signed-rank test over tasks (LIBERO);
- Holm correction across conditions;
- hierarchical bootstrap (first over seeds, then over episodes) for intervals;
- McNemar's test on paired episodes, for force masking.

## 11. Imitation on the RL tasks: same demos, different sensors

**Why this exists.** PPO mixes two questions:

- Does the sensor carry the information?
- Can PPO learn to use it?

Imitation separates them. If every student sees the same demonstrations and differs only in its sensor, any gap between them is about information, not about how easy it is to learn.

### 11.1 How it works

1. **Teacher.** A privileged PPO policy does the task. By default this is the `oracle_plus` weight-sort policy, which sees the true wrench and the true mass (`svc/il/record_demos.py`).
2. **Logging every sensor at once.** At every control step, the recorder stores what each candidate sensor would have reported at that same moment:
   - the shared camera + proprioception part;
   - SVC's channel;
   - the true wrench and grip (a real F/T + tactile sensor);
   - the privileged extras;
   - raw current;
   - joint positions, for the Current as Touch history.
3. **Demos.** Successful teacher episodes only, from seeds 0–2999: 1284 demos for ViperX weight sorting.
4. **Students** (`svc/il/bc_v2.py`). One 3 × 256 MLP per sensor set, trained by behaviour cloning:
   - loss: mean squared error on the teacher's action;
   - Adam at 10⁻³, weight decay 10⁻⁵, cosine schedule;
   - input noise 0.01; inputs standardised.

   **The number of gradient steps is the same whatever the number of demos**, so small datasets are not under-trained.
5. **Evaluation** on the same 150 PPO evaluation episodes (seeds 10000–10149), with 3 or 5 student seeds.

The teacher's own score, 0.43 placed, is the ceiling: students cannot place more than the teacher would.

### 11.2 The seven tests

| Test | Question | Setup |
|---|---|---|
| A | With plenty of demos, which sensor is best? | All 1284 demos, 5 seeds |
| B | Which sensor needs the fewest demos? | 25, 50, 100, 200, 400 and 1284 demos, 3 seeds |
| C | Does it work on masses it never saw? | Lighter, heavier, and a narrower light/heavy gap at test time |
| D | Does SVC survive real-servo current errors? | Bias, lag, drift and stale reads switched on at test time only |
| E | Does force help hand grasping by imitation? | ViperX + LEAP and UR5e + LEAP |
| F | How fragile is a real F/T sensor? | White noise and an offset after taring added to the true wrench |
| G | Hand weight sorting by imitation | A hybrid teacher (a hand grasp policy plus a scripted push toward tray B), since no PPO policy learned it |

Results and what they mean are in section 13.4.

## 12. The LIBERO imitation pipeline: making contact visible

**In short:** LIBERO is a public benchmark of tabletop tasks for a simulated Franka Panda arm in robosuite (MuJoCo underneath). We use LIBERO-Object: 10 pick-and-place tasks with 50 human demonstrations each.

The question: if the estimated contact is **drawn into the camera images**, does an unchanged image-based imitation policy do better?

### 12.1 The five stages

1. **Log** (`svc/data/libero_replay.py log`). Replay every official demo from its recorded starting state, using its recorded actions. Every step, log the Panda's joint torques (its "current"), joint states and true contacts. For each replay, record whether it still succeeds and its largest position error against the recorded states. Failed replays are left out of every condition alike.
2. **Calibrate.** Fit the estimator's noise model from the contact-free parts of the logs.
3. **Estimate.** Run the SVC estimator offline over every logged step. For each contact group (left finger, right finger, hand), it gives P(contact), the contact point, its covariance and the force.
4. **Render.** For each input condition, write a copy of the demo file (HDF5) in which only the two camera images (agentview and eye-in-hand) are redrawn, or a state vector is appended. LIBERO's renderer returns images upside down, so the overlay is drawn on the flipped view and then flipped back.
5. **Train and evaluate** (`svc/libero_train.py`).
   - LIBERO's own trainer (`libero/lifelong/main.py`, multitask, BC-Transformer policy) runs unchanged on that dataset for 50 epochs.
   - Evaluation is **live**: the evaluation environment is replaced by `SVCRenderEnv`, which runs the online estimator on the Panda's torques and draws the condition into each image as the policy acts.
   - 20 episodes × 10 tasks = 200 per seed, 5 seeds.

### 12.2 The conditions

| Condition | What the policy gets | Question it answers |
|---|---|---|
| plain | Unchanged images | Baseline |
| markers | A dot on each finger, always | Does just highlighting the fingers help? |
| binary | The dot filled in when P(contact) > 0.5 | Is a contact on/off flag enough? |
| current_in_state | Raw current + residual appended to the state vector | Does the policy use current without drawing it? |
| ec2c | Commanded-minus-measured joint mismatch appended | A cheap stand-in for contact |
| **svc_point** | A 6 px blob at the estimated point, opacity 0.85 × P, plus a force arrow | Ours |
| svc_posterior | The full uncertainty ellipse (particle covariance + CRLB floor) | Does drawing the uncertainty help? |
| oracle | The true contact, drawn the same way at full opacity | The ceiling with perfect information |
| Controls | oracle on the fingers only, at 0.85 opacity, with smoothed force | Which drawing difference explains SVC vs oracle? |

### 12.3 Overlay drawing

`svc/render/overlay.py` draws the overlay:

- The 3D point is projected into the image with the camera's pinhole model.
- For the posterior, the covariance is projected as well: Σ₂D = J_π Σ J_πᵀ, where J_π is the Jacobian of the projection. It is drawn at 2σ (at least 2 px).
- The force arrow is 1 cm per N in the world, capped at 8 cm (and at 15 % of the image in the main sweep), drawn from the contact point.
- Each contact group has its own colour.
- svc_point uses a fixed 6 px blob rather than the ellipse.

### 12.4 The second architecture (ViLT)

To show the result is not specific to the BC-Transformer, the same three conditions (plain, svc_point, oracle) × 3 seeds are trained with LIBERO's ViLT policy (`bc_vilt_policy`, `svc/train_arch.py`, `slurm/train_arch.sbatch`).

ACT and Diffusion Policy were dropped, because porting them would need a LeRobot dataset conversion and new evaluation code.

Seeds 0 and 1 of every condition have finished, and seed 2 is running. The results are in section 16.2.

## 13. All results, explained

Each table is followed by what it means. Numbers are on held-out data: probe episodes 100–199 (100–159 for the servo-error waves) and RL seeds 10000–10149.

### 13.1 Contact estimation

| Robot | Detection F1 | False alarms | Location error (on detected steps) |
|---|---|---|---|
| ViperX 300 s | jaws 0.62–0.69, palm 0.76 | ≤ 2.6 % | 19–28 mm |
| LEAP hand | 0.94–0.96 | ≤ 2.6 % | 19–21 mm |
| Panda (LIBERO) | fingers 0.91–0.94, hand 0.35 | ≤ 2.6 % | 30–40 mm |

**What it means:**

- **The LEAP and the Panda detect well** because their contacts load many joints strongly. Each light LEAP finger has 4 joints close to the contact, and the Panda reports true joint torque.
- **The ViperX jaws are hard.** One gripper motor drives both jaws, and a touch on a jaw tip loads the arm joints only weakly, through long lever arms. The signal stays inside the friction uncertainty.
- **The Panda "hand" group is poor (0.35)** because, seen from the joints, a force on the hand body looks almost the same as a force on the fingers right next to it. The CRLB confirms this is a limit of the physics.
- **A 2 cm location error sounds large,** but it is about the size of a fingertip: enough to say which finger and which side.

| Check | Result | Meaning |
|---|---|---|
| Camera prior | Location error −25 to −53 % (ViperX 20.1 → 13.1 mm; LEAP 19.1 → 11.5; Panda 31.7 → 18.2) | Vision and current complement each other. Current says *that* there is a contact and roughly *where*; vision sharpens *where*. Cost: Panda finger false alarms rise from 0.5–0.7 % to 2.1 % |
| CRLB with motion | ViperX jaws 34 → 25 mm; LEAP thumb 31 → 17 mm | Moving during contact changes the Jacobian and adds information. Part of the location error comes from physics, not the algorithm |
| Delay (latency) | 12 ms for impacts, 32 ms for slow presses | Fast enough for 25 Hz control (40 ms period; the first edition said 20 Hz and 50 ms) |
| Wave A robustness | Lag, stale reads, k_t error, encoder offset: harmless. Current bias and load-dependent friction: harmful; palm false alarms up to 11.9 % with everything on | The estimator's weak spot is slowly changing offsets, which look like a constant outside force |
| Wave B severity ladder (new) | See the table below | Shows where each error starts to break detection |
| Wave C new effects (new) | See the table below | Backlash, PID oscillation and warm-up friction are mostly harmless |
| WidowX 250 s transfer | F1 0.72–0.78 | The method carries over to another arm with only its YAML file |
| Upper arm | Cannot be detected | Contacts near the base load too few joints; a known limit |
| Sensitivity sweep | F1 moves ≤ 0.017 (ViperX), ≤ 0.032 (LEAP) | Not tuned to a knife-edge |
| Learned-torque MLP baseline | Contact AUC 0.49 vs observer 0.96 (ViperX); 0.988 vs 0.969 (LEAP) | A learned torque model does not beat the physics on the ViperX, and is slightly better on the LEAP. The physics-based route is justified on the hard robot |

**Wave B: each servo error at two harsher levels** (ViperX, test episodes 100–159, estimator v1; summary in `report/review/wave_b_summary.json`). For reference, with no added error: jaw F1 0.62–0.63, palm F1 0.79, palm false alarms 3.2 %.

| Error switched on | Jaw F1 (left / right) | Palm F1 | Palm false alarms | Verdict |
|---|---|---|---|---|
| Noise ×2 / ×4 | 0.61, 0.62 / 0.52, 0.52 | 0.72 / 0.52 | 7.0 % / 28.3 % | ×2 is mild; ×4 hurts |
| Current lag 10 / 20 ms | 0.62, 0.63 / 0.61, 0.62 | 0.78 / 0.63 | 3.9 % / 13.9 % | 10 ms harmless; 20 ms hurts the palm |
| Stale reads 5 / 10 % | 0.62, 0.63 / 0.62, 0.63 | 0.79 / 0.79 | 3.4 % / 3.4 % | Harmless |
| Current bias 10 / 20 mA | 0.49, 0.48 / 0.40, 0.33 | 0.55 / 0.34 | 6.4 % / 10.1 % (jaws 14 % / 40 %) | Harmful, and gets worse fast |
| k_t drift 10 / 30 %/min | 0.66, 0.69 / 0.38, 0.39 | 0.53 / 0.30 | 21.1 % / 58.6 % | Harmful at these rates |
| Load-dependent friction 0.2 / 0.4 | 0.52, 0.49 / 0.26, 0.32 | 0.47 / 0.28 | 30.6 % / 58.2 % | The most harmful single error |
| Encoder offset 1° / 2° | 0.58, 0.62 / 0.57, 0.57 | 0.79 / 0.76 | 3.8 % / 5.6 % | Detection fine; location error grows (jaws 36–38 → 53–55 mm) |
| Mid stack (all at the lower level) | 0.38, 0.31 | 0.27 | 53.5 % | Breaks detection |
| High stack (all at the higher level) | 0.17, 0.18 | 0.19 | 82.6 % | Breaks detection |

**What Wave B means.** Errors that only delay or drop readings (lag up to 10 ms, stale reads) do not matter. Errors that add a slowly changing offset to the current do matter: bias, torque-constant drift and load-dependent friction. Each one looks to the estimator like a constant outside force. This is the same weak spot Wave A found, now with its size measured. The stacks are deliberately far beyond a healthy servo.

**Wave C: effects the first model left out** (same episodes; `report/review/wave_c_summary.json`).

| Error switched on | Palm F1 | Palm false alarms | Jaw F1 (mean) | Palm location error |
|---|---|---|---|---|
| None | 0.79 | 3.2 % | 0.63 | 19.2 mm |
| Gear backlash 10 ms | 0.79 | 3.2 % | 0.63 | 19.3 mm |
| Gear backlash 30 ms | 0.79 | 3.3 % | 0.63 | 19.8 mm |
| PID oscillation 5 mA | 0.79 | 3.3 % | 0.64 | 20.0 mm |
| PID oscillation 15 mA | 0.74 | 3.5 % | 0.63 | 20.4 mm |
| Warm-up friction +100 %/min | 0.79 | 3.3 % | 0.63 | 20.0 mm |
| Warm-up friction +300 %/min | 0.78 | 3.5 % | 0.63 | 20.5 mm |
| Everything from Waves A and C together | 0.54 | 14.9 % | 0.59 | 22.0 mm |

**What Wave C means.** The three effects that the first edition called "most likely surprises on hardware" barely matter on their own:

- **Backlash** changes nothing. It only zeroes the current for a few milliseconds when the torque changes direction.
- **PID oscillation at 15 mA** lowers palm F1 from 0.79 to 0.74. The observer's filter removes most of an 8 Hz wobble.
- **Warm-up friction** is followed by the online friction learning.

Only when everything is stacked together does detection degrade: palm F1 0.54, false alarms 14.9 %.

### 13.2 Software F/T and weighing

| Quantity | Result |
|---|---|
| ViperX object weight | 17–38 g error |
| ViperX grip force | within ±0.06 N |
| ViperX jaw contact F1 (pick-and-place) | 0.98–0.995 |
| LEAP pick-and-place | 40 / 40 placed, weight error 20–70 g |
| LEAP per-finger force | **Not accurate:** F1 0.48–0.86, errors up to 14 N |

**What it means.**

- **Weighing works** because the weight is a slow, large, vertical force, read in a still pose after taring. That is the ideal case for the observer.
- **Per-finger force on the LEAP fails** because a straight finger's Jacobian is nearly singular. The finger cannot feel force along its own length, and inverting the Jacobian amplifies the noise (capped by λ = 3 × 10⁻⁴ at about 29 N per N m).

Per-finger force is not claimed anywhere.

### 13.3 LIBERO-Object imitation (BC-Transformer, 5 seeds × 200 episodes)

| Policy input | Success |
|---|---|
| Plain image | 0.719 |
| Markers, current-in-state, binary, ec2c | 0.65–0.77 |
| Perfect contact (full oracle) | 0.804 ± 0.094 |
| Perfect contact, fingers only | 0.898 |
| **SVC point estimate** | **0.914 ± 0.025** |

- **SVC vs plain:**
  - p = 0.004, the smallest possible with 5 vs 5 seeds;
  - it survives Holm correction over 7 conditions;
  - every SVC seed is above every plain seed;
  - Wilcoxon over the 10 tasks gives p = 0.002.
- **Cross-sensor tests:**
  - trained on SVC and tested with perfect contact drawn: 0.914 → 0.911;
  - trained on perfect contact and tested with SVC: 0.804 → 0.721;
  - removing the overlay at test time costs 0.52–0.59.
- **Noise-matched oracle** (perfect contact with SVC-like noise added): this removes the swap loss, but it stays at 0.80.

**What it means:**

- **Drawing contact helps a lot:** +0.195 in absolute success. The policy really uses the overlay, since removing it at test time costs more than half the success.
- **"SVC beats perfect contact" (0.914 vs 0.804) is the tempting reading, and it is wrong.** The controls show why. The full oracle also draws the Panda *hand* group, which touches in 22 % of frames, while SVC detects it in only 6 %. Those extra hand blobs distract the policy. Drawn on the fingers only, perfect contact scores 0.898, statistically the same as SVC (p = 0.69).
- **The honest claim** is that SVC matches perfect contact drawn the same way.
- **The benefit comes from *where* and *how hard*,** not from highlighting the fingers, because markers and binary flags do not help.
- **Putting current into the state vector does not help either.** The policy cannot pull contact out of raw numbers, but it can from a picture.

### 13.4 Imitation on ViperX weight sorting (same demos, different sensors)

**A. All 1284 demos, 5 seeds** (placed / right tray):

| Sensor | Placed | Right tray |
|---|---|---|
| Blind | 0.29 | 0.71 |
| Raw current | 0.32 | 0.75 |
| Current as Touch | 0.35 | 0.89 |
| Real F/T + tactile | 0.42 | 0.98 |
| **SVC** | **0.41** | **0.99** |
| SVC with history | 0.43 | 0.98 |
| Privileged | 0.43 | 0.99 |

The teacher's ceiling is 0.43 placed. SVC beats blind, raw current and Current as Touch at p ≤ 0.008. SVC vs F/T: p = 0.74.

**Meaning:** with enough demos, SVC carries the same information as a real F/T sensor. Raw current and Current as Touch carry some of it (they beat blind), but a model is needed to turn current into weight.

**B. Fewer demos** (right tray, 3 seeds):

| Demos | blind | Current as Touch | real F/T | SVC | SVC with history | privileged |
|---|---|---|---|---|---|---|
| 25 | 0.52 | 0.60 | 0.71 | 0.96 | 0.98 | 0.98 |
| 50 | 0.46 | 0.69 | 0.89 | 0.98 | 0.99 | 0.99 |
| 100 | 0.59 | 0.77 | 0.97 | 0.95 | 0.98 | 0.99 |
| 400 | 0.72 | 0.85 | 0.99 | 0.99 | 0.99 | 0.99 |

**Meaning:** SVC hands the policy the mass m̂ directly, so the policy only has to learn one threshold on one number. A raw wrench makes the policy learn which component, in which pose, means weight, and that takes more data. With 25 or 50 demos, SVC beats a real F/T sensor (p = 0.05, the smallest possible with 3 seeds). From 100 demos on, the F/T catches up.

**C. Unseen masses.**

- On lighter or heavier objects than in training, SVC ≈ F/T (0.97–1.00).
- With a narrower light/heavy gap: SVC 0.92, SVC with history 0.96, F/T 0.98, Current as Touch 0.57, blind 0.56.
- SVC gets a little worse as the two classes approach its 17–38 g weighing error.

**D. Real-servo current errors at test time** (right tray).

- With all errors switched on together: SVC with history 0.98, SVC 0.93, raw current 0.76, Current as Touch 0.69.
- Current bias ×3 is the weak spot: SVC 0.87, SVC with history 0.89.
- History helps because a bias is constant, and a history lets the policy compare the force before and after the lift.

**E. Hand grasp by imitation.** Every sensor set scores 0.59–0.63, blind included. Force does not help hand grasping here.

**F. Real F/T sensor faults** (SVC stays at 0.99):

- white noise up to 1 N barely matters (0.98);
- an offset after taring: 0.5 N → 0.96, 1 N → 0.73, 2 N → 0.60.

A real F/T sensor that drifts by 1 N after taring loses to SVC, which re-estimates its own bias every episode.

**G. Hand weight sort by imitation.** Every sensor set places about 0.43, with 0.86–0.91 right tray; blind 0.89. This is a tie, and not a force test: the heavy objects make the position-controlled fingers sag, and every policy can see that in the joint positions.

### 13.5 PPO results

**Every task, seeds 0–2** (placed, per seed):

| Task / robot | blind | current | cat | oracle | svc |
|---|---|---|---|---|---|
| Grasp, ViperX gripper | .53 .56 .55 | .51 .47 .55 | – | .43 .53 .47 | .49 .47 .55 |
| Grasp, ViperX + LEAP | .00 .01 .00 | .00 .00 .51 | – | .59 .00 .63 | .63 .00 |
| Grasp, UR5e + LEAP | .00 .00 .00 | .45 .00 .57 | .13 | .00 .00 .37 | .00 .00 .00 |
| Weight sort, hands | 0 everywhere | | | | |

**ViperX weight sorting, 5 seeds (the main RL result):**

| Sensor | Placed per seed | Placed | Right tray | p (SVC better) |
|---|---|---|---|---|
| Blind | .18 .24 .12 .00 .00 | 0.11 ± 0.11 | 0.34 ± 0.33 | 0.004 |
| Raw current | .00 .00 .17 .21 .03 | 0.08 ± 0.10 | 0.26 ± 0.27 | 0.004 |
| Current as Touch | .00 .00 .25 .00 .23 | 0.10 ± 0.13 | 0.23 ± 0.31 | 0.004 |
| Real F/T + tactile | .12 .09 .01 .03 .20 | 0.09 ± 0.07 | 0.39 ± 0.07 | 0.004 |
| **SVC** | **.41 .33 .45 .37 .43** | **0.40 ± 0.05** | **0.97 ± 0.03** | – |
| SVC, 10-step history | .31 .34 .21 .00 .37 | 0.25 ± 0.15 | 0.78 ± 0.43 | 0.020 |
| Privileged (true force + mass) | .41 .32 .43 .46 .45 | 0.41 ± 0.06 | 0.97 ± 0.05 | 0.71 |
| SVC basic (3 seeds) | .00 .06 .11 | 0.06 ± 0.05 | 0.40 ± 0.46 | 0.018 |

**What it means:**

- **Every SVC seed (0.33–0.45) beats every seed of every baseline** (best 0.25). p = 0.004 is the smallest possible with 5 vs 5.
- **SVC equals the privileged ceiling** (0.40 vs 0.41), so nothing is left on the table for this task.
- **Why the real F/T sensor loses in PPO but ties in imitation:** the information is the same (imitation proves it), so the PPO gap is about how easy it is to learn. SVC gives the policy m̂, one number that crosses a threshold. The raw wrench mixes weight with grip, inertia and pose, and PPO with this budget does not find the mapping. This explanation is untested, but `svc_basic` (the wrench without m̂) failing too supports it.
- **Part of the gap is reliability.** Baselines collapse to 0 on some seeds (blind 2 of 5, Current as Touch 3 of 5); SVC learned on 5 of 5.
- **Grasping on the ViperX is a tie** (blind 0.55). Untested explanation: the gripper servo's 2–4 N squeeze rarely breaks the objects, so the main thing force could add is feeling the touchdown, and that alone does not move the score.
- **LEAP grasps are seed luck:** each run either learns or does not, for every sensor set. SVC scored 0 on all three UR5e + LEAP seeds. Force masking on the LEAP seeds that did learn drops them to ≤ 0.16 (McNemar p < 10⁻¹⁵), so those policies do use force.
- **Unseen masses** (PPO, SVC): right tray 0.94–1.00 for lighter or heavier objects; 0.77–0.80 for a narrower gap.

**Peg insertion v2, 3 seeds (new; share of episodes with the peg inserted).** A plain number is a finished evaluation; `*` is the latest training value of a run that is still training or not yet evaluated.

| Sensor | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| **SVC** | **0.98** | **0.97*** | **0.97*** |
| Real F/T + tactile | 0.99 | 0.99* | 0.00 |
| Current as Touch | 0.97 | 0.00* | 0.43* |
| Raw current | 0.00* | 0.98 | 0.00 |
| Blind | 0.45 | 0.41* | 0.00* |

**What it means:**

- **SVC is the only sensor that works on all three seeds.** Every other sensor fails completely on at least one.
- **When a run does learn, the F/T sensor, Current as Touch and raw current are as good as SVC** (0.97–0.99). So, as in weight sorting, SVC's advantage here is reliability, not a higher peak.
- **Without force, the policy jams the peg in about 58 % of episodes.**
- Two SVC seeds and several baselines still lack a final evaluation. The `peg-v2` resume job (36575) is queued, and a permutation test waits for those evaluations.

**Trained policies under servo errors they never saw** (new; weight sort, 5 seeds × 150 episodes, placed):

| Policy | No error | Backlash 30 ms | PID oscillation 15 mA | Bias 20 mA | Bias 20 mA, estimator v3 | All together | All together, v3 | No error, v3 |
|---|---|---|---|---|---|---|---|---|
| **SVC** | **0.40** | **0.40** | **0.40** | **0.29** | **0.30** | **0.35** | **0.37** | **0.37** |
| SVC, 10-step history | 0.25 | 0.21 | 0.26 | 0.20 | 0.19 | 0.25 | 0.28 | 0.25 |
| Current as Touch | 0.10 | 0.10 | 0.10 | 0.07 | 0.07 | 0.07 | 0.07 | 0.10 |
| Raw current | 0.08 | 0.09 | 0.08 | 0.07 | 0.07 | 0.07 | 0.07 | 0.08 |

Peg insertion v2, Current as Touch seed 0 (the only finished peg policy tested so far): 0.97 with no error (backlash 0.97, oscillation 0.97), 0.82 with a 20 mA bias, and **0.06 with all errors on**. The SVC peg policies have not been tested yet, because they are still training.

**What it means:**

- **SVC policies ignore backlash and PID oscillation completely.**
- **A 20 mA bias costs about a quarter of the successes** (0.40 → 0.29). With everything on, SVC keeps 0.35.
- **SVC stays three to four times ahead of the current-based baselines in every condition.**
- **Estimator v3 wins back almost nothing under bias** (0.29 → 0.30), and costs a little with no error (0.40 → 0.37), because the policies were trained on v1's outputs.
- **The Current as Touch peg policy collapses under the full stack** (0.97 → 0.06). Raw-current inputs can be brittle when the current changes in ways the training never showed.

**RL from scratch at 30M steps (new; ViperX weight sort, no scripted start and no plan):**

| Sensor | Seed 0 (30M) | Seed 2 (30M) | What it does |
|---|---|---|---|
| SVC | 0.00 placed | (svc seed 2 not run in this chain) | Reaches and grips, but crushes the object in 83 % of episodes |
| Blind | 0.00 | 0.00 | Times out (71 % at seed 0, 97 % at seed 2) |
| Real F/T + tactile | 0.00 | 0.00 | Times out (seed 0); crushes or loses the object (seed 2) |
| Current as Touch | 0.01 | 0.00 | Mostly loses, crushes or times out |

Seed 1 is in its first segment (about 2M steps, nothing placed).

**What it means:** with the 11-26 settings, nothing learns the full task from nothing, whichever sensor it has, even the perfect one. Reaching, grasping and carrying from a cold start is too long a task for this budget and reward. The reverse curriculum (section 9.6) is the next attempt.

### 13.6 Negative results kept on record

| Tried | Result |
|---|---|
| Active-probe RL (moving to sharpen the location) | Probing poses only 0–16 % better than random on the CRLB |
| Learned likelihood head | Overfits; not used |
| LEAP grip calibration | Worse; switched off |
| Free Cartesian gripper RL | 0 / 15 seeds |
| Wipe and LEAP weight-sort RL | Nothing learned by any sensor set |
| Guarded force channel v2 | Doubled the UR5e payload error; dropped |
| Estimator v2 guards (friction gate, particle hold) | No gain; v1 kept |
| Reward-variant and SAC chains | Cancelled: single seeds on cells where even the oracle showed no gain |
| RL from scratch, 30M steps (new) | 0 placed for every sensor (section 13.5) |
| Estimator v3, online bias learning (new) | Only a small gain under bias; not adopted (section 13.7) |

### 13.7 Estimator v3: learning the current bias online (new, 28 Nov)

**The idea.** Bias is the weak spot (Waves A and B, test D). `svc/estimator/svc_estimator_v3.py` adds a constant bias column to the online friction learning (`FrictionBiasID`). The bias is then learned in the same contact-free moments as the friction.

**The test.** v1, v2 and v3 were run on the same ViperX test episodes 100–139, on clean data and on six error conditions (`slurm/audit_v3_login.sh`, results in `report/review/audit_v3/*.json`). Detection F1, left jaw / palm / right jaw:

| Condition | v1 | v3 | Change |
|---|---|---|---|
| Clean | 0.667 / 0.811 / 0.619 | 0.671 / 0.813 / 0.606 | none |
| Wave A bias | 0.633 / 0.694 / 0.574 | 0.636 / 0.698 / 0.563 | none |
| Wave B bias 10 mA | 0.514 / 0.547 / 0.453 | 0.530 / 0.553 / 0.457 | +0.01–0.02 |
| Wave B bias 20 mA | 0.407 / 0.350 / 0.296 | 0.426 / 0.373 / 0.288 | +0.02 on two groups; false alarms still about 43 % |
| Wave A, everything on | 0.627 / 0.633 / 0.600 | 0.650 / 0.683 / 0.577 | palm +0.05; palm false alarms 12.3 → 7.4 % |
| Wave B mid stack | 0.355 / 0.280 / 0.307 | 0.357 / 0.302 / 0.289 | none |
| Wave B high stack | 0.149 / 0.195 / 0.171 | 0.146 / 0.194 / 0.170 | none |

v2 is within ±0.01 of v1 everywhere.

**What it means.** Learning the bias only when nothing is touching helps a little, most clearly on the Wave A "everything on" case (palm false alarms nearly halved). It does not fix a large bias: at 20 mA, false alarms stay around 43 %. The likely reason is that a bias the size of a contact force cannot be told apart from a long contact in the moments the estimator believes are contact-free.

v1 stays the estimator for every result. Better fixes are listed in section 18.1.

## 14. Cause and effect: what drives each result

This section links every outcome to its cause, and says how strong the evidence is.

- **"Tested"** means an experiment isolated the cause.
- **"Inferred"** means the explanation fits the data but was not isolated.

| Observation | Cause | Evidence | Strength |
|---|---|---|---|
| Current reveals contact at all | Position servos must push back against any outside force; gravity feed-forward covers only the empty robot | The observer residual tracks the true outside torque; F1 up to 0.96 | Tested |
| ViperX jaws detect worse (0.62–0.69) than LEAP fingers (0.94–0.96) | Jaw-tip forces load the arm through long lever arms, below the friction uncertainty; the LEAP joints sit right at the finger | CRLB per group; palm (larger forces) 0.76 | Tested (CRLB) |
| Friction learning is necessary | Coulomb friction varies 0.5–2 × and is the largest nuisance at low speed | Learned elbow friction correlates 0.98 with the truth; its effect on F1 alone is not isolated in this manual | Tested |
| Current bias is the weak spot | A constant offset looks exactly like a constant outside force | Wave A: palm false alarms up to 11.9 %; Wave B: bias 20 mA gives jaw false alarms around 40 %; test D: bias ×3 gives 0.87; PPO policies 0.40 → 0.29 | Tested |
| k_t drift and load-dependent friction also hurt (new) | Both change the current slowly in proportion to load, which also looks like a steady outside force | Wave B: palm false alarms 21–59 % | Tested |
| Backlash, PID oscillation and warm-up friction barely matter (new) | Backlash zeroes the current only briefly; the observer filter removes an 8 Hz wobble; friction learning follows slow friction changes | Wave C: palm F1 0.74–0.79 vs 0.79; PPO policies unchanged | Tested |
| Online bias learning (v3) helps only a little (new) | A bias the size of a contact force is hard to separate from a long contact in "contact-free" moments | Audit v3: +0.02 F1 at 20 mA; false alarms still about 43 % | Inferred |
| The SVC overlay helps LIBERO (+0.195) | The policy uses where, and how hard, the fingers touch | Removing the overlay costs 0.52–0.59; markers and binary flags do not help | Tested |
| The full oracle scores below SVC (0.804 vs 0.914) | The oracle draws the hand group in 22 % of frames, SVC in 6 %; the extra blobs distract | Fingers-only oracle 0.898 ≈ SVC (p = 0.69) | Tested |
| SVC wins PPO weight sort | m̂ turns weight into one number that is easy to threshold | svc_basic (no m̂) 0.06; privileged mass ties SVC | Tested (ablation) |
| The real F/T loses in PPO but ties in imitation | Same information, but harder for PPO to learn from a raw wrench | Imitation test A (0.98 vs 0.99) | Inferred |
| SVC beats F/T with few demos | m̂ needs fewer examples to learn than a raw wrench | Test B, p = 0.05 at 25 and 50 demos | Tested (same cause as above) |
| SVC beats a drifting F/T | SVC re-tares and re-fits its bias every episode; the F/T offset persists | Test F | Tested |
| Hand weight sort ties by imitation | The weight shows up as finger sag, which is visible in the joint positions | Blind 0.89 right tray | Inferred |
| Hand RL learns nothing on weight sort and wipe | Exploration: 16 hand joints plus arm residuals, and success is rare | 0 for every set, including the oracle | Inferred |
| LEAP grasp is seed luck | Whether a run finds a stable grasp early decides everything | The same set gives 0.00 or 0.6 across seeds | Inferred |
| Peg v1 can be solved blind | A ±5 mm hole, 12 s and a small time cost let a blind spiral search succeed | Blind 0.96 | Tested (v2 changes only these) |
| Peg v2 needs force | ±12 mm hole, 8 mm camera noise, 8 s, costly time, jamming at 15 N | Blind 0.00–0.45 with about 58 % jams; sensors that learn reach 0.97–0.99 | Tested, 3 seeds (some still training) |
| SVC is the only sensor that works on every peg v2 seed (new) | Same reliability pattern as weight sorting: the baselines sometimes settle on failing | Every other set has at least one seed at 0.00 | Tested, final evaluations pending |
| From-scratch RL stays at 0 (updated) | Reaching, grasping and carrying from nothing is a long task with no intermediate success | 0 placed at 30M steps for every sensor; SVC grips but crushes 83 % | Inferred; curriculum queued |

## 15. How SVC compares with other work

**SVC's position.** It is the only approach in this list that:

- works from hobby-servo current;
- models the physics explicitly;
- reports the location, force and mass **and how uncertain each one is**;
- is tested as an input to both imitation and RL policies.

Its main disadvantage against every hardware approach is that it has never run on a real robot.

| Approach | Signal | Model or learned | Outputs | Tested with learned policies | How SVC compares |
|---|---|---|---|---|---|
| Wrist F/T sensor + tactile skin | Dedicated sensors | Direct measurement | Wrench, contact forces | Widely | Ties it in imitation with enough demos. Beats it with ≤ 50 demos, when it drifts ≥ 1 N, in PPO weight sorting, and in reliability across peg v2 seeds. Needs no extra hardware |
| Momentum observer (Haddadin, De Luca, Albu-Schäffer 2017) | Joint torque or current | Model | Outside joint torque, collision detection | No | SVC's first stage; SVC adds friction learning, localisation, mass and uncertainty |
| Contact Particle Filter (Manuelli and Tedrake, IROS 2016) | Joint torque sensors | Model | Contact location on the surface | No | Same idea for localisation; SVC works on noisy hobby-servo current with unknown friction, and adds the CRLB analysis |
| Multi-contact localisation and force identification (2023; author list to be verified) | Proprioception, industrial arms | Model | Several contact points and forces | No | SVC handles several contact groups (Gibbs sweeps), on cheap servos |
| Contact localisation without torque sensing (Liang and Kroemer, ICRA 2021) | Proprioception, arms in motion | Learned | Contact location | No | Our learned-torque baseline lost to the physics on the ViperX (AUC 0.49 vs 0.96) |
| **Current as Touch** (Ma, Yao, Wei, Li, Szafir, Ding, 2026) | Raw current + joint positions, 10-step history | Learned end to end (ACT policy) | Nothing explicit | Imitation on dexterous hands | The closest competitor. We rebuilt its input recipe as `cat`. SVC beats it: imitation 0.99 vs 0.89 right tray (p ≤ 0.008); PPO 0.97 vs 0.23; robustness 0.93 vs 0.69; trained policies under servo errors 0.35 vs 0.07 placed. We did not use their hardware or their ACT network |
| Visible Touch (2026; author list to be verified) | Tactile sensor | Rendering | Tactile reading drawn into the image | Visuomotor policies | The same "draw it into the image" idea, but from a real tactile sensor; SVC draws an estimate from current |
| Visual force prediction (2026; to be verified) | Camera | Learned | Force from images | Yes | Needs the contact to be visible; SVC works behind the object |
| Vision–torque fusion (2026; to be verified) | Camera + joint torque | Learned fusion | Policy features | Yes | Fuses inside the network; SVC keeps an explicit estimate that can be inspected |

**Numbers from other papers.** The Current as Touch paper reports 41.7 % stable grasps at an out-of-range load on its hardware. That number cannot be compared with ours (different robot, task and policy). So the comparison above uses only our rebuild of its input recipe, trained under identical conditions.

## 16. Running now (as of 29 Nov, evening)

**In short:** all the login-node tests have finished:

- Wave B;
- Wave C;
- the estimator v3 audit;
- the servo-error tests on trained policies.

Their results are in section 13. What is still running or queued is GPU training. Only one GPU job of ours runs at a time per queue, so the jobs run one after another.

The first edition's version of this section (27 Nov, 13:07) is kept in full in section 16.5.

### 16.1 Peg insertion v2 (does a second RL task need force?)

All five sensor sets × 3 seeds have been trained to between 6M and 8M steps. The table is in section 13.5. Job 36564 finished. Job 36575 (resume svc seed 0 and blind seed 0) is queued, and so are the final evaluations of the runs marked `*`.

### 16.2 Second imitation architecture (ViLT)

Seeds 0 and 1 of every condition are finished (jobs 36576–36581, 50 epochs). Plain seed 2 is running (job 36582), and svc_point and oracle seed 2 are queued (36583, 36584).

Results: LIBERO-Object success, averaged over the 10 tasks, 20 episodes each.

| Condition | Seed 0 | Seed 1 | Mean so far |
|---|---|---|---|
| Plain image | 0.46 | 0.48 | 0.47 |
| **SVC point** | **0.75** | **0.86** | **0.80** |
| Perfect contact (full oracle) | 0.94 | 0.96 | 0.95 |

**What it means, so far.**

- Drawing SVC's contact into the image helps a second, quite different architecture a lot: about +0.33, so the LIBERO result is not specific to the BC-Transformer.
- Unlike the BC-Transformer, ViLT does better with perfect contact than with SVC (0.95 vs 0.80). It also starts much lower without any overlay (0.47 vs 0.72).
- With two seeds, no test is possible yet (with 3 vs 3 the smallest p is 0.05). The fingers-only oracle control was not run for ViLT, so we cannot yet tell whether the hand-group effect from section 13.3 plays a part here.

The report must say plainly: on ViLT, SVC helps but does not match perfect contact.

### 16.3 RL from scratch (no scripted reach)

- **The 26 Nov settings** (`train_replay=False`, 30M steps in three 10.5 h segments):
  - seed 0 and seed 2 (blind, oracle, cat) finished with 0 placed (section 13.5);
  - seed 1 is in its first segment (job 36568 running; 36569 and 36570 queued).
- **Reverse curriculum** (new on 28 Nov): svc, blind, oracle and cat on seeds 0 and 1.
  - Settings: 20M steps; the share of episodes starting from a scripted handover (with no plan) falls from 0.8 to 0 by 12M steps; evaluation always starts from the ready pose.
  - Jobs 36587–36590 are queued on the gpu partition and have not started.
  - Command file: `outputs/cmds/next_runs_1128.sh`. Runs will appear as `data/rl_tasks/weight_sort/vx300s/*-scratchhandover0.8-trainreplayFalse_s*/`.

At the current queue speed, these may not finish before the deadline.

### 16.4 What finished on 27–29 Nov

| Test | Where it ran | Result |
|---|---|---|
| Wave B, 16 variants × 60 episodes | login node | Section 13.1 |
| Wave C, 7 variants × 60 episodes | login node (`slurm/wave_c_login.sh`) | Section 13.1 |
| Estimator v3 audit, 7 conditions | login node (`slurm/audit_v3_login.sh`) | Section 13.7 |
| Servo errors on trained policies | login node (`slurm/eval_realism_login.sh`) | Section 13.5 |
| ViLT seeds 0–1 | gpu-h100 | Section 16.2 |
| From scratch, seeds 0 and 2 | gpu | Section 13.5 |

### 16.5 The first edition's status (as of 27 Nov, 13:07), kept for the record

At that point, four experiments from the "roads not taken" list were running. The numbers were interim and came from training logs unless marked as evaluated.

**Peg insertion v2 at that time:**

| Sensor | Seed 0 | Seed 1 (in training) |
|---|---|---|
| Real F/T + tactile | 0.99 inserted (evaluated) | 0.99 at 2.8M steps |
| SVC | 0.97 at 6.1M steps (resume queued) | 0.96 at 2.2M |
| Current as Touch | 0.97 inserted (evaluated) | 0.00, loses the peg every episode, at 2.4M |
| Blind | 0.42, 58 % jammed, at 7.4M (resume queued) | 0.36, 63 % jammed, at 2.4M |
| Raw current | queued (job 4 of 4) | queued |

The reading then:

- The task now needs force. Blind policies jammed more than half the time, and every sensor that learned inserted at 0.96 or better.
- SVC was level with the real F/T sensor, not ahead of it.
- One Current as Touch seed had failed to learn, repeating the reliability pattern from weight sorting.
- Three seeds per set were needed before any test. Peg training is slower than weight sorting, so runs that missed 8M steps in 10.5 h were resumed.

**ViLT at that time.** The first attempt (3 runs sharing one H100) reached only epoch 37 of 50 in 12 h and was stopped before evaluation. It was split into 9 single-run jobs (plain, svc_point, oracle × 3 seeds), queued behind the peg and from-scratch jobs.

**From scratch at that time:**

| Sensor (seed 0) | Steps so far | Placed | What it did |
|---|---|---|---|
| SVC | 3.4M | 0.00 | Reaches and closes on the object; 85 % of episodes end crushed |
| Blind | 4.8M | 0.00 | Times out in every episode |
| F/T + tactile | 4.4M | 0.00 | Times out in every episode |
| Current as Touch | 5.0M | 0.00 | Times out in every episode |

The reading then: nothing placed yet. SVC was the only policy that had learned to reach and grasp, but it squeezed too hard. The plan was to check again at the end of the first segment (about 13M steps), and to ask before spending the remaining segments if everything was still at 0.

**Wave B at that time.** 7 effects at two harsher levels each (14 variants):

- noise ×2 and ×4;
- lag 10 and 20 ms;
- stale reads 5 and 10 %;
- bias 10 and 20 mA;
- k_t drift 10 and 30 %/min;
- load friction 0.2 and 0.4;
- encoder offset 1° and 2°.

Plus a mid and a high stack of all of them, on ViperX probe episodes. It was running on the login node, with about 120 of 408 estimation commands done and roughly 3–4 hours to go. Its purpose was to show where each effect starts to break detection, extending Wave A's single level per effect.

## 17. Critic's questions and answers

These are the questions a reviewer, examiner or sceptical colleague is most likely to ask, grouped by topic, each with an answer you can defend. Answers that changed with the new results say so.

### 17.1 Simulation and realism

1. **Everything is simulated. Why should anyone believe this works on a real robot?**
   - It is not proven, and the report says so.
   - What the simulation does guarantee: the estimator never sees the true robot, only a randomised one (friction 0.5–2 ×, k_t ±10 %, mass ±10 %, noise 0.5–2 ×).
   - Real-servo faults were injected and measured: bias, lag, drift, stale reads, load friction and encoder offset, and now also backlash, PID oscillation and warm-up friction.
   - The plan for bringing up the hardware is section 10 of the technical report.
2. **Is your servo model realistic?**
   - It models the main effects: the k_t conversion, rounding at the real register step (2.69 mA), Gaussian noise, and optional lag, bias, drift and stale packets.
   - **Updated:** gear backlash, the servo's internal PID oscillation and temperature-dependent friction are now modelled and tested (Wave C). On their own, none of them changes detection much (section 13.1).
   - Still not modelled: back-EMF effects on current at speed, and the true shape of a real servo's PID response (Wave C uses a simple sine wave).
3. **MuJoCo contacts are soft and penalty-like. Does that inflate the results?**
   - MuJoCo uses a soft-constraint contact model. SVC measures the force the robot actually receives, whatever produced it, so the estimator is not tied to MuJoCo's contact model.
   - Grasp stability and crushing thresholds are tied to it, and those affect the RL tasks, not the estimator.
4. **Why are the Menagerie servo gains so soft, and does gravity feed-forward cheat?**
   - The Menagerie gains are tuned for simulation stability, not to match a Dynamixel.
   - Feed-forward uses only the nominal empty robot: exactly what a real controller could compute. It uses no true or randomised quantity.
5. **The Panda's "current" is commanded torque. Is the LIBERO result about hobby servos at all?** No, and the report says so. LIBERO tests the *visible contact* idea on a torque-controlled arm. The hobby-servo claims rest on the ViperX and LEAP results.
6. **Did domain randomisation cover the real gap?**
   - Partly. The ranges are generous for friction and k_t, but nothing guarantees a real XM540 lies inside them.
   - **Updated:** Wave B measured how far beyond the ranges the estimator holds up:
     - noise ×2, lag 10 ms and stale reads are fine;
     - a 10 mA bias, k_t drift of 10 %/min, or load friction of 0.2 already cut palm F1 to about 0.5.

     Those three are what to measure first on a real servo.
7. **(New) Did you check the timing?** Yes. On 28 Nov we found that the labels "200 Hz / 20 Hz" are really 250 Hz / 25 Hz in the code, because of how a rounding works. Every run used the same timing, so no comparison changes. This manual uses the true values.

### 17.2 The estimator

8. **Why an estimator built on physics instead of learning everything end to end?** Three reasons:
   - it needs no force-labelled data from the real robot;
   - it gives an uncertainty;
   - on the hard robot (ViperX), a learned torque model scored AUC 0.49 against the observer's 0.96.
9. **Why the momentum observer, and not inverse dynamics with accelerations?** Accelerations from rounded encoder readings are extremely noisy. The observer needs only q̇, and it integrates instead of differentiating.
10. **Why K = 40 /s?** It is a trade-off between delay (a 25 ms time constant) and noise. It was tuned on episodes 50–99 and confirmed by the sensitivity sweep (F1 changes ≤ 0.017).
11. **How do you know the friction learning is not absorbing real contact forces?**
    - It updates only on steps believed contact-free (low P(contact)), outside the stiction band, away from joint limits, and only when its covariance is small.
    - With about 8 s of memory (10 s in the first edition's timing), a short contact cannot be absorbed.
12. **The friction cone assumes μ = 0.6. What if the real μ is different?**
    - A wrong μ changes which forces count as possible.
    - A lower real μ is safe, because the true forces stay inside the assumed cone.
    - A higher one can rule out true sideways forces. 20 % of push probes deliberately pull or shear outside the cone, to measure this failure mode.
13. **Is the Hill-curve P(contact) a calibrated probability?** No. It is a score that rises with the evidence, with a threshold tuned on episodes 50–99. Conformal calibration was considered and not done.
14. **Why does the location error stay around 2 cm?**
    - Partly physics: the CRLB shows that, from joint torques alone, nearby points on the same link are hard to tell apart.
    - Moving during contact lowers the bound (ViperX jaws 34 → 25 mm).
    - A camera prior lowers the actual error by 25–53 %.
15. **Can it handle two contacts at once?** Across contact groups, yes (Gibbs sweeps). Two contacts on the same group, no: each group carries one contact guess.
16. **Why can't contacts on the upper arm be detected?** Contacts near the base load only one or two joints, so the residual cannot locate, or even reliably detect, them. This is a known limit of sensing at the joints.
17. **(New) You know bias is the weak spot. Did you try to fix it?**
    - Yes. Estimator v3 learns a constant bias online.
    - It helps a little (palm false alarms 12.3 → 7.4 % with all Wave A errors on), but it does not fix a large bias (20 mA: false alarms still about 43 %), and it barely moves the trained policies (0.29 → 0.30).
    - The next fixes are in section 18.1.

### 17.3 Imitation (LIBERO)

18. **Your SVC overlay beats perfect contact. Isn't that suspicious?**
    - Yes, and it was investigated. The full oracle also draws the Panda hand group, in 22 % of frames (SVC: 6 %).
    - Drawn on the fingers only, perfect contact scores 0.898 against SVC's 0.914, p = 0.69.
    - So SVC matches perfect contact; it does not beat it.
    - **Updated:** on ViLT, perfect contact is clearly ahead (0.95 vs 0.80, 2 seeds).
19. **Does the policy actually use the overlay, or does the overlay change something else?** Removing it at test time costs 0.52–0.59 success, and markers or binary flags drawn the same way do not help. The benefit comes from what the overlay shows.
20. **Is p = 0.004 with 5 seeds enough?** It is the smallest p possible with 5 vs 5 seeds. Every SVC seed beat every plain seed, the result survives Holm correction over 7 conditions, and Wilcoxon over the 10 tasks gives p = 0.002.
21. **Is the result specific to the BC-Transformer?**
    - **Updated:** apparently not. With ViLT, SVC lifts success from 0.47 to 0.80 (2 of 3 seeds, section 16.2).
    - The size of the gain differs between architectures, and on ViLT perfect contact helps more than SVC.
22. **Why not ACT or Diffusion Policy?** They are not in LIBERO's code base. Porting them would need a LeRobot dataset conversion and new evaluation code, so they were dropped for time.
23. **Is the evaluation contaminated by training data?** Training uses re-rendered official demos. Evaluation is live rollouts in fresh episodes, with the online estimator drawing the overlay. The policy never sees an offline-rendered frame at test time.

### 17.4 Reinforcement learning

24. **Why residual control on a scripted plan? Isn't that most of the work done for the policy?**
    - Yes, the reach and the path are scripted. Free Cartesian control learned the gripper task in 0 of 15 seeds.
    - The force-dependent decisions (the grip, when to stop lowering, which tray) are what the study measures.
    - **Updated:** real from-scratch training reached 30M steps with 0 placed for every sensor, the perfect one included. A reverse curriculum is queued (section 16.3).
25. **Why does the real F/T sensor do so badly in PPO (0.09 placed)?** Imitation shows the same signal carries enough information (0.98 right tray). The likely cause is learnability: SVC hands the policy a mass estimate, while the raw wrench mixes weight, grip and inertia. This is not proven by a dedicated test.
26. **So is the PPO win just because you engineered m̂?**
    - Partly, and that is the point of a model-based channel.
    - The fair comparison is privileged true mass, which ties SVC (0.41 vs 0.40).
    - An F/T sensor plus a hand-written mass estimator would probably close the gap; that variant was not run.
27. **One task and one robot carry the RL claim. Isn't that thin?**
    - Yes, it was.
    - **Updated:** peg v2 is a second force-dependent task. There, SVC is the only sensor that inserts on all three seeds (0.97–0.98; two of them are training values). Every other sensor fails completely on at least one seed. Final evaluations are pending.
28. **Why do baselines collapse to 0 on some seeds?** PPO with a fixed budget sometimes settles on timing out. SVC learned on 5 of 5 seeds in weight sorting and 3 of 3 in peg v2. Part of the gap is reliability, and the per-seed tables show it openly.
29. **Does the shaping reward favour some sensors?** It is potential-based, so it cannot change which policy is best, and it is identical for every sensor set. Its terms use only the true simulator state, never any sensor.
30. **Why 8M steps?** It is the budget that fits the 12 h job limit with four runs per job. Whether weaker sets would catch up with more steps was not tested. The from-scratch study used 30M.
31. **Why train on the CPU on GPU nodes?** The networks are 256 × 256 MLPs, and the bottleneck is simulating the physics. The GPU jobs are used for their 64 cores, which the CPU partition does not offer (10-minute, 36-core limit).
32. **Why does the hand fail everywhere?** 16 finger joints plus arm residuals make exploration hard, and even the oracle scores 0 on hand weight sort and wipe. It is an RL problem, not a sensing problem.
33. **SVC scored 0 on all three UR5e + LEAP grasp seeds, while current scored up to 0.57. Doesn't that hurt?** Yes. LEAP grasp results are seed luck for every set (each run either learns or scores 0), so they support no ranking either way.
34. **(New) Would the trained policies survive a real servo's errors?**
    - We tested this on finished weight-sort policies, with errors they never saw in training.
    - Backlash and PID oscillation cost nothing. A 20 mA bias costs about a quarter of SVC's successes (0.40 → 0.29). With everything on, SVC keeps 0.35.
    - Current as Touch and raw current stay below 0.10 throughout, and one Current as Touch peg policy collapsed from 0.97 to 0.06 under the full stack.

### 17.5 Statistics and reporting

35. **Why permutation tests over seeds rather than t-tests over episodes?** Episodes from one seed all share one policy. Treating 150 episodes as independent would overstate how significant the result is for the method. Seeds are the independent units.
36. **Were constants tuned on the test set?** No. Calibration uses episodes 0–49, tuning 50–99, and testing 100–199. RL evaluation seeds never overlap training or demo seeds.
37. **Did you report everything you tried?** Negative results are listed (section 13.6). The first write-up was rewritten after being called out for spin on 20 Nov.
38. **How many comparisons were run? Is there a garden of forking paths?** The LIBERO conditions are Holm-corrected. The RL matrix has many cells, but only the ViperX weight-sort cell is claimed (now with peg v2 as supporting evidence); the others are reported as ties or failures.

### 17.6 Scope and contribution

39. **What exactly is new?**
    1. A full contact estimator for hobby servos that uses current only: observer + online friction learning + friction-cone likelihood + surface particle filter + CRLB. It works across a gripper, a hand and an arm.
    2. Drawing the estimated contact into images for unchanged imitation policies.
    3. A controlled comparison against a real F/T + tactile sensor, raw current and the Current as Touch recipe, for both imitation and RL.
40. **Why not just buy an F/T sensor?** On low-cost robots, a wrist F/T sensor costs far more than the arm itself (a price claim to be checked before publication), and it drifts. SVC adds no hardware.
41. **What would change your conclusion?**
    - On hardware: if unmodelled effects push the residual noise well above the simulated range, detection F1 would fall toward the bias failure mode seen in Waves A and B.
    - **Updated:** Wave B now gives the levels to watch for: about 10 mA of bias, 10 %/min of k_t drift, or 0.2 load friction each roughly halve palm detection.
42. **Where is MPC, or any model-based controller?** There is none; see section 4.5. The study isolates sensing by keeping the controller fixed.
43. **What is the smallest thing that would most strengthen the paper?** One real ViperX experiment: weighing and touch detection on hardware, compared with the simulation's numbers. Measuring the real servo's bias, k_t drift and load friction first would show straight away which part of Wave B applies.

## 18. Limitations, glossary and where everything lives

### 18.1 Limitations, in order of importance (with what has been tried)

1. **No hardware.** Every number is simulated.
   - *Tried:* the three "most likely surprises" (backlash, servo PID, temperature friction) were simulated in Wave C, and they barely matter.
   - *Next:* run the same probes on a real ViperX, fit its servo model, and compare.
2. **Few RL tasks carry the RL claim.**
   - Weight sorting is the main task; peg v2 is now a second, on 3 seeds, but some final evaluations are pending.
3. **The reach is scripted** in every RL result.
   - From-scratch training produced nothing at 30M steps for any sensor.
   - *Next:* a reverse curriculum (queued, section 16.3).
4. **Current bias is the estimator's weak spot**, both offline (Waves A and B) and in policies (test D; PPO 0.40 → 0.29). Wave B adds k_t drift and load-dependent friction to the same failure mode.
   - *Tried:* learning the bias online (v3) gives only a small gain.
   - *Next:* calibrate the bias with the robot at rest before each task; model the servo's temperature (it drives both k_t drift and bias); learn a bias that depends on the pose.
5. **Hands:** per-finger force is not accurate, hand RL learns nothing on the force tasks, and hand imitation results are ties.
   - *Next:* calibrate each finger and avoid near-singular finger poses.
6. **LIBERO uses a torque-controlled Panda**, not a hobby servo.
   - *Next:* re-render LIBERO with the hobby-servo current model.
7. **The imitation result across architectures.**
   - ViLT confirms that SVC helps (0.47 → 0.80), but there SVC does not match perfect contact, and seed 2 is still running.
8. **Four related-work author lists and the F/T price claim** are still marked "to be verified".

### 18.2 Glossary

| Term | Meaning |
|---|---|
| SVC | Sensorless Visible Contact: this project's estimator and its uses |
| k_t | Torque constant: motor torque per amp of current |
| LSB | One step of the current register (2.69 mA on the ViperX) |
| Residual r | The momentum observer's estimate of the outside joint torque |
| Contact group | A named set of robot links treated as one touch surface (left jaw, palm, thumb) |
| Friction cone | The set of forces a surface can apply without slipping; approximated with 6 edges |
| CRLB | Cramér–Rao lower bound: the best accuracy any method could reach, given the physics |
| m̂ | Estimated payload mass |
| Tare | Zeroing the software F/T with the hand empty in the carry pose |
| Oracle | Ground-truth force from the simulator: an ideal F/T sensor + tactile skin |
| CaT | Current as Touch, the closest competing method; `cat` is our rebuild of its input recipe |
| Residual control | The policy adjusts a scripted plan instead of moving the arm freely |
| PPO | Proximal Policy Optimization, the RL algorithm |
| BC | Behaviour cloning: supervised learning of a teacher's actions |
| eval_v2 | The fixed 150-episode RL evaluation |
| Wave A / B / C | Robustness sweeps of real-servo current faults: single level / severity ladder / effects left out at first (backlash, PID oscillation, warm-up friction) |
| F1 | A detection score from 0 to 1 that balances missed contacts against false alarms |
| Seed | One independent training run; results are compared across seeds |
| Estimator v1 / v2 / v3 | v1 is used for every result; v2 added friction gating and particle holding (no gain); v3 learns a current bias online (small gain) |
| Reverse curriculum | Training that starts episodes late in the task, then moves the start earlier |
| ViLT | The second imitation architecture tested on LIBERO |
| EMA | Exponential moving average, a simple smoothing filter |
| RLS | Recursive least squares: fitting a model step by step as data arrives |

### 18.3 Where everything lives

| What | Path (under `yash/BTP/`) |
|---|---|
| Estimator | `svc/estimator/` (observer, friction, likelihood, particle_filter, wrench, svc_estimator; v3 in `svc_estimator_v3.py`) |
| Simulator layer | `svc/sim/` (current, domain_rand, ground_truth, scenes, probe, pick_place), `svc/robots/` |
| RL | `svc/rl/` (grasp_env, weight_sort_env, peg_env_v2, svc_channel, rewards, train_ppo, eval_v2, eval_realism) |
| Imitation on RL tasks | `svc/il/` (record_demos, bc_v2); results in `data/il/RESULTS_v3.md` |
| LIBERO pipeline | `svc/data/libero_replay.py`, `svc/libero_train.py`, `svc/render/`; ViLT in `svc/train_arch.py`, `slurm/train_arch.sbatch` |
| Robot and task configs | `configs/robot/`, `configs/estimator/`, `configs/task/`, `configs/sweep/` |
| All results in one file | `README_BTP_ALL_RESULTS.md` |
| RL runs | `data/rl/`, `data/rl_tasks/<task>/<robot>/` |
| Servo-error waves | `data/wave_a/`, `data/wave_b/`, `data/wave_c/`; summaries `report/review/wave_b_summary.json`, `report/review/wave_c_summary.json`; scripts `slurm/wave_b.py`, `slurm/wave_c.py` |
| Estimator v3 audit | `report/review/audit_v3/*.json`, `slurm/audit_v3_login.sh` |
| Servo errors on policies | `<run>/eval_realism/<condition>.json`, `slurm/eval_realism_login.sh` |
| Cluster launchers | `slurm/`, `outputs/cmds/` (latest: `next_runs_1128.sh`; before that `next_runs_1126.sh`) |
| Paper, slides, viva notes | `report/paper/`, `report/slides/` (latest deck `SVC_final_presentation_v5.pptx`, with notes in `SVC_final_presentation_v5_notes.md`), `report/defense/` |

## 19. How the project got here (new)

A short history, so the reader can see why the final design looks the way it does. Each stage started only after the previous result had been checked.

| Date | Stage | What happened | What it changed |
|---|---|---|---|
| 27 Oct | Setup | Workspace and conda environments `svc`, `svc-libero`, `svc-lerobot` built | – |
| 29–30 Oct | Estimator tuning and go/no-go gate | Estimator tuned per robot. Before investing in imitation, a gate test: perfect contact drawn into LIBERO images gave 0.887 vs 0.727 plain | The overlay idea was worth pursuing |
| 30 Oct – 3 Nov | LIBERO sweep | Jobs 34507–34555, 5 seeds × 8 conditions | SVC 0.914 vs plain 0.719. The uncertainty cloud did worse (0.819), so the single-point marker was kept |
| 1–2 Nov | Camera fusion | Tested on 3 robots | Location error −35 to −43 %; the "tip, not create" rule was adopted after vision alone invented contacts |
| 2 Nov | Wave A | One servo error at a time | Found that bias and load-dependent friction are harmful |
| 3 Nov | LEAP pick-and-place, first RL pilots | Scripted LEAP placing; jobs 34844/34845 | 40 / 40 placed |
| 5 Nov | RL traces | Policies failed in specific ways | The 11-number channel gained payload compensation, a pose-bias fit and fast onset (section 8.1) |
| 5–12 Nov | RL matrix | Grasp, weight sort, peg and wipe on 3 robot setups | Peg v1 turned out solvable blind; hand tasks learned nothing |
| 8 Nov | Free vs residual control | Free control 0 / 15 seeds | Residual control adopted for every RL result |
| 13 Nov | Stronger baselines | Current as Touch rebuilt, plus svc_h10 and oracle_plus (jobs 36398–36402) | Fair, strong competitors |
| 15–16 Nov | Cross-sensor and noise-matched LIBERO | Jobs 36408, 36413/14 | Showed SVC matches, not beats, perfect contact |
| 16–17 Nov | Audit | Estimator v2, learned-torque baseline, sensitivity sweep | v2 gave no gain, so v1 was kept; constants are not on a knife-edge |
| 17–18 Nov | Oracle controls and re-evaluation | Jobs 36428–36433; all 94 RL runs re-scored with eval_v2 | Every RL number measured the same way |
| 20 Nov | Honest reporting | The first write-up was called out for spin | Blunt scorecard reporting since then |
| 20–23 Nov | Imitation on RL tasks, tests A–G | Same demos, different sensors | SVC ties F/T with many demos; wins with few demos or a drifting F/T |
| 24–25 Nov | 5 seeds for weight sort | Jobs 36456–36459 | p = 0.004 against every baseline |
| 26 Nov | Roads not taken | ViLT, peg v2, 30M from scratch, Wave B | Section 16 |
| 27 Nov | First edition of this manual | – | – |
| 28 Nov | Limitation tests | Wave C, estimator v3, servo errors on policies, reverse curriculum queued; timing labels corrected to 250 / 25 Hz | Sections 13.1, 13.5, 13.7 |
| 29 Nov | This edition | Plain-English rewrite, new results added | – |
