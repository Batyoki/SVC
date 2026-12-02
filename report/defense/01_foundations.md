# Part 1. Foundations: every concept the project stands on, from zero

This part teaches the background: the physics, the estimation theory, the learning methods and the statistics.
It covers what SVC uses, what it borrows, and what it deliberately does not use but an examiner may bring up.
Part 2 (`02_architecture.md`) puts the pieces together into our system. Part 3 (`03_code_walkthrough.md`) maps
them onto the code. Part 4 (`04_viva_questions.md`) is the question bank.

Notation used throughout:
- `q`, `q̇`, `q̈`: joint positions, velocities, accelerations. A vector with one entry per joint.
- `τ`: joint torques. N·m for rotary joints, N for sliding joints such as a gripper rack.
- `i`: motor current [A].
- `k_t`: torque constant [N·m/A].
- `J`: Jacobian.
- `f`: a contact force [N].
- `x`: a point in space.
- `ᵀ`: transpose. `[a]×`: the cross-product matrix of a vector `a`, so `[a]× b = a × b`.

---

## 1. Robots as chains of rigid bodies

### 1.1 Joints, links, configuration
A robot arm is a chain of rigid links connected by joints. A revolute joint rotates; a prismatic (slide) joint
translates. The **configuration** `q` lists every joint angle or displacement. The **degrees of freedom (DoF)**
are the number of independent joints.

| Robot | DoF in our model |
|---|---|
| ViperX 300 s | 6 arm joints, plus 1 gripper servo driving both jaws through a linkage |
| UR5e | 6 |
| LEAP hand | 16: 4 fingers × 4 Dynamixel servos |
| Franka Panda (LIBERO) | 7, plus 2 finger joints |

**Coupled joints.** On the ViperX one servo drives both jaws, so the right jaw is a *mimic* of the left
(`right_finger = −1 × left_finger`). We write the full coordinates as `q_full = A · q_reduced`, where `A` is a
constant **coupling matrix**. The estimator works in the reduced coordinates, which are the joints that have
their own motor and current. The code is `RobotSpec.coupling_matrix()` in `svc/robots/spec.py`.

### 1.2 Forward kinematics
Forward kinematics answers: given `q`, where is every link? Each joint contributes a rigid transform (rotation +
translation); multiplying them along the chain gives each link's pose in the world. MuJoCo does this in
`mj_kinematics`.

### 1.3 The Jacobian: the single most important object in this project
For a point `x` rigidly attached to a link, the **translational Jacobian** `Jp(x)` (3 × n) maps joint velocities
to the point's linear velocity: `ẋ = Jp(x) q̇`. The **rotational Jacobian** `Jr` (3 × n) maps them to the link's
angular velocity: `ω = Jr q̇`. A joint that is not upstream of the link (does not move it) has a zero column.

**Moving the point on the same link.** For two points `x` and `o` on the same rigid link:
`ẋ = ȯ + ω × (x − o)`. Therefore

```
Jp(x) = Jp(o) − [x − o]× Jr
```

We use this formula everywhere (`point_jacobians` in `svc/estimator/dynamics.py`). We ask MuJoCo once per link
for the Jacobian at its origin, then get any surface point's Jacobian cheaply. That is how 300 particles plus
anchors are evaluated every step.

**Duality: the Jacobian transpose maps forces to torques.** This follows from the principle of virtual work. If a
force `f` acts at point `x`, the joint torques that balance it are

```
τ_ext = Jp(x)ᵀ f
```

A pure moment `m` on the link gives `τ = Jrᵀ m`. A full wrench `W = [F; M]` at a site gives `τ = Jᵀ W` with
`J = [Jp; Jr]` (6 × n).

**This equation is the whole physics of "feeling" contact through the joints.** A push somewhere on the robot
appears as a specific pattern of torques at the joints. Which pattern depends on *where* the push is (through
`Jp(x)`) and *which way* it pushes (through `f`). Inverting this relation is the core problem:
- given the torques, recover where the push is and how strong it is;
- the inversion is only possible where the pattern differs measurably between candidate points (section 6.6).

**Inverting for a wrench (the software F/T sensor).** If you know the external torques `τ` on the arm joints and
want the wrench at a site, solve `τ = Jᵀ W`. With a 6-joint arm `J` is 6 × 6 and usually invertible. We use the
**damped least-squares (Tikhonov) pseudo-inverse**:

```
W = (J Jᵀ + λI)⁻¹ J τ,  λ = 1e-4
```

This stays finite near singularities, where `J` loses rank, at the price of a small bias
(`svc/estimator/wrench.py`, `GraspEnv._svc_forces`).

**Inverse kinematics (IK)** uses the same matrix the other way: to move a point by `Δx`, change the joints by
`Δq = Jᵀ (J Jᵀ + λI)⁻¹ Δx`. This is also damped least squares, iterated. We use it for:
- planning probe poses (`_ik_point` in `svc/sim/probe.py`);
- the RL controllers (`GraspEnv._ik`).

### 1.4 Rigid-body dynamics (the equation of motion)
Every rigid-body robot obeys (Lagrange–Euler / Newton–Euler):

```
M(q) q̈ + C(q, q̇) q̇ + g(q) = τ_motor − τ_friction + τ_ext
```

- `M(q)` is the **mass (inertia) matrix**, n × n, symmetric and positive definite, and depends on the pose.
- `C(q, q̇) q̇` holds the **Coriolis and centrifugal** terms.
- `g(q)` is **gravity**.
- MuJoCo calls `C q̇ + g` the **bias force** (`qfrc_bias`). We read it from MuJoCo.
- **Passive forces** (springs, joint damping) are in MuJoCo's `qfrc_passive`.

Two structural facts matter:
1. **Skew-symmetry property.** With `C` defined through Christoffel symbols, `Ṁ − 2C` is skew-symmetric, so
   `Ṁ = C + Cᵀ`. This is what lets the momentum observer avoid accelerations (section 4.3).
2. **Inverse vs forward dynamics.**
   - **Inverse dynamics** computes `τ` from `(q, q̇, q̈)`.
   - **Forward dynamics** computes `q̈` from `τ`.
   - Estimating `τ_ext` by inverse dynamics needs `q̈`, which is the second derivative of a quantised encoder
     signal. That is extremely noisy, and is why we do not do it.

**Armature** is the reflected inertia of the motor rotor through the gearbox. It scales with the gear ratio
squared, and adds to the diagonal of `M`. With geared servos it is large, which is why domain randomisation
varies it (`DRConfig.armature`).

---

## 2. Motors, current and torque

### 2.1 Why current is torque
In a DC or brushless DC motor the electromagnetic torque is proportional to the current through the windings:
`τ_motor_shaft = K_m · i`. Through a gearbox of ratio `N` and efficiency `η`, the joint torque is roughly
`τ = N · η · K_m · i`. We lump all of this into one **effective torque constant**: `τ_joint ≈ k_t · i`.

| Servo / joint | Effective `k_t` |
|---|---|
| ViperX XM540-W270 (`configs/robot/vx300s.yaml`) | ≈ 2.4 N·m/A |
| ViperX XM430-W350 | ≈ 1.8 N·m/A |
| ViperX gripper (rack drive) | ≈ 90 N/A |
| UR5e, through its 101:1 harmonic drive | ≈ 9–13 N·m/A |
| LEAP XC330 | ≈ 0.52 N·m/A |

The UR5e value is marked *approximate* in the config, and the UR5e/LEAP current-noise levels are marked *assumptions, not datasheet values*. Say so if asked.

**Caveats:**
- `k_t` varies between units and drops as the winding heats (copper resistance and magnet weakening). We model a
  drift (`kt_drift_per_min`) and randomise `k_t` by ±10 % per episode.
- Gear friction and efficiency make the current-to-output-torque relation lossy, and the loss is
  direction-dependent. That is the friction we identify.
- In PWM-driven servos the current is sensed by a shunt resistor or Hall sensor. It carries:
  - an **offset** (zero error) — we model a 5 mA bias;
  - **quantisation**: the Dynamixel X-series reports current in 2.69 mA steps (`CurrentSpec.lsb`);
  - **noise**, plus a filtering **lag** inside the servo.

### 2.2 What a Dynamixel servo reports
Dynamixel X-series servos (ViperX, WidowX, LEAP) expose registers you can read over the serial bus:
- *Present Current* (2.69 mA per unit on most X models);
- *Present Position* (4096 ticks per revolution, so 0.088°);
- *Present Velocity* (0.229 rpm per unit).

Our encoder model (`EncoderSpec`) uses exactly those resolutions. The bus read rate on hardware is typically a
few hundred Hz with sync-read; we simulate 200 Hz. Reads can be stale (the same packet twice), and we model
that too (`stale_prob`).

### 2.3 Position-controlled servos and "where the current goes"
Our servos run in **position control**: the servo's internal PID drives the motor to reach a target angle. The
current it draws is whatever torque is needed to:
1. hold the arm up against gravity;
2. accelerate it;
3. overcome friction;
4. push against any contact.

So the current is a mixture, and the *external* part (4) must be separated from (1)–(3) by a model. That is the
job of the momentum observer (section 4).

In MuJoCo we simulate the servo as a position actuator (`data.ctrl` = target angle; gain `kp`), and we add
**gravity feed-forward** (`ctrl = q_des + g(q_des)/kp`). This makes the soft Menagerie servos hold their
setpoint the way a stiff real servo would.

**Why the torque-controlled Panda in LIBERO is different.** LIBERO's Franka Panda is driven by an operational-space
controller (OSC) that commands joint *torques*. So for the Panda our "current" is the actuator torque plus noise
(`k_t = 1`, noise 0.05 N·m, `configs/robot/panda_libero.yaml`). This is a modelling choice, and it is honest to
say so. The LIBERO numbers are therefore about a torque-reporting arm; the ViperX and LEAP benchmarks are the
current-reporting ones.

---

## 3. Friction in joints

Friction is the largest error term in geared servos (≈ 0.9 N·m on the ViperX elbow).

### 3.1 The models

| Model | Formula | Notes |
|---|---|---|
| Coulomb | `τ_f = f_c · sign(q̇)` | Constant magnitude, opposes motion |
| Viscous | `τ_f = b · q̇` | Proportional to speed |
| Stiction / breakaway | — | At rest, friction can be anywhere in `[−f_s, +f_s]`; it must be exceeded to start moving |
| Stribeck | `f_c + (f_s − f_c) e^{−(q̇/v_s)²}` | Friction dips just after breakaway |
| LuGre / Dahl | dynamic (state) models | Capture pre-sliding displacement and hysteresis |
| Load-dependent friction | grows with the transmitted torque | Real in gears and harmonic drives |

We model load-dependent friction as a realism option (`load_friction`) in the estimator benchmark. It was **not**
wired into the RL environments. That is a known limitation; say it if asked.

### 3.2 What we use and why
We use **Coulomb + viscous**, with `sign()` smoothed by `tanh(q̇/ε)`: `ε = 0.02 rad/s`,
`NominalDynamics.coulomb_vel_eps`. The reasons:
- It is linear in the unknown parameters `(Δf_c, Δb)`, so it can be identified online by recursive least squares.
- Stribeck and LuGre add nonlinear parameters and states that need careful excitation to identify and are
  fragile online.
- Inside the stiction band (|q̇| < ε) friction is unidentifiable, so we do not try. We skip those steps and give
  the likelihood a larger noise σ there (`sigma_r_still`).

### 3.3 Recursive least squares (RLS) with forgetting
Least squares fits `y ≈ φᵀθ` by minimising the squared error. **Recursive** least squares updates `θ` one sample
at a time, without storing the data:

```
g = P φ / (λ + φᵀ P φ)          (gain)
θ ← θ + g (y − φᵀθ)              (correct by the prediction error)
P ← (P − g φᵀ P) / λ              (covariance update)
```

- `P` is the parameter covariance, scaled.
- `λ < 1` is the **forgetting factor**: old samples are down-weighted by `λ^age`. This lets `θ` track slow
  changes (warming, wear).
- Effective memory ≈ `1/(1−λ)` samples. With `λ = 0.9995` at 200 Hz that is about 2000 samples, about 10 s
  (`FrictionID`).
- The initial `P₀` acts as a ridge prior. A larger `P₀` means a weaker prior and faster but noisier adaptation.

**Why not batch least squares?** It needs a stored window and cannot adapt online.
**Why not a Kalman filter on θ?** RLS with forgetting *is* a Kalman filter with a random-walk parameter model and
a specific process noise. RLS is simpler and has one tuning knob.

---

## 4. Estimating the external torque from proprioception

The goal is `τ_ext`: the joint torques caused by contacts with the world.

### 4.1 Options in the literature

| Method | Needs | Problem |
|---|---|---|
| Joint torque sensors (KUKA iiwa, Franka) | strain gauges in every joint | expensive; not on low-cost arms |
| Wrist F/T sensor (ATI, Robotiq) | a 6-axis load cell at the wrist | thousands of dollars; only sees forces beyond the wrist |
| Inverse dynamics: `τ_ext = M q̈ + C q̇ + g − τ_m + τ_f` | `q̈` | double-differentiating quantised encoders: very noisy |
| Disturbance observer (DOB) | a filtered inverse model | equivalent to filtered inverse dynamics; still needs `q̈` or a filtered version |
| Kalman filter with `τ_ext` as a state | a process model for `τ_ext` | works, but more tuning; the momentum observer is its simple deterministic cousin |
| **Generalised momentum observer** (De Luca et al.; survey Haddadin et al. 2017) | `M(q)`, `C`, `g`, measured torque | **no accelerations**, first-order response, one gain. **We use this.** |
| Learned (FACTR 2 / NEXT, ~10 min of free motion) | training data per arm | can absorb model errors, but may not extrapolate; no contact location |

### 4.2 Generalised momentum
Define the generalised momentum `p = M(q) q̇`. Differentiate it and use the equation of motion:

```
ṗ = M q̈ + Ṁ q̇
  = τ_m − τ_f + τ_ext − C q̇ − g + Ṁ q̇
  = τ_m − τ_f + τ_ext + Cᵀ q̇ − g          (using Ṁ = C + Cᵀ)
```

The right-hand side has **no `q̈`**. Everything is known except `τ_ext`.

### 4.3 The observer
Define the residual

```
r(t) = K [ p(t) − p(0) − ∫₀ᵗ (τ_m − τ_f + Cᵀ q̇ − g + r) ds ]
```

Differentiating gives `ṙ = K (ṗ − (τ_m − τ_f + Cᵀq̇ − g + r)) = K (τ_ext − r)`. So **`r` is `τ_ext` passed
through a first-order low-pass filter** with time constant `1/K`.

With our `K = 40 /s`, the time constant is 25 ms and the cutoff is `40/(2π)` ≈ 6.4 Hz. One gain sets the
trade-off: a higher K is faster but noisier, a lower K is smoother but slower.

**Implementation details in `svc/estimator/observer.py`:**
- MuJoCo gives `C q̇ + g` (the bias) and `M`, not `Cᵀ q̇`. We use `Cᵀq̇ − g = Ṁ q̇ − (C q̇ + g)`, with `Ṁ` by
  finite difference of `M` between steps.
- `τ_known = k_t · i + τ_passive − τ_friction_nominal (+ identified friction correction)`.
- **Second-order output filter (`filter_tau = 25 ms`).** `r` contains `K · M · q̇` directly, so encoder velocity
  noise reaches it scaled by `K·M` (about 4 N·m on a Panda base joint). A first-order low-pass on the output
  makes the overall response second order: smoother, slightly slower. The unfiltered internal `r` is kept
  separately, and it is used for fast contact onset in the RL channel.

### 4.4 What remains in `r` without contact
Model error:
- wrong masses or inertia (we randomise ±10 %);
- friction error (largest);
- the current sensor's offset and noise;
- unmodelled effects (cables, backlash).

We **calibrate** a per-joint noise level `σ_r` from contact-free motion (`calibrate_sigma`: std + |mean|, with a
floor). It comes in two flavours: moving and still (inside the stiction band). The likelihood uses it to weight
each joint.

---

## 5. Contact mechanics

### 5.1 Point contact and the friction cone
A contact between two bodies transmits a force at a point. With Coulomb friction coefficient `μ`, the force
must lie in the **friction cone** around the inward normal: the tangential part is at most `μ` times the normal
part, `|f_t| ≤ μ f_n` with `f_n ≥ 0`.

This means the environment can **push** but never **pull** (no adhesion), and it can only shear so much. It is a
powerful physical constraint. A residual that could only be explained by a *pulling* force at some point is
evidence *against* contact there.

### 5.2 Linearising the cone
The cone is a second-order cone. To get a simple solver, we approximate it with a polyhedral cone of `m`
**edges** (generators): `d_k = −n + μ (t₁ cos θ_k + t₂ sin θ_k)`, normalised, for `θ_k = 2πk/m`.

Any admissible force is then `f = D λ` with `λ ≥ 0` (non-negative weights on the edges). We use `m = 6` and
`μ = 0.6` (`cone_edges`, `mu`). More edges approximate the round cone better but make every fit slower.

### 5.3 Normals, tangents, wrench
- **Outward normal:** our surface normals point out of the robot, so admissible forces from the environment push
  inward, along `−n`.
- **Tangent basis:** two unit vectors orthogonal to `n` (`tangent_basis`).
- **Wrench:** force plus moment. A single point force at `x` gives the moment `(x − o) × f` about a reference `o`.

### 5.4 How MuJoCo simulates contact
MuJoCo uses a **soft-constraint** contact model:
- It solves a convex optimisation each step (by default the Newton solver).
- Friction is a pyramid or elliptic cone.
- `solref` / `solimp` parameters let contacts be slightly penetrable and compliant.
- Meshes collide through their **convex hull**. That is why our surface samples come from the convex hull of
  mesh geoms (`geom_trimesh` in `svc/robots/surface.py`): contacts can only land there.

Ground truth comes from `mj_contactForce` (the force in the contact frame), converted to world frame, keeping
only robot-vs-world contacts (`svc/sim/ground_truth.py`).

---

## 6. Estimation theory used by the estimator

### 6.1 Bayes, likelihood, posterior
We want `P(contact at x | residuals)`. By Bayes, posterior ∝ likelihood × prior. If the residual is the true
`J(x)ᵀ f` plus Gaussian noise with per-joint std `σ`, then the likelihood of a contact at `x` with force `f` is
`∝ exp(−½ ‖Σ^{-1/2}(r − J(x)ᵀ f)‖²)`.

We do not know `f`, so we **profile** it out: take the best admissible `f` (maximum likelihood over the cone).
That gives the cone-fit error:

```
e(x) = min over f in the friction cone of ‖Σ^{-1/2}(r − Jp(x)ᵀ f)‖²
L(x) ∝ exp(−e(x) / (2T))
```

`T` is a **temperature**. `T > 1` flattens the likelihood to account for model error. LIBERO uses `T = 10`; the
ViperX uses 1.

### 6.2 Non-negative least squares (NNLS) and quadratic programming
With `f = Dλ`, the fit becomes `min over λ ≥ 0 of ‖A λ − r‖²` (weighted), where `A = Jpᵀ D` (n × m). This is
**NNLS**, a convex quadratic program (QP) with a positivity constraint.

| Solver | Notes |
|---|---|
| Active-set NNLS (Lawson–Hanson, `scipy.optimize.nnls`) | exact, but loops in Python per candidate: too slow for ~400 candidates × 3 groups × 200 Hz |
| Generic QP solvers (OSQP, quadprog, CVXPY) | same problem, plus overhead |
| **Projected gradient / FISTA** | fully vectorised over all candidates at once (batched einsum). **We use this.** |

### 6.3 FISTA (fast iterative shrinkage-thresholding)
Projected gradient descent on `½λᵀQλ − cᵀλ` with `λ ≥ 0`:
`λ ← max(0, λ − (Qλ − c)/L)`, where `L` is the largest eigenvalue of `Q` (the Lipschitz constant of the gradient,
which guarantees convergence).

FISTA (Beck & Teboulle 2009) adds **Nesterov momentum**: it extrapolates from the last two iterates, with the
`t_{k+1} = (1 + √(1 + 4t_k²))/2` schedule. That improves the convergence rate from O(1/k) to O(1/k²).

We run 80 iterations for every candidate in parallel (`fit_cone_forces`). A tiny ridge (1e-6) keeps `Q` well
conditioned.

### 6.4 The detection statistic: an evidence gap (likelihood ratio)
- `e_null = ‖r/σ‖²` is the error if there is no contact (`f = 0`).
- `e_min = min_x e(x)` is the error of the best contact anywhere on the group.
- The **gap** `e_null − e_min ≥ 0` is twice a log-likelihood ratio between "contact at the best point" and "no
  contact". This is the classic generalised likelihood ratio test (GLRT).

Under no contact, `e_null` is roughly chi-square distributed with n degrees of freedom. Because we take the
**best of many candidates**, the gap is biased upward by noise; that is the look-elsewhere effect. The threshold
therefore must be tuned on data:
- `detect_threshold = 16` for the ViperX;
- 64 for the Panda, because 16 gave a 33 % false-alarm rate on the hand.

The tuning rule is **best F1 subject to false alarms ≤ 5 %**. Plain best F1 chose 27 % false alarms.

### 6.5 From gap to probability: logistic vs Hill curve
A logistic `1/(1 + e^{−(gap−θ)/s})` gives a non-zero probability (0.27 for LEAP) even at zero evidence. That drew
"ghost blobs" on surfaces no joint can feel.

We replaced it with a **Hill curve**, `P = gᵏ / (gᵏ + θᵏ)` with `k = max(θ/s, 4)`. It equals 0.5 at the threshold
like the logistic, but is exactly 0 at zero evidence. With `k ≥ 4`, noise-level gaps stay faint
(`P(θ/2) ≤ 0.06`). This is `contact_probability`. P is then smoothed by an exponential moving average
(`p_smoothing = 0.5`).

### 6.6 Identifiability, Fisher information and the Cramér–Rao bound (CRLB)
**Question:** even with perfect estimation, how precisely *can* the contact location be known from the joint
torques?

Parametrise the contact by `θ = (u₁, u₂, f)`:
- `u` is the displacement along the two surface tangents;
- `f` is the 3-D force.

The measurement model is `τ = Jp(x(u))ᵀ f + noise`. Using `Jp(x) = Jp(o) − [x−o]× Jr`, the derivatives are:

```
∂τ/∂u_i = Jrᵀ (t_i × f)        (moving the point changes only the moment arm)
∂τ/∂f   = Jpᵀ
```

Stack them into the **sensitivity matrix** `G = [Jrᵀ(t₁×f), Jrᵀ(t₂×f), Jpᵀ]` (n × 5).

- **Fisher information:** `I = Gᵀ Σ⁻¹ G`, summed over time steps if the robot moves while the contact persists.
  Motion adds information.
- **Cramér–Rao bound:** any unbiased estimator has covariance ≥ `I⁻¹`.
- We add a weak Gaussian prior, `(0.03 m)⁻²` on `u` and `(20 N)⁻²` on `f`, so the inverse stays finite where `I`
  is singular, and we report the **rank** of `I` separately.
- We lift the 2 × 2 location bound to 3-D with the tangent basis.

`svc/observability/fisher.py`, `crlb_map` in `svc/observability/maps.py`.

**What it tells you:**
- With 5 unknowns, you need at least 5 independent torque "views" (joints upstream with different lever arms) to
  localise a single contact with unknown force.
- A **fixed palm** has *no* joint upstream inside the hand, so its contacts are unobservable from the hand's own
  servos.
- **Distal links** with 4 joints upstream: 12–18 mm. **Proximal links** (1–3 joints): 21–33 mm.
- **Motion helps** because each new pose adds independent rows: ViperX jaws 34 → 25 mm, LEAP thumb 31 → 17 mm.

The CRLB covariance at the MAP point is also added to the particle covariance in the `svc_posterior` overlay, so
the drawn uncertainty never falls below the physical floor.

### 6.7 Particle filters
A **particle filter** (sequential Monte Carlo) represents a probability distribution by weighted samples
("particles"). Each step:
1. **Predict:** move particles by a motion model.
2. **Update:** multiply weights by the likelihood.
3. **Resample** when the weights degenerate.

The **effective sample size** `ESS = 1/Σw²` measures degeneracy. We resample when `ESS < 0.5 N`, using
**systematic resampling** (one random offset, evenly spaced picks: low variance, O(N)).

**Our version (`SurfaceParticleFilter`):**
- Particles are *indices* into ~1500 area-uniform surface samples per group.
- The motion model is a **random walk on a k-nearest-neighbour graph** of the samples (2 hops, probability 0.5
  each). This is how "perturb and re-project onto the mesh" is done without geometry code.
- 2 % of particles are re-initialised uniformly each step, so a contact that jumps elsewhere can be found.
- There are 300 particles per group.

**Why a particle filter?**
- The posterior over location on a curved, disconnected surface is **multimodal**. Two sides of a jaw can explain
  the same torque about equally.
- A Kalman filter (a single Gaussian) would average the modes into a point *inside* the link.
- A grid over all 1500 points every step is possible but costs more (a cone fit per point). Particles focus the
  computation where the probability is.

This is the **Contact Particle Filter** idea of Manuelli & Tedrake (IROS 2016), which we borrow and credit:
- particles on the robot surface;
- a friction-cone QP likelihood;
- a re-initialisation scheme.

**Our additions:**
- anchors: a farthest-point subset of each surface, always evaluated, which makes detection independent of where
  the particles happen to be;
- anchor re-seeding;
- a Gibbs-style sweep across contact groups;
- the Hill detection curve;
- the CRLB covariance;
- online friction identification;
- operation on commodity servo current rather than joint torque sensors.

### 6.8 Several contacts at once: the Gibbs-style sweep
When two groups touch simultaneously (both jaws on an object), the residual is the sum of two contributions:
- Order the groups by how much of the full residual each explains alone.
- For each group, fit it to the residual *minus the other groups' current explained torque*.
- Repeat (2 sweeps).

This is a coordinate-descent / Gibbs-like approach to the joint problem, which avoids a combinatorial search over
pairs of points. A group's explained torque is subtracted only if its instantaneous P > 0.5.

### 6.9 Mahalanobis distance, chi-square, calibration and coverage
- The **Mahalanobis distance** `d² = (x−μ)ᵀ Σ⁻¹ (x−μ)` measures distance in units of the covariance.
- For a 3-D Gaussian, `d²` is chi-square with 3 degrees of freedom. The 90 % region is `d² ≤ χ²₃(0.9) = 6.25`.
- **Calibration** means the true point falls inside the 90 % region 90 % of the time. Ours covers 70–80 %, so the
  uncertainty is **overconfident**.
- **Conformal prediction** (Angelopoulos & Bates) gives distribution-free coverage guarantees by inflating the
  regions by a quantile computed on held-out data. It is planned, not done.
- **Negative log-likelihood (NLL)** scores the whole predictive distribution, not just the point.

---

## 7. Cameras and drawing contact into images

### 7.1 The pinhole model
A camera maps a 3-D point in camera coordinates `(X, Y, Z)` to pixels `u = f_x X/Z + c_x`, `v = f_y Y/Z + c_y`.
- The **intrinsics** `K = [[f_x, 0, c_x], [0, f_y, c_y], [0, 0, 1]]`.
- The **extrinsics** `(R, t)` take world points to camera points.
- MuJoCo cameras are defined by a vertical field of view (`fovy`), so `f_y = (H/2) / tan(fovy/2)`, with square
  pixels.
- MuJoCo's camera frame has y up and z backward. The OpenCV convention has y down and z forward, so we flip two
  axes (`mujoco_camera`).

### 7.2 Projecting a 3-D Gaussian
To draw a 3-D uncertainty in the image, propagate the covariance through the projection's Jacobian:
`Σ_2D = J_π Σ_3D J_πᵀ`, with `J_π = ∂(u,v)/∂X` (first-order, like an EKF's linearisation). This is
`project_gaussian` in `svc/render/camera.py`.

### 7.3 Alpha blending
Drawing a translucent blob: `pixel = (1−a)·pixel + a·colour`, with `a` from 0 to 1. Our `a` is
`0.85 · P(contact) · (Gaussian shape)`. The Gaussian is renormalised to fade to exactly 0 at the 2σ ellipse;
before that fix, a visible square edge appeared. The force arrow is drawn on a copy of the image and blended
with weight P (`cv2.addWeighted`).

### 7.4 Why drawing helps a learned policy ("visual prompting")
A convolutional or transformer image encoder is excellent at spatial patterns. Putting the information *where it
happens in the image* aligns it with what the network already attends to:
- the finger;
- the object;
- the contact location.

Appending the same information as numbers in a state vector requires the network to learn the 3-D-to-image
correspondence itself. Our LIBERO "current in state" condition (0.67) did no better than plain (0.72), while the
drawn overlay reached 0.91. Related work does the same with tactile data: Visible Touch renders tactile readings
into images; TAP-VLA draws shear fields. Plücker-ray conditioning is another way to tell a network about camera
geometry; we implemented it as a helper but did not use it.

---

## 8. Learning-based robot control

### 8.1 Imitation learning and behaviour cloning (BC)
**Behaviour cloning** treats control as supervised learning: from demonstrations `(observation, action)`, train
`π(a | o)` to predict the demonstrator's action. It is simple and data-efficient for short tasks.

**Compounding error.** Small mistakes take the robot to states the demos never visited, where errors grow.
DAgger fixes this with interactive relabelling; we do not use it.

**Multimodality.** Demos may solve a task in different ways. Averaging them (an MSE loss) gives an invalid middle
action. Fixes:
- mixture models (a GMM head, used by LIBERO's BC-Transformer);
- discretisation;
- diffusion models.

### 8.2 The policies we use or mention

| Policy | What it is | Our use |
|---|---|---|
| **BC-Transformer (LIBERO)** | ResNet-style image encoders per camera + language and proprio embeddings → a temporal transformer over a short history → a **Gaussian mixture** action head | **used**, unchanged; trained with LIBERO's own trainer |
| ACT (Zhao et al., ALOHA) | a transformer that predicts **action chunks** (a sequence of future actions), trained as a conditional VAE | backend wired (`lerobot_act`), not reported |
| Diffusion Policy (Chi et al.) | generates actions by iterative denoising: multimodal, smooth | backend wired (`lerobot_dp`), not reported |
| VLAs (OpenVLA, π0/π0.5, miniVLA) | large vision-language models fine-tuned to output actions | not used; Visible Touch tests overlays on them |

**Why BC-Transformer:**
- It is LIBERO's standard baseline. Using the benchmark's own policy and trainer, unchanged, removes any doubt
  that we tuned the policy for our overlay.
- It is cheap enough for 8 conditions × 5 seeds.

### 8.3 LIBERO
LIBERO (Liu et al., NeurIPS 2023) is a benchmark on robosuite (MuJoCo) with a Franka Panda and suites of
language-conditioned tasks. Each task has 50 human teleoperated demos.
- **LIBERO-Object** has 10 pick-and-place tasks: "pick up the alphabet soup and place it in the basket" and so
  on. The objects differ; the layout is similar.
- Cameras: an agent view and a wrist (eye-in-hand) view, both 128 × 128.
- The standard evaluation is 20 rollouts per task from fixed initial states, so 200 per policy. We report
  success = the fraction of rollouts that succeed.

**Why LIBERO-Object:**
- Every task involves a grasp, so contact matters.
- It is the suite where BC-Transformer is far from 100 %, so there is room to improve.
- It is standard, so others can compare.

### 8.4 Reinforcement learning (RL) basics
An RL problem is a **Markov decision process**: states, actions, transition dynamics and reward. The agent
maximises the expected discounted return `Σ γᵗ r_t`.

**Policy-gradient methods** adjust the policy parameters along `∇ E[return]`, estimated from sampled episodes.
**Actor–critic** methods add a learned **value function** `V(s)` to reduce variance.

### 8.5 PPO (Proximal Policy Optimization, Schulman et al. 2017)
PPO is an on-policy actor–critic method. The steps:
1. Collect a batch with the current policy across many parallel environments.
2. Compute **advantages** `A_t` with **GAE(λ)** (generalised advantage estimation: an exponentially weighted mix
   of n-step TD errors; λ = 0.95 trades bias against variance).
3. Update with the **clipped surrogate**: `L = E[min(ρ_t A_t, clip(ρ_t, 1−ε, 1+ε) A_t)]`, where
   `ρ_t = π_new(a|s)/π_old(a|s)` and ε = 0.2. Clipping prevents destructively large updates.
4. Run a few epochs over the batch.

**Our settings (`svc/rl/train_ppo.py`):**
- 16 parallel envs (`SubprocVecEnv`), batch 4096, 5 epochs per update;
- learning rate 3e-4, γ = 0.99, GAE λ = 0.95, clip 0.2, value coefficient 0.5;
- gradient-norm clip 0.5, entropy coefficient 0;
- separate 256-256 policy and value MLPs, initial log-std −0.5;
- `VecNormalize`: running mean/std normalisation of observations and rewards, clip 10.

**Why PPO over SAC:**
- PPO is robust, parallelises over CPU environments, and is the standard in sim-heavy robotics RL (legged,
  dexterous).
- SAC is off-policy and more sample-efficient, but its replay buffer and per-step updates suit cheap
  environments less well when the expensive part is the physics plus our estimator.

SAC (Soft Actor-Critic: maximum-entropy, twin Q-networks, automatic temperature) is implemented as an option
(block C); its results are not part of the claims.

### 8.6 Reward design
- **Sparse reward** (+1 on success only) is clean but hard to learn from.
- **Dense hand-made rewards** (e.g. minus the distance to a goal) speed learning but can create local optima.
  Hovering near the goal can earn more than finishing.
- **Potential-based shaping** (Ng, Harada & Russell 1999): add `F = γΦ(s') − Φ(s)` for any potential `Φ`.
  This provably **does not change the optimal policy**: the shaping terms telescope along any trajectory. It
  still gives a dense learning signal.
  - Our potential rises through approach → grasp → lift → over the tray → low over it → resting on the tray.
  - It is bounded, so it cannot outweigh the +10 success.
- **Reward hacking:** the agent finds an unintended way to collect reward. Our pilot 8:
  - a "miss" penalty for doing nothing made *knocking the object off* (ending the episode early, saving the time
    cost) the cheapest outcome;
  - the fix was to make every failure pay the remaining time cost, and to keep `miss (1.5) < lost (3)`.

### 8.7 Residual RL, demonstration resets and curricula
- **Residual RL:** the policy outputs a *correction* on top of a base controller (here, a scripted pick-and-place
  path). It explores in a small, useful space. Our policies set:
  - the pace along the path;
  - a bounded offset (±7 cm);
  - the grip rate.

  Free Cartesian control learned the full gripper task in 0 of 15 seeds. With residual control all of them
  learned.
- **Demonstration resets** (as in "reverse curriculum" and DeepMimic-style reference-state initialisation): start
  some episodes part-way along a demonstration, so the agent sees success early. We hand over 80 % of episodes
  part-way along the scripted plan (`demo_reset = 0.8`); half of those before the lift.
- **Exploration collapse:** with an entropy coefficient of 0 and a small initial std, some seeds converge to doing
  nothing. That is why we run 3 seeds per cell and report evaluation from the *full task*, not training shares.

### 8.8 Observation normalisation and why scale matters
Neural networks train best when inputs are about unit scale. We scale the force features by hand (forces /5 N,
moments /0.5 N·m) and then apply `VecNormalize`.

When masking force for an ablation, we set the features to their **training mean**, which is 0 after
`VecNormalize`. Setting them to raw 0 would be an out-of-distribution input.

---

## 9. Statistics used in the evaluation

### 9.1 Seeds and why variance matters
Training a policy with a different random seed gives a different policy. LIBERO seeds differ by up to ±0.15 in
success. One run proves nothing, so we use 5 seeds for LIBERO and 3 for RL.

### 9.2 Bootstrap confidence intervals
**The bootstrap** resamples the data with replacement many times (10 000 here), recomputes the statistic each
time, and takes the 2.5 and 97.5 percentiles as a 95 % interval. It needs no normality assumption.

**Hierarchical (two-level) bootstrap:** first resample seeds, then tasks or episodes within each seed. This
respects the two sources of variance: between training runs and between test episodes.

**Paired by seed:** when comparing two conditions trained or tested with the same seed, resample the
*differences* per seed. That removes the shared variance.

### 9.3 Hypothesis tests we used

| Test | What it compares | Where |
|---|---|---|
| Welch t-test on per-seed means (seeds are the unit of replication), plus a Wilcoxon signed-rank test over tasks | condition vs plain | LIBERO: p = 0.014 svc_point vs plain; G0 oracle vs plain Welch p = 0.036, Wilcoxon over tasks p = 0.02 |
| **McNemar's test** | the *same episodes* under two conditions; uses only discordant pairs | force masking: masked vs unmasked on identical seeds (p < 1e-15) |
| Two-proportion z test | two success rates from independent samples | pilot 11 crush rates |

### 9.4 Effect size, not just p-values
We always report the difference with its interval (e.g. +0.107 [+0.022, +0.195]), not only "significant". An
interval that includes 0 is reported as "no evidence of a difference", not as "no difference".

---

## 10. Simulation-to-reality (sim-to-real)

### 10.1 The reality gap
A policy or estimator built in simulation may fail on hardware because of:
- wrong physical parameters;
- unmodelled effects (backlash, cable forces, thermal drift);
- sensor differences;
- latency.

### 10.2 Standard tools

| Tool | What it does |
|---|---|
| **System identification** | measure the real parameters and put them into the model; our online friction ID is a small instance |
| **Domain randomisation** (Tobin et al.; OpenAI's dexterous hand) | train or test across random parameters, so the real robot looks like one more sample. We randomise damping, friction, armature, link masses, `k_t` and noise scale per episode, while the estimator keeps the nominal model, as it would on hardware |
| **Realism ladders** | add one real-world effect at a time and measure its impact (our "Wave A"): lag, stale reads, current bias, `k_t` drift, encoder offset, load-dependent friction, gripper effort limit |
| **Residual physics / learned corrections** | learn the model error on top of physics; we built a learned likelihood term (`svc/estimator/learned.py`), but keep it off (section 11) |
| **Interface design** | make the policy's input something that looks the same in sim and real. Our image overlay is that kind of interface |

### 10.3 Why a physics-based estimator transfers better than a learned one
A learned estimator trained in simulation can fit simulator-specific patterns: the contact solver's softness,
exact noise statistics. A model-based estimator uses only:
- the robot's own description (masses, kinematics);
- a short calibration (noise σ, friction).

Both can be measured on the real robot. The remaining risks are known and listed: current offset, load-dependent
gear friction, backlash.

---

## 11. Learned components we built and switched off

**The learned likelihood (`ContactPriorNet`):**
- Architecture: a 1-D convolutional encoder over the last 32 steps of `[r, q, q̇]` → GRU → (a) P(contact) per group
  and (b) a categorical distribution over each group's anchor points.
- It could multiply the physics likelihood (`L_phys · L_θ^β`), or be used alone (a UniTac-style baseline).

**Why it is off:**
- An early "win" came from a **data leak**: train and test windows were cut from the same episodes.
- With an episode-level split it no longer beat physics.
- The rule "a learned term stays off until it beats physics on a clean split" is part of the method's ideology.

---

## 12. Tactile and force sensing hardware (for comparison questions)

| Technology | How it works | Pros / cons |
|---|---|---|
| Wrist F/T sensor (ATI Nano/Mini, Robotiq FT 300) | strain gauges on a flexure, 6 axes | accurate wrench; thousands of $, fragile, sees only beyond the wrist, no contact location |
| Joint torque sensors (KUKA iiwa, Franka) | strain gauges in each joint | whole-arm sensing; expensive robots only |
| Vision-based tactile (GelSight, DIGIT) | a camera images a deforming gel | very high spatial resolution and shear; bulky fingertips, wear, slow |
| Piezoresistive / capacitive skins | arrays of pressure cells | wide coverage; wiring, calibration drift, low resolution |
| Magnetic (ReSkin, AnySkin) | Hall sensors under a magnetised elastomer | cheap, replaceable skin; magnetic interference |
| **Motor current (ours, CaT)** | the servos' own current | free and already there; noisy, low bandwidth, confounded with dynamics and friction, blind where no joint feels the force |

---

## 13. The related work, one line each (details in Part 4)

| Work | Key point |
|---|---|
| Contact Particle Filter (Manuelli & Tedrake 2016) | particles on the robot surface with a friction-cone QP likelihood, using joint torque sensors. Our estimator is in this family |
| Liang et al. ICRA 2021 | contact localisation on moving arms without torque sensing |
| MCP-EP (2023) | multi-contact localisation and force identification from proprioception |
| Haddadin et al. 2017 | survey of collision detection, isolation and identification; the momentum observer |
| Current as Touch (CaT, 2026) | raw current + joint positions, 10 frames, into an ACT policy on a dexterous hand; learned per hand and task |
| Visible Touch (2026) | tactile readings drawn into the image for LIBERO BC-T, miniVLA, π0.5. Needs a tactile sensor at train and test time |
| TAP-VLA | a tactile shear field drawn on the image |
| TactX | a shared latent across three tactile sensors, trained on paired data |
| FACTR 2 / NEXT | learned external-torque estimate from ~10 min of free motion; end effector only |
| CoPRE | contact yes/no from proprioceptive history |
| NoContactNoWorries | per-finger contact from RGB-D + current with labels |
| Adaptive vision–torque fusion | a learned gate that ignores torque in free motion |
| Visual predicted force | force from the visible deformation of a soft (Fin Ray) finger |

Continue with Part 2: `02_architecture.md`.
