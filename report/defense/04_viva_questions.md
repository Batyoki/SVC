# Part 4. Viva question bank (1 of 2): motivation, novelty, physics, estimator, estimator results

**Format.** Each question has:
- **A:** the answer to say, short, in plain words;
- **Why / evidence:** the justification, numbers and where they come from. Use it if they push.

When an answer is "we don't know yet", saying so plainly is stronger than guessing. Examiners test honesty as much
as knowledge.

The second file (`05_viva_questions_part2.md`) covers imitation learning, cross-sensor tests, the software F/T
sensor, RL, statistics, sim-to-real, code, hostile questions and future work.

---

## 0. The ten most likely questions (60-second answers)

**Q0.1 In one sentence, what did you do?**
A: We turned the current that every servo already reports into an estimate of touch: whether there is contact,
where, how hard, and how sure we are. We drew it into the camera image so an unmodified policy can use it, and
showed in simulation that it improves an imitation policy (0.72 → 0.91), works as a software force sensor, and can
replace force sensors for RL on a weight-sorting task.

**Q0.2 What is new compared with Current as Touch and Visible Touch?**
A: Three things.
1. A *physical* contact estimate (location, force, confidence, identifiability) from current alone. CaT learns a
   compliance target inside one policy, with no location or confidence.
2. The contact *image* is sensor-agnostic. A policy trained on current-based contact runs unchanged on perfect
   contact (−0.003), and beats a policy trained on perfect contact (+0.107). Visible Touch needs its tactile
   sensor at both train and test time.
3. Physical quantities extrapolate. The current-based mass sorts weights at 0.96 tray accuracy and holds 0.94–1.00
   on unseen masses, while the CaT-style raw input under the same PPO sorts at chance.

**Q0.3 Is the estimator itself new?**
A: No, and we don't claim it. It belongs to the Contact Particle Filter family (Manuelli & Tedrake 2016). Our
contributions around it:
- running it on commodity servo current across very different embodiments;
- online friction identification;
- the zero-anchored detection curve and anchors;
- multi-group sweeps;
- a Cramér–Rao identifiability analysis;
- and above all, how its output is represented and used.

**Q0.4 Why should a policy care where the contact is drawn?**
A: Image encoders are good at spatial patterns. Drawing the contact on the finger in the image aligns the
information with what the network already looks at.
- Evidence: the same signal given as numbers in the state vector scored 0.67 (no better than plain, 0.72), while
  drawn it scored 0.91.
- A dot on the gripper that is always shown ("markers", 0.717), or a filled/empty dot for contact yes/no
  ("binary", 0.719), did not help. The *location* is what matters.

**Q0.5 Everything is in simulation. Why believe it transfers?**
A: The estimator uses only the robot's description and a short calibration, nothing learned from the simulator.
- The simulated servos have real-servo properties: quantisation, noise, randomised `k_t`, friction, mass and
  damping, while the estimator keeps the nominal model.
- We measured real-bus effects one at a time (Wave A).
- We know which ones matter: current offset and load-dependent gear friction. We know which do not: lag, stale
  reads, `k_t` drift, encoder offsets.
- The hardware plan targets exactly those.
- We do not claim hardware results.

**Q0.6 Why does the current-based overlay beat the perfect overlay?**
A: We don't have a proven explanation.
- **Ruled out: flicker.** Per episode, true contact switches on and off 2.7 times, the estimator 3.0 times, so the
  perfect overlay does not flicker more.
- **Ruled out: matching the estimator's error rates.** A policy trained on perfect contact with fitted noise
  (5 seeds) no longer drops when the source changes (+0.002), but stays at the perfect-trained level: 0.80 vs 0.914.
- **Ruled out: overlay coverage.** The perfect overlay covers 3× more of the wrist image (3.10 % vs 0.85 % of
  pixels). But the noise-matched overlay covers only 0.93 %, like current's, and still reaches only 0.80.
- **What we can say:** the swap drop is explained by error statistics; the higher, steadier level is not.
  Current-trained seeds have sd 0.025; perfect-trained 0.094; noise-matched 0.16.
- **Remaining hypotheses:**
  - error *timing*: the noise model flickers 1.8× as often as the real estimator; real misses come in runs;
  - errors that follow the robot's own motion (false alarms during fast moves or gripper closing), which no noise
    model driven by ground truth can produce;
  - true contact forces spike, so the perfect overlay's arrows saturate.
- **Test for timing:** noise model v2 with real run lengths, one 5-seed batch.

**Q0.7 Where does it fail?**
A:
- Palms, upper arms and saturated motors. Physics: no joint, or no unsaturated joint, feels the force there. The
  Cramér–Rao maps predict it.
- Light contacts under 2 N on stiff, noisy joints (the ViperX jaws).
- The uncertainty is overconfident: the 90 % region covers 70–80 %.
- In RL, the LEAP hand results are seed-fragile.

**Q0.8 Why not just buy an F/T sensor?**
A: An F/T sensor:
- costs thousands of dollars and is fragile;
- adds wiring;
- sees only forces beyond the wrist;
- does not say *where* the contact is.

Most low-cost arms and hands (ViperX, ALOHA, LEAP) have none. SVC needs no hardware, covers every link that a joint
can feel, and gives location. On a robot that has an F/T sensor, SVC is complementary: the same contact image can
be filled by any source.

**Q0.9 What is the most important number?**
A: +0.107 [+0.022, +0.195]. A policy trained on current-based contact outperforms one trained on perfect contact,
when both are given perfect contact. That says the current-based contact image is a better training signal than an
ideal sensor's, and that one picture works for any sensor.

**Q0.10 What would you do with three more months?**
A:
1. Hardware validation on a ViperX 300 s: calibration, press tests against a force gauge, weighing, the overlay on
   the wrist camera.
2. Fix the bias fit on the UR5e hand.
3. Calibrated uncertainty with conformal prediction.
4. A second imitation architecture (ACT or diffusion policy).

---

## A. Motivation and problem framing

**A1. Why is contact important in manipulation?**
A: Grasping, placing, inserting and wiping succeed or fail at the moment of contact. Contact tells the robot:
- that it has touched;
- how hard it is pressing;
- whether the object is held, slipping or set down.

Why / evidence: In LIBERO, giving the policy perfect contact information (G0 gate) raised success from 0.727 to
0.887 (Welch p = 0.036; it won 8 of 10 tasks).

**A2. Why can't a camera see contact?**
A: Contact happens behind the object, under the fingertip, or across a gap of millimetres. A 128 × 128 camera
cannot resolve whether a finger touches, or how hard. Occlusion makes it worse at exactly the moment of grasp.
Why / evidence: Vision-only contact detection reported F1 0.51 under occlusion (NoContactNoWorries). Our wrist
camera sees only 12–44 % of the space around the gripper (fusion analysis).

**A3. What does "sensorless" mean, given that you use current sensors?**
A: No sensors *added* for touch: no tactile skin, no F/T sensor, no joint torque sensors. We use only what a
commodity servo bus already reports: current, position, velocity. The estimator also never looks at the scene or
the objects.

**A4. Who would use this?**
A: Anyone with low-cost servo robots: ALOHA-style teleoperation arms, the ViperX or WidowX, LEAP hands, hobby and
education arms, and research labs that cannot fit tactile sensors to every finger. It also helps robots that do
have sensors, as an extra source and as a sensor-agnostic training signal.

**A5. Why these robots (ViperX, UR5e + LEAP, ViperX + LEAP, Panda)?**
A:
- **ViperX 300 s:** the ALOHA arm, Dynamixel servos, a parallel gripper. It is the low-cost reference.
- **LEAP hand:** a 16-servo dexterous hand with no tactile sensors.
- **UR5e + LEAP:** a heavy industrial arm with a dexterous hand and no F/T sensor.
- **ViperX + LEAP:** a low-cost arm carrying a dexterous hand.
- **Franka Panda:** required by LIBERO, the standard imitation benchmark.
- **WidowX 250 s:** a transfer test (noise recalibration only).

Spanning gripper vs hand and light vs heavy arms tests the "only a robot file changes" claim.

**A6. What are the research questions?**
A:
- **H1:** can contact be located from current alone, across embodiments?
- **C2:** where is contact identifiable at all?
- **G0:** does visible perfect contact help a policy?
- **Main:** how much does the sensorless overlay recover?
- **Wave A:** is it robust to real-servo effects?
- **F1:** does a camera help localise?
- **F3:** a software F/T sensor?
- **F5:** can RL use it instead of F/T + tactile?
- **D1** (novelty): is the contact image sensor-agnostic?

**A7. What is your hypothesis, and how could it have been falsified?**
A: Hypothesis: the servo current carries enough contact information to (a) localise contact on movable links and
(b) improve a policy when shown in the image. It could have failed:
- if H1 gave near-chance F1;
- if the overlay did not beat plain;
- if the *markers* or *binary* controls did as well. That would mean any visual cue helps, not contact.

None of these happened. The RL grasp task did falsify a naive version ("force always helps"): on the gripper,
blind ties every force channel.

---

## B. Novelty and related work

**B1. What exactly is Current as Touch (CaT), and how do you differ?**
A: CaT feeds raw current and joint positions (10 frames) into an ACT imitation policy on a dexterous hand, learned
per hand and task. It outputs a compliance target. We differ in four ways:
1. We estimate physical quantities: location, force, mass, confidence.
2. We work across embodiments with only a model file changing.
3. We show the representation is sensor-agnostic.
4. We test extrapolation.

Why / evidence:
- Under our PPO on weight sorting, the CaT-style input timed out on 2 of 3 seeds and sorted at chance (0.50) on the
  third. svc: tray accuracy 0.89–0.99.
- On out-of-range masses svc holds 0.94–1.00. CaT itself reports 41.7 % stable grasps at its out-of-range 350 g
  load (different task and robot, for scale only).
- Caveat: our CaT baseline is their input recipe under *our* PPO, not their ACT pipeline on hardware.

**B2. Isn't the information in raw current anyway? Then why the physics?**
A: Yes, the information is there. A supervised MLP on the CaT input reads payload class well (sort accuracy
0.84–0.93 vs 0.78–0.84 for our physical m̂). But it is:
- **fragile:** encoder zero offsets (±0.5°) drop it to 0.55–0.66, while m̂ stays at 0.78–0.84;
- only recovered with offset augmentation (0.79–0.86);
- **hard to learn by RL:** the CaT-style input failed under PPO.

The physics model gives the quantity in newtons and kilograms with a σ, which is robust to these effects and usable
inside controllers. That is the roadmap's D3 probe.

**B3. What is Visible Touch and why is your result stronger?**
A: Visible Touch draws tactile-sensor readings into the image for imitation policies (LIBERO BC-T, miniVLA, π0.5).
It needs the tactile sensor during training and deployment. We draw current-based contact, need no sensor, and
show the same picture works whichever source fills it. A policy trained on our current-based picture works with
perfect contact unchanged.

**B4. What is the Contact Particle Filter, and what did you take from it?**
A: Manuelli & Tedrake (IROS 2016) localise external contacts on a robot from joint torque sensors. They use
particles on the robot surface, a friction-cone QP likelihood and re-initialisation. We take that structure. We
add:
- commodity servo current instead of torque sensors;
- online friction ID;
- anchors and anchor re-seeding;
- a zero-anchored Hill detection curve;
- multi-group sweeps;
- the CRLB covariance;
- the image interface.

**B5. What about Liang et al. (ICRA 2021) and MCP-EP?**
A: Both localise contacts on arms from proprioception without torque sensing (Liang: arms in motion; MCP-EP: several
simultaneous contacts with force identification). They confirm that proprioceptive localisation is feasible. We
go further downstream: the representation for policies, the software F/T sensor, RL, and the sensor-agnostic test.
Our estimator is in the same family.

**B6. FACTR 2 / NEXT learn external torque from free motion. Why not do that?**
A:
- It needs about 10 minutes of training data per arm.
- It gives force at the end effector only, with no location.
- A learned model may not extrapolate to unseen loads.

Our physics model needs only the robot description and a short calibration. Fairness note: in simulation the physics
model is exact up to domain randomisation, so a physics-vs-learned comparison in simulation is biased toward us. We
parked that comparison for hardware.

**B7. TactX swaps between tactile sensors. Isn't that the same as your sensor-agnostic claim?**
A: TactX learns a shared latent from *paired* data across three *tactile* sensors (27.5 → 45.9 % zero-shot). We need
no paired data, cross from current to perfect contact, and the interface is a physical drawing, not a learned
latent.

**B8. CoPRE, NoContactNoWorries and adaptive vision–torque fusion?**
A:
- **CoPRE:** contact yes/no from proprioceptive history (74 % recall at 3.5 N). No location, force or confidence.
- **NoContactNoWorries:** per-finger contact from RGB-D + current, trained with labels.
- **Adaptive fusion:** a learned gate that ignores torque in free motion (+14 %), without calibrated confidence.

We give location, force and calibrated confidence, from physics, without labels.

**B9. Is drawing information into images ("visual prompting") itself new?**
A: No. Visible Touch, TAP-VLA and visual-prompting work do it. What is new is drawing *current-based* contact, and
showing that the drawing is a sensor-agnostic interface with a training-signal advantage.

**B10. What would you put in the title of a paper?**
A: Something like: "One contact image, any sensor: motor-current touch for visuomotor policies." The headline is
the cross-sensor result (+0.107), supported by H1, the LIBERO sweep and the weight-sorting RL.

---

## C. Physics: current, torque, dynamics, the observer

**C1. Why is current proportional to torque?**
A: In a DC or brushless motor the electromagnetic torque is K_m × current. Through a gearbox (ratio N, efficiency η)
the joint torque is about N·η·K_m·i. We lump this into an effective `k_t` per joint, e.g. 2.4 N·m/A for the
ViperX XM540.
Why / evidence: the datasheet stall torque / stall current gives `k_t`. The values are in `configs/robot/*.yaml`.

**C2. The current also includes gravity, inertia and friction. How do you separate the contact part?**
A: With a model of the robot. The equation of motion says that the motor torque equals inertia + Coriolis +
gravity + friction − external torque. The momentum observer uses the measured current, `q`, `q̇` and the nominal
model to estimate the external part, without accelerations.

**C3. Derive the momentum observer.**
A:
- Momentum `p = M q̇`.
- `ṗ = τ_m − τ_f + τ_ext + Cᵀq̇ − g`, using `Ṁ = C + Cᵀ`.
- Define `r = K[p − p₀ − ∫(τ_m − τ_f + Cᵀq̇ − g + r)]`.
- Then `ṙ = K(τ_ext − r)`: `r` is `τ_ext` through a first-order low-pass with time constant 1/K.

(Part 1 §4.3.)

**C4. Why not compute τ_ext = Mq̈ + Cq̇ + g − τ_m directly?**
A: It needs `q̈`, the second derivative of a quantised encoder (4096 ticks per revolution). That amplifies noise
enormously. The observer integrates instead of differentiating.

**C5. Why K = 40 /s?**
A: The time constant is 25 ms (cutoff about 6.4 Hz). That is fast relative to contact events (presses last hundreds
of ms; impacts were detected in 12 ms median) and slow enough to average current noise. It is a bandwidth/noise
trade-off. On top of it there is a 25 ms output low-pass.

**C6. Why the extra output filter? Doesn't the observer already filter?**
A: The observer filters the *dynamics*, but `r` contains `K·M·q̇` directly, so encoder velocity noise enters
unfiltered, scaled by K·M. The output low-pass cut the Panda residual floor from 4 N·m to 1 N·m. The unfiltered `r`
is kept for fast onset detection in the RL channel.

**C7. How do you get Ṁ and Cᵀq̇?**
A: MuJoCo gives `M` and the bias `Cq̇ + g`, not `Cᵀq̇`. We use `Cᵀq̇ − g = Ṁq̇ − (Cq̇ + g)`, with `Ṁ` by finite
difference of `M` between steps. That needs only `M` and the bias vector from the dynamics library.

**C8. What is in τ_known?**
A: `k_t · i` (the motor torque) + passive forces (springs and damping in the model, excluding gravity compensation,
which the motor supplies) − nominal friction + the identified friction correction.

**C9. What is the residual when there is no contact?**
A: Model error: wrong masses (randomised ±10 %), friction error (largest), current bias and noise, `k_t` error
(±10 %), unmodelled effects. That is why σ is calibrated per joint from contact-free motion, and why friction is
identified online.

**C10. How does domain randomisation create model error?**
A: Each episode multiplies the *true* simulated robot's damping (0.7–1.3), friction (0.5–2), armature (0.8–1.2),
masses (0.9–1.1) and `k_t` (0.9–1.1). The estimator keeps the nominal values, exactly like a real robot whose
parameters are only approximately known.

**C11. What are the quantisation levels, and do they matter?**
A: Current 2.69 mA (Dynamixel X), position 0.088°, velocity 0.229 rpm. They matter most for small joints and light
contacts: 2.69 mA × 1.8 N·m/A ≈ 5 mN·m per step on a wrist servo. Velocity quantisation is the main source of the
`K·M·q̇` noise.

**C12. What about the gripper's rack drive?**
A: The ViperX gripper is a rack-and-pinion slide joint. Its "torque constant" is a force constant (≈ 90 N/A,
≈ 1.8 N·m/A over a 0.02 m pinion). Both jaws are on one servo through a mimic coupling, so the gripper current sees
the *sum* of both jaw loads.

**C13. How do you handle coupled (mimic) joints in the dynamics?**
A: Reduced coordinates. `q_full = A q_red`, `M_red = Aᵀ M A`, and forces are reduced by `Aᵀ`. The estimator
works only with joints that have their own motor and current.

**C14. In LIBERO the Panda is torque-controlled. Where does "current" come from?**
A: For the Panda, the "current" is the commanded motor torque plus Franka-like noise (`k_t = 1`, noise 0.05 N·m,
`configs/robot/panda_libero.yaml`). The LIBERO results therefore test a torque-reporting arm. The current-based
servo benchmarks are the ViperX, LEAP and WidowX probe sets. This is a modelling limitation to state openly.

**C15. Isn't gravity compensation in MuJoCo cheating?**
A: MuJoCo can apply gravity compensation as a passive force. On hardware the motor supplies it, so it shows up in
the current. We add it back into the simulated motor torque (`passive_gravcomp`) and remove it from the "passive"
term. The current therefore includes gravity, as it would on real servos.

**C16. Why gravity feed-forward on the position servos in simulation?**
A: The Menagerie position actuators are softer than real servos and would sag under gravity. A real Dynamixel's
stiff position loop holds the setpoint, so we add `g(q)/kp` to the setpoint. This affects only how the simulated
robot tracks; the estimator sees the resulting current.

**C17. What if the current sensor has an offset?**
A: A constant offset looks like a constant external torque.
- Wave A: a 5 mA offset reduced jaw F1 by 3–4 points and palm F1 by 10.
- Mitigation: estimating the bias online during free motion (the pose-dependent bias fit in the RL channel does
  this for the arm), and taring in a known pose.

**C18. What about k_t drift from heating?**
A: Modelled as a fractional drop per minute. A −5 % `k_t` was harmless in Wave A (±3 F1 points), because a scale
error affects the large gravity torque mostly in poses that are calibrated or tared.

**C19. Does the observer need the joint accelerations or torques of the scene objects?**
A: No. It needs only the robot's own model. Everything not explained by it is "external". That is why a held
object's weight appears as external torque, and why payload compensation and tares exist in the software F/T and
RL channels.

**C20. What is the sampling rate assumption, and is it realistic?**
A: 200 Hz proprioception, 500 Hz physics. A Dynamixel sync-read of current, position and velocity for a handful of
servos at 4 Mbaud supports a few hundred Hz. We have not measured it on our hardware; a lower rate mainly slows
detection. Hardware validation will check it.

---

## D. Friction and calibration

**D1. Why identify friction online?**
A: Friction error is the largest residual term in geared servos (≈ 0.9 N·m on the ViperX elbow). It changes with
temperature, load and wear, so a one-off calibration would go stale.

**D2. Which friction model, and why not Stribeck or LuGre?**
A: Coulomb + viscous, with a smoothed sign (`tanh(q̇/ε)`, ε = 0.02 rad/s). It is linear in its two parameters, so
recursive least squares works online. Stribeck and LuGre add nonlinear parameters and internal states that need
careful excitation and are fragile online.

**D3. Explain the RLS update.**
A: For each joint, the regressor is `φ = [−tanh(q̇/ε), −q̇]` and the target is the raw observer residual.
- Gain `g = Pφ/(λ + φᵀPφ)`.
- `θ ← θ + g(y − φᵀθ)`.
- `P ← (P − gφᵀP)/λ`.
- λ = 0.9995 gives about 10 s of memory at 200 Hz.

**D4. Why fit against a second, uncorrected observer?**
A: If the fitting target already contained the correction, the fit would chase itself, a feedback loop. The raw
observer provides an independent target.

**D5. Why low-pass the regressor?**
A: The observer residual is a K-low-passed version of the disturbance. To fit `y = φᵀθ` consistently, both sides
must have the same dynamics, so `φ` goes through the same first-order filter.

**D6. When is friction not updated, and why?**
A:
- During contact (no group at P ≥ 0.2), otherwise contact force would be learned as friction.
- In the stiction band (|q̇| < 2ε), where friction is anywhere in ±f_s and unidentifiable.
- Near joint limits (within 5 mrad), where the unmodelled limit torque would be learned as friction.
- On the ViperX gripper joint, which has too little free motion; identification raised its σ.

**D7. How is σ calibrated?**
A: From contact-free residuals of the calibration episodes, per joint:
- `σ = std + |mean|`, which also covers bias;
- separately while moving (|q̇| > 2ε) and still (|q̇| < ε);
- at run time, blended by `tanh(|q̇|/2ε)`.

On LIBERO it comes from the first 3 demos of each task, with the first second skipped.

**D8. Why std + |mean| rather than std?**
A: It is conservative. A non-zero mean residual is a bias the likelihood would otherwise treat as signal. Adding it
inflates σ on joints with a systematic error.

**D9. How much calibration data does a new robot need?**
A: In our benchmark, 50 episodes for σ and 50 for tuning the threshold and temperature. For transfer, the WidowX
250 s needed only a σ recalibration to reach F1 0.72–0.78. On hardware, a few minutes of free motion plus a
handful of presses.

**D10. What did the friction-ID check show?**
A: `analysis/check_friction_id.py` compares the identified friction with the true domain-randomised values and
sizes the remaining error. It recovers the planted parameters in the unit test
(`test_friction_id_recovers_parameters`). It was excluded on the ViperX gripper because it hurt there.

---

## E. Contact model, likelihood, solver

**E1. What does the likelihood compute?**
A: For each candidate surface point: the smallest weighted error between the residual and the torque that *some
admissible push* at that point would cause, `e(x) = min_{f ∈ cone} ‖(r − Jp(x)ᵀ f)/σ‖²`. The likelihood is
`exp(−e/2T)`.

**E2. Why a friction cone? Why not fit any 3-D force?**
A: An unconstrained 3-D force can explain almost any residual at almost any point, including *pulling* forces the
world cannot exert. The cone allows only pushes within the friction limit. That rules out impossible explanations,
sharpens localisation and gives a physical force estimate.

**E3. Why μ = 0.6, when the true friction is 0.5–1.0?**
A: It is a typical value. The cone's main job is to exclude pulls and extreme shear; the exact μ matters little.
If true friction is higher, a strongly tangential force lands on the cone edge with a slightly larger error. The
push scenario includes 20 % pulls and shear outside the cone, and they raised palm false alarms (9.3 %). That is a
documented limit.

**E4. Why linearise the cone with 6 edges?**
A: A polyhedral cone turns the problem into non-negative least squares (`f = Dλ`, λ ≥ 0), which is easy to solve in
batch. Six edges is the usual accuracy/cost compromise. More edges approximate the circle better but slow every
fit.

**E5. Why FISTA instead of scipy's NNLS or OSQP?**
A: We solve hundreds of tiny QPs per step (particles + anchors × groups). FISTA is projected gradient with Nesterov
momentum, and runs on all of them at once as tensor operations. Per-problem solvers loop in Python. 80 iterations
with step 1/L converge well for these small, well-conditioned problems (ridge 1e-6).

**E6. What is L in FISTA?**
A: The Lipschitz constant of the gradient: the largest eigenvalue of `Q = AᵀA`. A step of 1/L guarantees descent.
We compute it per problem with `eigvalsh`.

**E7. Is the point-contact assumption valid for a fingertip pressed on a box face?**
A: A patch contact on one link is equivalent to a resultant force at some point plus a small torsional moment. The
estimator returns a single point and force; the ground truth is the force-weighted centroid. The location errors we
report include this approximation.

**E8. What if the object pulls (adhesion, a hook)?**
A: That is outside the friction-cone model, so the fit is poor or attributed elsewhere. The push scenario measured
it: external pulls raised false alarms. In manipulation, contacts are almost always pushes.

**E9. How accurate is the force estimate?**
A: On the LIBERO groups, the real estimator's median direction error is 14–23° and its median magnitude ratio is
about 0.9–1.3. These values were measured on demos 30–49 when fitting the noise model. With few joints upstream,
several force directions produce nearly the same torques, so the direction is only weakly identifiable; the CRLB
predicts this. In the RL channel the wrench error is 0.6 N (ViperX, free motion) to 3.5 N (UR5e).

**E10. What happens with no contact at all?**
A: The best fit's error is close to `e_null`, the gap is small, the Hill curve gives P near 0, and the filter is
reset. Exactly 0 evidence gives exactly 0 probability. No ghost blobs.

**E11. Why does the friction cone point inward?**
A: Our normals point out of the robot surface, and the environment can only push *on* the robot, so admissible
forces are `−n + μ·(tangent)`.

**E12. What's the computational cost per step?**
A: Per group, N = 300 particles + the anchors. Building `A = JpᵀD` costs N × n × m, Q costs N × m², FISTA costs
80 × N × m², with m = 6 and n ≤ 22. These are small dense tensor operations in NumPy. The estimator is not yet
profiled for hard real-time. The cone fit is the hot spot to port to C++ or GPU.

---

## F. Particle filter, detection, multiple contacts

**F1. Why a particle filter rather than a Kalman filter?**
A: The posterior over contact location on a curved, disconnected surface is multimodal: two faces of a jaw can
explain the same torque. A Kalman filter's single Gaussian would average them into a point inside the link.
Particles represent several modes.

**F2. Why particles on surface samples instead of continuous positions?**
A: Particles are indices into ~1500 area-uniform samples. "Move and re-project onto the surface" becomes a hop on a
kNN graph, with no geometry code. All candidates' Jacobians are computed in one batch.

**F3. How do particles move?**
A: 2 rounds of hopping to a random neighbour with probability 0.5, plus 2 % re-initialised uniformly. The fresh ones
let the filter catch a contact that jumps elsewhere.

**F4. When do you resample, and how?**
A: When the effective sample size `1/Σw²` drops below half the particles. We use systematic resampling: one random
offset, evenly spaced picks. It has low variance and is O(N).

**F5. What are anchors and why are they needed?**
A: A fixed farthest-point subset of each surface, always evaluated alongside the particles. Detection uses particles
+ anchors, so whether a contact is detected does not depend on where the particles happen to be. If an anchor beats
every particle clearly, a quarter of the particles are re-seeded there.

**F6. How is detection decided?**
A: `gap = ‖r/σ‖² − min e(x)`: how much better the best contact explains the residual than no contact. This is a
generalised likelihood-ratio statistic. `P = gᵏ/(gᵏ + θᵏ)`, then a 50/50 moving average.

**F7. Why a Hill curve, not a logistic?**
A: The logistic gives a non-zero probability at zero evidence: 0.27 for LEAP's threshold, which drew ghost blobs on
a palm no joint can feel. The Hill curve is 0 at zero evidence and 0.5 at the threshold, with k ≥ 4 keeping
noise-level gaps faint.

**F8. How were the thresholds chosen?**
A: On the tuning split (episodes 50–99; LIBERO demos 3–12), maximising F1 subject to false alarms ≤ 5 %.
- ViperX θ = 16.
- Panda θ = 64, because 16 gave 33 % false alarms on the hand.
- The plain best-F1 rule picked 27 % false alarms. We consider false alarms worse for an overlay than a slight
  delay.

**F9. Why does the threshold need tuning if it is a chi-square statistic?**
A: Because we take the best of hundreds of candidates, the gap is biased upward under noise (the look-elsewhere
effect), and model error is not white Gaussian. The theoretical chi-square threshold would give far too many false
alarms.

**F10. What is the temperature T?**
A: A divisor on the log-likelihood. T > 1 flattens it to account for model error, so particles don't collapse onto
a wrong point. Panda T = 10; ViperX T = 1.

**F11. How are simultaneous contacts on two jaws handled?**
A: Groups are ordered by how well each explains the full residual alone. In two sweeps, each group is fitted to the
residual minus the torques explained by the other groups that are "on" (P > 0.5). It is a Gibbs or
coordinate-descent approximation to the joint problem, avoiding a combinatorial search over point pairs.

**F12. Why reset a group's filter when evidence disappears?**
A: After a release, an old particle cloud would bias where the next contact is placed. Resetting means a new contact
is found from scratch, helped by the anchors.

**F13. Two contacts on the same group?**
A: Not modelled. One contact per group. Two contacts on one finger are seen as one resultant. This is a limitation,
rare for the tasks we tested.

**F14. What do the outputs mean: mean, cov, MAP, cov_crlb?**
A:
- `mean` / `cov`: the particle cloud's weighted moments (where the filter thinks the contact is, and how spread it
  is).
- `map_point`: the single most likely sample.
- `force`: that sample's cone-fit force.
- `cov_crlb`: the physical lower bound on location uncertainty at that point.

The `svc_point` overlay uses the MAP point; `svc_posterior` draws `cov + cov_crlb`.

---

## G. Identifiability and the Cramér–Rao bound

**G1. What does the CRLB tell you here?**
A: The best possible precision of the contact location from joint torques, for any unbiased estimator, given the
noise. It separates "our method is bad" from "physics doesn't allow better".

**G2. How is the sensitivity derived?**
A: `τ = Jp(x)ᵀf` with `Jp(x) = Jp(o) − [x−o]×Jr`. Moving the point by `t_i du` changes the torque by
`Jrᵀ(t_i × f)`: only through the moment arm. The force enters through `Jpᵀ`. Stack these into G (n × 5). The
Fisher information is `I = GᵀΣ⁻¹G`. We tested this against finite differences.

**G3. Why is a fixed palm unobservable?**
A: No joint is upstream of a palm bolted to the arm's flange, from the hand's point of view. Within the hand's own
joints, its rows of the Jacobian are zero. The Fisher information is rank-deficient, so no estimator can locate a
palm contact from the hand's servos. The arm's joints feel it only as a net wrench.

**G4. Why does motion help?**
A: Each new pose gives new Jacobian rows, so more independent equations for the same contact. Fisher information adds
over time. ViperX jaws improve 34 → 25 mm, LEAP thumb 31 → 17 mm.

**G5. What are typical bounds?**
A: Distal links with 4 joints upstream: 12–18 mm. Proximal links (1–3 joints): 21–33 mm.

**G6. Why add a prior to the CRLB?**
A: Where the Fisher information is singular, the bound is infinite. A weak prior (3 cm on location, 20 N on force)
keeps it finite, and the rank is reported separately so unidentifiable cases are flagged.

**G7. How is the CRLB used online?**
A: At the MAP point, every step. The bound is added to the particle covariance for the `svc_posterior` overlay and
the coverage score, so the drawn uncertainty never falls below what physics allows.

**G8. What is active probing, and why was it dropped?**
A: Choosing robot motions that maximise information about the contact. In a feasibility study it was only 0–16 %
better than random motion, not worth the complexity.

**G9. Is the CRLB tight?**
A: It is a lower bound for unbiased estimators at the true parameters. Ours is biased (priors, the cone, MAP) and
the noise is not white. Our location errors (19–40 mm) sit above the bounds (12–33 mm), as expected.

**G10. Does the CRLB depend on the force?**
A: Yes. The location sensitivity scales with the force (`t_i × f`), so light contacts are harder to locate. The maps
use a 5 N normal press. That also explains why misses are almost all below 2 N.

---

## H. Estimator results and metrics

**H1. What are the held-out detection results?**
A:

| Robot | Group | F1 | False alarms | Location error |
|---|---|---|---|---|
| ViperX | left jaw | 0.687 | 1.4 % | 27.6 mm |
| ViperX | right jaw | 0.615 | 1.2 % | 25.4 mm |
| ViperX | palm | 0.761 | 2.6 % | 19.2 mm |
| LEAP | index | 0.961 | 0.9 % | 20.0 mm |
| LEAP | middle | 0.945 | 1.2 % | 18.6 mm |
| LEAP | ring | 0.939 | 1.0 % | 20.0 mm |
| LEAP | thumb | 0.947 | 1.7 % | 20.5 mm |
| Panda (LIBERO demos 13–49) | left finger | 0.942 | 0.7 % | 39.9 mm |
| Panda | right finger | 0.913 | 0.5 % | 34.6 mm |
| Panda | hand | 0.351 | 2.6 % | 29.6 mm |

False alarms are ≤ 2.6 % everywhere; location errors are 19–40 mm (median per episode).

**H2. Why is LEAP so good and the ViperX jaws poor?**
A:
- **LEAP:** each finger has 4 light servos with low noise (σ 0.02–0.11 N·m). Many joints upstream, clean signals.
- **ViperX jaws:** one gripper servo drives both jaws (one equation for two contacts), and the arm joints are stiff
  and noisy (σ 0.1–0.35 N·m).

The CRLB predicts the same ranking.

**H3. Why is the Panda hand F1 only 0.35?**
A: Hand (palm) contacts in LIBERO are rare and weak: recall 0.28. Few joints distinguish them from finger contacts.
Precision on the fingers is 0.99.

**H4. How is F1 computed?**
A: Per step, predicted contact = P > 0.5; true = the ground-truth group active.
- `F1 = 2TP/(2TP + FP + FN)`.
- False-alarm rate = FP / contact-free steps.
- Groups never touched and never predicted are "None", not 0.

**H5. How is location error computed?**
A: The median, over steps where both the prediction and the truth are "on", of the distance between the MAP point
and the true force-weighted contact centroid. We also report a geodesic version (along the surface) and the
posterior-mean version.

**H6. Is 19–40 mm useful?**
A: For "which finger and which side", yes. For millimetre-precise localisation, no. With the camera prior it drops
to 11–18 mm. For the overlay, the policy needs to see which finger is touching and roughly where; the 0.72 → 0.91
gain shows it is enough.

**H7. What is the detection latency?**
A: Impacts: 12 ms median. Slow presses: 32 ms. This comes from the onset analysis (`detection_latency`: rising
edges after ≥ 0.3 s without contact).

**H8. Is the uncertainty calibrated?**
A: Somewhat overconfident: the 90 % region contains the truth 70–80 % of the time. Planned fix: conformal
calibration of the region size on held-out data.

**H9. What does Wave A show?**
A: Real-servo effects, one at a time, 60 episodes each:
- **harmless (±3 F1 points, ±2 mm):** 5 ms current lag, 2 % stale reads, −5 % `k_t`, ±0.5° encoder offsets;
- **harmful:** a 5 mA current offset (jaw F1 −3/−4, palm −10) and load-dependent gear friction (palm false alarms
  +6.2 %);
- **all together:** palm false alarms 11.9 %.

**H10. What new contact types were tested?**
A:
- **Impacts:** detected in 12 ms median.
- **External pushes by a "hand"**, 20 % outside the cone: palm false alarms up to 9.3 %.
- **Whole-arm contacts:** forearm detected (F1 0.76 press, 0.52 push) but localised poorly (52–66 mm); upper arm
  F1 ≈ 0. Only the shoulder joints sit upstream.

**H11. How do you know the ground truth is right?**
A: A unit test checks that our ground-truth external torque matches MuJoCo's own contact constraint forces. Contacts
come directly from the simulator's contact list.

**H12. Did you look at the test set while tuning?**
A: No. The splits are fixed by episode index (0–49 calibration, 50–99 tuning, 100–199 test) and every reported
number is from the test split. The one leak we found (the learned term's window split) was fixed by switching to
episode-level splits, and the term was then switched off.

---

## I. Camera fusion

**I1. How does the camera help?**
A: A depth camera labels each surface point. "Free" means the camera sees empty space just outside it, so a contact
there is impossible. "Supported" means an object surface is right next to it, so it is more likely. The labels enter
as a log-prior on the cone error.

**I2. How much does it help?**
A: Location error −35 to −43 % on every robot: ViperX 20.1 → 13.1 mm, LEAP 19.1 → 11.5, Panda 31.7 → 18.2.
Ruling out free space alone does almost nothing, because the cameras see only 12–44 % of the space around the
gripper. The *support* bonus does the work.

**I3. What is "tip, not create"?**
A: The camera may push a borderline current-based detection over the threshold, but only where current alone already
reaches half the threshold. It can never create a contact on a surface no joint can feel. Without this rule, the
unobservable LEAP palm was "detected" 40 % of the time.

**I4. Why isn't fusion used in the LIBERO policies?**
A: It needs depth and scene geometry, and the policy already sees the camera image. The fusion numbers are upper
bounds (exact obstacle geometry, no occlusion). It is a separate result (F1).

**I5. Why depth by ray casting?**
A: `mj_multiRay` gives exact simulated depth on CPU with no GPU. We add 2 mm noise and optional holes. Real depth
sensors have more artefacts (shiny or thin surfaces), which is why the numbers are upper bounds.

**I6. Is the camera prior calibrated?**
A: The free-space weight ε = 1e-4 and the support gain are design parameters. "Tip, not create" makes the result
robust to them: the camera can only reorder evidence, not invent it.

Continue with `05_viva_questions_part2.md`.
