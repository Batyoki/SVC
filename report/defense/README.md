# Viva and defense guide for SVC (Sensorless Visible Contact)

A study pack for the final presentation and the questions after it.

| File | What it is | When to read it |
|---|---|---|
| [01_foundations.md](01_foundations.md) | every concept from zero: Jacobians, dynamics, motors, friction, the momentum observer, contact mechanics, NNLS/FISTA, Bayes, particle filters, CRLB, cameras, BC/LIBERO, PPO, reward shaping, statistics, sim-to-real, sensors, related work | first; read it slowly |
| [02_architecture.md](02_architecture.md) | the whole system 0 → 100, in data-flow order: what each stage does, its equations and parameters, why it was chosen, what was rejected | second |
| [03_code_walkthrough.md](03_code_walkthrough.md) | every package and important function, the tests, the cluster setup, the bugs we fixed, commands to reproduce | with the code open |
| [04_viva_questions.md](04_viva_questions.md) | question bank 1: the 10 most likely questions, then motivation, novelty, physics, friction, likelihood, particle filter, CRLB, estimator results, camera fusion | the last two days |
| [05_viva_questions_part2.md](05_viva_questions_part2.md) | question bank 2: LIBERO, cross-sensor, noise-matched, software F/T, RL, statistics, sim-to-real, code, hostile questions, future work | the last two days |
| [06_audit_notes.md](06_audit_notes.md) | the 2026-11-16 audit: corrections to the lines above (camera prior, weight sort by tray accuracy, location error on detected steps, the withdrawn flicker explanation, the exact permutation test) and ten new questions it creates | last, after both question files |
| [07_final_results_notes.md](07_final_results_notes.md) | the 2026-11-19 final results: oracle controls (the hand group), RL re-evaluation and cold-start scope, sensitivity, learned baseline, guarded UR5e channel; corrections to 06 and ten new questions | last, after 06 |

The slides are `report/slides/SVC_final_presentation.pptx`; the full results deck is `report/slides/SVC_final.pptx`;
the report is `report/main.pdf`.

---

## Study plan

1. **Day 1:** read `01_foundations.md` §1–6 and do the derivations below on paper. Then `02_architecture.md` §0–3.
2. **Day 2:** `01` §7–10, `02` §4–9. Walk through `03_code_walkthrough.md` with `svc/estimator/` open.
3. **Day 3:** both question files. Say each **A:** out loud in under 30 seconds. Cover the answer and test
   yourself.
4. **Morning of:** the pitch, the numbers sheet, and §0 of `04_viva_questions.md`.

### Derivations you should be able to do on a whiteboard
1. `τ_ext = Jp(x)ᵀ f` (virtual work) and `Jp(x) = Jp(o) − [x−o]× Jr`.
2. The momentum observer: `p = Mq̇`, `ṗ = τ_m − τ_f + τ_ext + Cᵀq̇ − g`, `r = K(p − p₀ − ∫(…+ r))` ⇒
   `ṙ = K(τ_ext − r)`.
3. Why `Ṁ = C + Cᵀ` lets you avoid `q̈`.
4. The friction-cone NNLS: `f = Dλ`, `λ ≥ 0`, `min ‖(r − JᵀDλ)/σ‖²`; one projected-gradient step; why the
   step size is 1/L.
5. The detection gap as a likelihood ratio, and the Hill curve vs the logistic at zero evidence.
6. The CRLB sensitivity `∂τ/∂u = Jrᵀ(t × f)`, and why a fixed palm gives a rank-deficient Fisher information.
7. Potential-based shaping, `F = γΦ(s') − Φ(s)`, and why it does not change the optimal policy (telescoping).
8. Projecting a 3-D Gaussian into the image: `Σ₂D = J_π Σ₃D J_πᵀ`.

---

## The 2-minute pitch

> Contact decides whether manipulation succeeds, but cameras can't see it, and force or tactile sensors are
> expensive and absent on most low-cost robots. Yet every servo already reports its current, and current is torque.
>
> SVC removes the robot's own dynamics and friction with a momentum observer and online friction identification.
> It then asks which physically possible push on which point of the gripper explains the remaining torque, and
> tracks the answer with a particle filter: whether there is contact, where, how hard, and how sure. A Cramér–Rao
> analysis tells us where contact is identifiable at all.
>
> Held out, on three embodiments, it detects contact with F1 up to 0.96, at most 2.6 % false alarms and 19–40 mm
> location error.
>
> Drawn into the camera image, it lifts an unmodified LIBERO policy from 0.72 to 0.91 success. A policy trained on
> this current-based picture runs unchanged with perfect contact, and beats a policy trained on perfect contact by
> 0.107: one contact image works for any sensor.
>
> As a software force sensor it weighs objects to 17–70 g. In RL it lets a policy sort objects by weight, 0.43
> placed vs 0.17 without force, matching an ideal sensor with the same features, and it extrapolates to unseen
> masses.
>
> Everything is in simulation with real-servo effects measured one at a time. A hardware validation plan is the
> next step.

---

## Numbers cheat sheet

| What | Number |
|---|---|
| Estimator F1, held out | ViperX jaws 0.62–0.69, palm 0.76; LEAP fingers 0.94–0.96; Panda fingers 0.91–0.94, hand 0.35 |
| False alarms | ≤ 2.6 % everywhere |
| Location error | 19–40 mm (median per episode); with the camera prior 11–18 mm (−35 to −43 %) |
| CRLB | distal links 12–18 mm; proximal 21–33 mm; fixed palm unobservable; motion: ViperX jaws 34 → 25, LEAP thumb 31 → 17 mm |
| Latency | impacts 12 ms median; slow press 32 ms |
| Uncertainty calibration | 90 % region covers 70–80 % (overconfident) |
| Wave A | harmless: 5 ms lag, 2 % stale reads, −5 % k_t, ±0.5° offsets. Harmful: 5 mA offset (palm F1 −10), load friction (palm FA +6.2 %); all together palm FA 11.9 % |
| WidowX transfer | F1 0.72–0.78 with only a noise recalibration |
| G0 gate | oracle 0.887 vs plain 0.727 (3 seeds, Welch p = 0.036) |
| LIBERO main | plain 0.719; markers 0.717; current-in-state 0.670; ec2c 0.745; binary 0.719; **SVC point 0.914 (sd 0.025, p = 0.014)**; SVC posterior 0.819; oracle 0.804 (sd 0.094) |
| Cross-sensor | current → perfect −0.003 [−0.034, +0.031]; perfect → current −0.083 [−0.157, −0.023]; **current-trained vs perfect-trained, on perfect: +0.107 [+0.022, +0.195]**; overlay removed: −0.59 / −0.52 |
| Noise-matched (5 seeds) | swap drop removed: +0.002 (plain −0.083); level 0.80 vs 0.914, −0.115 [−0.254, +0.003]; seed sd 0.16 vs 0.025; overlay coverage 0.93 % vs 0.85 % (perfect 3.10 %); flicker 1.8× the real estimator's |
| Software F/T | ViperX weight 17–38 g, grip ±0.06 N, jaw F1 0.98–0.995; LEAP 40/40 placed, 20–70 g |
| Weighing tricks | dither (stiction otherwise +390 g); carry-pose tare (UR5e ±200 g otherwise) |
| RL grasp, gripper | blind 0.56, svc 0.57, oracle 0.49, current 0.57: no force needed |
| RL grasp, UR5e hand | blind 0/3 seeds; 4/11 force seeds learn; masking: 0.37–0.59 → ≤ 0.16 (McNemar p < 1e-15) |
| RL weight sort (ViperX) | svc 0.43 (tray 0.89–0.99), oracle+mass 0.43, svc_h10 0.34, blind 0.17, oracle 0.08, CaT-style 0.08, current 0.07; svc − blind +0.26 [0.14, 0.37] |
| Out-of-range masses | svc tray accuracy 0.94–1.00; narrow gap 0.77–0.80 |
| svc channel improvements | ViperX wrench 1.65 → 0.58 N, payload 38 → 13 %; UR5e 5.6 → 3.5 N, 39 → 15 %; ViperX + LEAP 4.4 → 1.8 N, 32 → 23 % |
| Key parameters | K = 40 /s (25 ms); output filter 25 ms; μ = 0.6, 6 cone edges, 80 FISTA iterations; 300 particles per group, 1500 surface samples; θ = 16 (ViperX) / 64 (Panda), scale 4; T = 1 / 10; 200 Hz proprioception, 20 Hz RL control |
| Data splits | probe episodes 0–49 calibration, 50–99 tuning, 100–199 test; LIBERO demos 3–12 tuning, 13–49 scoring; 458 / 500 usable replays |
| PPO | 16 envs, batch 4096, 5 epochs, lr 3e-4, γ 0.99, λ 0.95, clip 0.2, 256-256, VecNormalize; 12–15 M steps; eval 150 full-task + 150 handover episodes |

---

## Glossary of acronyms

| Acronym | Meaning |
|---|---|
| SVC | Sensorless Visible Contact (this project) |
| F/T | force/torque (sensor), measures a 6-D wrench |
| DoF | degrees of freedom |
| MJCF | MuJoCo's XML model format (URDF is ROS's) |
| CPF | Contact Particle Filter (Manuelli & Tedrake 2016) |
| NNLS / QP | non-negative least squares / quadratic program |
| FISTA | fast iterative shrinkage-thresholding algorithm (accelerated projected gradient) |
| RLS | recursive least squares |
| GLRT | generalised likelihood ratio test |
| ESS | effective sample size of a particle filter |
| MAP | maximum a posteriori (the most likely point) |
| CRLB | Cramér–Rao lower bound |
| FA | false alarms (false-positive rate on contact-free steps) |
| BC / BC-T | behaviour cloning / LIBERO's BC-Transformer |
| ACT | Action Chunking with Transformers (ALOHA's policy) |
| VLA | vision-language-action model |
| PPO / SAC | Proximal Policy Optimization / Soft Actor-Critic |
| GAE | generalised advantage estimation |
| DR | domain randomisation |
| OSC | operational-space control (LIBERO's Panda controller) |
| CaT | Current as Touch (the 2026 paper we compare with) |
| ec2c | command-vs-execution mismatch (a LIBERO state condition) |
| oracle / oracle_plus | ideal-sensor reference / plus true mass, onset and contact |
| D1–D5 | novelty directions in `report/review/novelty_roadmap_2026-11-14.md` |
