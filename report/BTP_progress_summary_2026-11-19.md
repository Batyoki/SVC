# SVC — Sensorless Visible Contact: BTP progress summary (as of 2026-11-19)

This replaces `BTP_progress_summary_2026-11-18.md`. Since then the oracle controls finished, their reading was
corrected, and every document has a v3 with the final results. The paper and report PDFs are now built.

**One line.** Every servo already reports its motor current, and current is torque. SVC turns that current into a
contact estimate (is there contact, where, how hard, how sure). The estimate is used in three ways: it is drawn into
the camera image for imitation learning, used as a software force/torque (F/T) sensor, and fed into reinforcement
learning (RL). The goal is to stand in for expensive F/T and tactile sensors on low-cost robots.

Everything below is **simulation** (MuJoCo, LIBERO, robosuite). No hardware and no ROS2 were used.

---

## 1. Status at a glance

| Area | State |
|---|---|
| Contact estimator (core method) | **Done.** Tuned and tested on held-out episodes on 3 robots, audited, sensitivity-checked |
| Camera fusion ("free-space prior") | **Done.** Location error −25 to −53 % by contact group |
| Robustness study (Wave A) | **Done**. A severity sweep (Wave B) is coded but was not run |
| Imitation learning (LIBERO, 5 seeds) | **Done.** 0.72 → 0.91 success. Cross-sensor and noise-matched tests done. Oracle controls done: perfect contact drawn on the fingers only matches SVC |
| Software F/T sensor | **Done** on the ViperX gripper and the LEAP hand (weight and placement; not finger-force accuracy) |
| RL | **Done** for grasp (3 robot setups), weight sorting (3), peg, wipe. Re-evaluated with a deterministic reset and from scratch |
| Audit (flaws, claims, fixes) | **Done.** `report/review/audit_2026-11-16.md` (§0–§11) |
| Documents | **Done (v3, 11-19).** Paper and report v3 with PDFs, full and talk decks v3, website v3, viva notes 07. All carry the 11-17 to 11-19 results |
| Hardware | Not started (out of scope by design; see §9) |

---

## 2. Setup

- **Robots.**
  - Interbotix ViperX 300 s with its parallel gripper (main robot).
  - LEAP hand on a UR5e and on the ViperX 300 s.
  - Franka Panda (LIBERO).
  - WidowX 250 s (transfer check).
- **Software.**
  - MuJoCo; LIBERO-Object (10 tasks, 50 demos each) for imitation.
  - Stable-Baselines3 PPO/SAC for RL.
  - Conda envs `svc`, `svc-libero`, `svc-lerobot`.
- **Cluster.**
  - One A100 node and one H100 node; one GPU job per partition at a time; 12 h limit.
  - CPU jobs capped at 64 cores.
  - CPU studies ran on the idle login node.
- **Data splits.**
  - Probe episodes: 0–49 calibration, 50–99 tuning, 100–199 held-out test.
  - LIBERO demos: 0–2 calibration, 3–12 tuning, 13–49 scoring.

## 3. The method (estimator)

1. **Momentum observer** (K = 40/s, 25 ms output filter). It turns motor current into the external joint torque
   without needing acceleration.
2. **Online friction identification** (recursive least squares (RLS), λ = 0.9995). It removes each motor's friction.
3. **Friction-cone fit.** Which physically possible push (μ = 0.6, 6 cone edges, non-negative least squares (NNLS)
   via FISTA) on which point of the robot's surface explains the residual torque?
4. **Detection.** A likelihood-ratio gap mapped through a Hill curve (threshold per robot: ViperX 16, LEAP 4,
   Panda 64).
5. **Particle filter** (300 particles, 1500 surface samples). It tracks contact location and force with uncertainty.
6. **Cramér–Rao bound (CRLB)**. It says where contact is identifiable at all.
7. **Camera fusion.** A free-space prior from depth rays, with a "tip, not create" rule: vision may only raise
   evidence that current already almost supports.
8. **Rendering.** The contact point, arrow and uncertainty are drawn into the policy's camera image.

## 4. Main results

### 4.1 Contact estimation (held-out episodes 100–199)

| Robot | Detection F1 | False alarms | Location error (on detected steps) |
|---|---|---|---|
| ViperX 300 s | jaws 0.62–0.69, palm 0.76 | ≤ 2.6 % | 19–28 mm |
| LEAP hand | 0.94–0.96 | ≤ 2.6 % | 19–21 mm |
| Panda (LIBERO) | fingers 0.91–0.94, hand 0.35 | ≤ 2.6 % | 30–40 mm |

- **Camera prior:** location error 9.7–21.5 mm by group, −25 to −53 %. On the Panda it raises finger false alarms
  from 0.5–0.7 % to 2.1 %.
- **CRLB:** moving the robot during contact sharpens location (ViperX jaws 34 → 25 mm, LEAP thumb 31 → 17 mm).
- **Latency:** 12 ms for impacts, 32 ms for slow presses.
- **Wave A robustness:**
  - Harmless: time lag, stale readings, torque-constant and offset errors.
  - Harmful: current bias and load-dependent friction (palm false alarms up to 11.9 % with all errors together).
  - The upper arm is undetectable.
  - Transfer to the WidowX 250 s keeps F1 0.72–0.78.
- **Audit additions (11-17):**
  - Sensitivity sweep of the hand-picked constants: F1 moves ≤ 0.017 (ViperX) and ≤ 0.032 (LEAP).
  - Learned-torque baseline (MLP, same 50 calibration episodes): contact AUC 0.49 vs the observer's 0.96 on the
    ViperX; 0.988 vs 0.969 on the LEAP.
  - v2 guards (friction gate, particle hold): no gain, so v1 is kept.

### 4.2 Imitation learning (LIBERO-Object, BC transformer, 5 seeds × 200 episodes)

| Overlay the policy sees | Success |
|---|---|
| plain image | 0.719 |
| markers / current-in-state / binary / ec2c (other baselines) | 0.65–0.77 |
| perfect contact ("oracle") | 0.804 (sd 0.094) |
| **SVC point estimate** | **0.914 (sd 0.025)** |

- **Significance.**
  - Exact permutation p = 1/252 = 0.004 one-sided; it passes Holm correction over 7 conditions.
  - Every SVC seed is above every plain seed.
  - Wilcoxon test over the 10 tasks: p = 0.002.
  - No other condition is significant.
- **Cross-sensor result.**
  - A policy trained on the SVC overlay runs unchanged on perfect contact (0.914 → 0.911).
  - A policy trained on perfect contact loses 0.083 when shown SVC.
  - Train-on-SVC beats train-on-perfect by +0.107 [+0.022, +0.195].
  - Removing the overlay costs 0.52–0.59.
- **Noise-matched oracle** (perfect contact with SVC-like noise): the swap loss is gone (+0.002), but the level stays
  0.80, so noise does not explain the level gap.
- **Oracle controls** (11-19, 5 seeds each). Each removes one difference between the perfect-contact overlay and SVC's.

  | Training overlay | On its own overlay | Tested on SVC |
  |---|---|---|
  | Perfect contact, full | 0.804 | 0.721 |
  | Perfect contact, fingers only | **0.898** | 0.760 |
  | Perfect contact, opacity 0.85 | 0.826 | 0.458 |
  | Perfect contact, opacity 0.85 + smoothed arrows | 0.817 | 0.589 |
  | SVC point | 0.914 | 0.914 |

  - Only the hand group matters. On the fingers only, perfect contact equals SVC (Welch p = 0.69) and beats the full
    oracle (one-sided permutation p = 0.044, Welch 0.11; suggestive at 5 seeds).
  - So SVC does not beat perfect contact. It matches perfect contact drawn on the same contact groups.
  - Every control still drops when tested on SVC (sd 0.23–0.26). That is the noise effect noise-matched training removed.

### 4.3 Software force/torque sensor

- **ViperX gripper:** weighs objects to 17–38 g error, grip force within ±0.06 N, jaw contact F1 0.98–0.995.
- **LEAP hand:** 40/40 objects placed, weight error 20–70 g.
- Per-finger force on the LEAP is **not** accurate: F1 0.48–0.86, errors up to 14 N through the near-singular finger
  Jacobian. Do not claim it.

### 4.4 Reinforcement learning (PPO, 3 seeds, 150 evaluation episodes)

Observation sets: blind (joints only), svc (our estimate), oracle (true F/T + tactile), current (raw current),
cat (a Current-as-Touch-style raw current history), svc_basic, svc_h10, oracle_plus.

| Task | Result |
|---|---|
| Grasp, ViperX gripper (residual control on a scripted plan) | All sets tie: blind 0.56, svc 0.57, oracle 0.49, current 0.57 (crushing 0.10–0.25 for every set) |
| Grasp, ViperX + LEAP hand | Blind 0/3 seeds learn; oracle 0.36, svc 0.28 (2 seeds), current 0.15 mean placed |
| Grasp, ViperX free Cartesian control | 0 of 15 seeds learn (exploration failure). This is why residual control is used |
| Grasp, UR5e + LEAP hand | Blind 0/3 seeds learn. 4 of 11 force-informed seeds learn (0.37–0.59). Masking the force input drops them to ≤ 0.16 (McNemar p < 1e-15) |
| **Weight sorting, ViperX** | svc 0.43 placed, tray accuracy 0.90–0.99. oracle_plus matches. Blind 0.17 and sorts at chance. Unseen lighter/heavier masses: tray accuracy 0.94–1.00; a narrower mass gap: 0.77–0.80 |
| Weight sorting, LEAP setups | Nothing learns for any set (0 placed) |
| Peg insertion | Solved blind, so it does not test sensing. A harder v2 is coded but not run |
| Wipe, ViperX + LEAP (RL) | Nothing learns for any set (0 wiped, identical numbers). Cancelled 11-17. On the ViperX gripper a scripted force rule does wipe (svc 3/8, oracle 8/8; blind presses too hard in 7/8) |

- **Re-evaluation (11-18)**, 94 runs × 150 episodes with a deterministic reset:
  - The rankings are unchanged (weight sort svc 0.39, tray accuracy 0.96; blind 0.18).
  - The chunking flaw (F4) is closed.
- **From scratch** (no scripted approach or tare), every policy scores 0.
  - The RL results are about the force-dependent part of the task (grip, carry, sort) on top of a scripted reach.
  - This is a scope condition to state.

## 5. Novelty claimed

1. Current-only contact posterior (location, force, uncertainty, identifiability) on gripper and dexterous hand.
2. Camera free-space prior fused with the current likelihood, with a "tip, not create" rule.
3. Contact drawn into the image as a sensor-agnostic interface. A policy trained on it runs on a perfect sensor
   unchanged, and it reaches the level of perfect contact drawn the same way.
4. Software F/T from current (weighing, grip, placement).
5. Force-informed RL without F/T or tactile hardware: weight sorting and the LEAP grasp need the force signal.

Closest prior work: Visible Touch (arXiv 2609.14156); Current as Touch (arXiv 2607.03529), which is imitation on raw
current with no force model, location or uncertainty. Our `cat` observation set is its simulation baseline.

## 6. Audit findings (2026-11-16 to 11-18)

- **No reported claim is overturned.** Every cheat-sheet number reproduces from its JSON or log. There are 25 + 3
  tests, all passing.
- **Rewordings needed.**
  - Location error is "on detected steps".
  - The camera prior range is −25 to −53 %.
  - Weight sort should be quoted as tray accuracy, because some baseline seeds collapsed in training.
  - The "oracle flickers" explanation is withdrawn.
- **Fixed or closed:** RL evaluation chunking (F4), dataset archive to shared disk, v2 estimator guards (measured,
  not needed), guarded RL force channel (measured, worse, dropped).
- **Shortcomings that stay** (state them):
  - 3 seeds in RL; one main algorithm (PPO).
  - Residual control bounds what sensing can show; RL needs the scripted reach.
  - The LIBERO hand-group explanation rests on 5 seeds (p = 0.044).
  - Panda hand detection is weak (F1 0.35).
  - Simulation only.

## 7. Dropped or negative (logged on purpose)

- Active-probe RL: chosen probing poses only 0–16 % better than random on the CRLB.
- Learned likelihood head: overfits; not used in any number.
- Grip calibration on the LEAP hand: switched off.
- Free-control gripper RL: 0/15 seeds.
- Wipe RL: nothing learned.
- LEAP weight sorting: nothing learned.
- Guarded force channel: worse payload error.
- Reward-variant and SAC chains: cancelled 11-18 at the user's request. They were single-seed runs on cells where
  even the oracle shows no gain.

## 8. Deliverables and where they are

| What | Path |
|---|---|
| Full results deck | `report/slides/SVC_final_v3.pptx` (latest; built by `build_final_deck_v3.js`) |
| Talk deck (black and white, with videos) | `report/slides/SVC_final_presentation_v3.pptx` (built by `build_final_bw_deck_v3.js`) |
| Report | `report/main_v3.pdf` (50 pages), source `report/main_v3.tex` + `report/sections/` |
| Paper | `report/paper/paper_v3.pdf` (9 pages), source `report/paper/paper_v3.tex` |
| Website | `website/site/index_v3.html`, `update_2026-11-19.html` (built by `website/build_update_page_v3.py`) |
| Viva/defense pack | `report/defense/README.md` and files 01–07 (07 = final results and corrections) |
| Audit (flaws, claims, fixes, run log) | `report/review/audit_2026-11-16.md` |
| Run plan for all next steps | `outputs/cmds/audit_plan.sh` |
| Media (videos, graphs per run) | `report/media/`, `data/rl*/…/media/` |

## 9. What is left

- **Software.** Nothing required. Optional: check the 2026 related-work entries against the full papers, and
  proof-read the PDFs.
- **Optional experiments, coded but not run** (none needed for the claims):
  - RL seeds 3–7 on weight sorting.
  - A second imitation architecture.
  - Peg v2.
  - Wave B severity sweep.
- **Hardware (future work).** The estimator only needs current, joint positions and a robot model, so the ViperX 300 s
  and the LEAP hand are natural first targets. Wave A shows that the risks are current bias and load-dependent
  friction, not torque-constant or timing errors. A hardware test would:
  1. Record contact-free calibration motions.
  2. Fit friction and bias.
  3. Check detection, location and weighing against a scale or one borrowed F/T sensor.

  The LIBERO policies (simulated Panda) and the RL policies (simulation, scripted reach) would not transfer as they
  are.
