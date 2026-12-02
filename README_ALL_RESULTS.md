# SVC — Sensorless Visible Contact: everything so far (2026-11-25)

One file with the whole BTP: what the method is, every experiment that was run, how each one performed, what failed,
what is running now, and where every file lives. It replaces nothing: the older summaries
(`report/BTP_progress_summary_2026-11-19.md`, `data/il/RESULTS_v3.md`, `report/review/audit_2026-11-16.md`) stay as
they are, and this file points to them for detail.

**Everything is simulation** (MuJoCo, robosuite, LIBERO). No hardware and no ROS2 were used.

---

## 0. Scorecard (honest)

| Claim | Verdict | Evidence |
|---|---|---|
| Motor current alone gives a usable contact estimate (detect, locate, weigh) | **Yes** | §3: F1 0.62–0.96 by robot, ≤ 2.6 % false alarms, weighing 17–38 g error |
| Drawing the estimate into the camera image helps imitation (LIBERO) | **Yes** | §4: 0.719 → 0.914 success, 5 seeds, p = 0.004 |
| SVC beats perfect contact in LIBERO | **No** | §4: it *matches* perfect contact drawn on the same contact groups (0.914 vs 0.898, p = 0.69) |
| SVC beats Current as Touch and raw current (imitation, weight sort) | **Yes** | §6 A: p ≤ 0.008, 5 seeds |
| SVC beats a real F/T + tactile sensor (imitation, clean) | **No, ties** | §6 A: 0.41 vs 0.42 placed |
| SVC beats a real F/T sensor with few demos | **Yes** | §6 B: 25 demos, right tray 0.96 vs 0.71 (p = 0.05, 3 seeds) |
| SVC beats a drifting real F/T sensor (≥ 1 N offset after tare) | **Yes** | §6 F: 0.99 vs 0.73 right tray |
| SVC survives real-servo current imperfections | **Mostly** | §6 D: all on together 0.98 (with history); weak spot: bias ×3 → 0.87–0.89 |
| SVC beats every baseline in PPO weight sorting | **Yes (one task, one robot)** | §5.2: 5 seeds, every SVC seed above every baseline seed, p = 0.004 vs F/T, CaT, current, blind |
| Force sensing matters for RL grasping | **Mixed** | §5.1: ViperX gripper grasp is a tie (blind 0.55); LEAP grasps are seed luck |
| Anything works on the hand force tasks by RL | **No** | §5: hand weight sort, wipe: 0 for every observation set |
| RL policies work from scratch (no scripted reach) | **No** | §5: every policy 0; the RL results are on top of a scripted reach |

---

## 1. What SVC is

Every servo already reports its motor current, and current is torque. SVC turns that current into a contact estimate
(is there contact, where on the robot, how hard, how sure) and uses it in three ways:

1. **Drawn into the camera image** for imitation learning (a "visible touch" overlay).
2. **As a software F/T sensor** (weigh the held object, grip force, placement).
3. **As an RL observation** (11 numbers on the gripper: wrench, grip, estimated mass m̂, contact onset, P(contact),
   force uncertainty σ_F).

The goal: stand in for expensive F/T and tactile sensors on low-cost robots (Interbotix ViperX 300 s, LEAP hand).

### Estimator pipeline (`svc/estimator/`)

1. Momentum observer (K = 40/s, 25 ms output filter): current → external joint torque without acceleration.
2. Online friction identification (RLS, λ = 0.9995).
3. Friction-cone fit: which physically possible push (μ = 0.6, 6 cone edges, NNLS via FISTA) on which surface point
   explains the residual torque.
4. Detection: likelihood-ratio gap through a Hill curve (threshold ViperX 16, LEAP 4, Panda 64).
5. Particle filter (300 particles, 1500 surface samples): location and force with uncertainty.
6. Cramér–Rao bound (CRLB): where contact is identifiable at all.
7. Camera fusion: free-space prior from depth rays with a "tip, not create" rule (vision may only raise evidence that
   current already nearly supports).
8. Rendering: contact point, arrow and uncertainty drawn into the policy's image.

## 2. Setup

- **Robots:** ViperX 300 s + parallel gripper (main), LEAP hand on a UR5e and on the ViperX 300 s, Franka Panda
  (LIBERO), WidowX 250 s (transfer check).
- **Software:** MuJoCo 3, robosuite, LIBERO-Object (10 tasks × 50 demos), Stable-Baselines3 2.4.1 PPO/SAC.
- **Conda envs:** `~/.conda/envs/svc` (main; **activate it** — the system Python has no MuJoCo), `svc-libero`,
  `svc-lerobot`.
- **Cluster:** node1 (A100 ×4), node2 (H100 ×2). One GPU job per partition per user, 12 h limit; jobs capped at
  64 CPUs out of courtesy. CPU studies run on the 72-core login node at `nice 15`, ≤ 12 processes.
- **Data splits:** probe episodes 0–49 calibration, 50–99 tuning, 100–199 held-out test. RL evaluation seeds
  10000–10149 (deterministic reset, `svc/rl/eval_v2.py`). Imitation demos from seeds 0–2999.
- **Statistics:** one-sided exact permutation test over seeds unless stated. With n seeds per side the smallest
  possible p is 1 / C(2n, n): 0.05 at n = 3, 0.004 at n = 5.

## 3. Contact estimation (held-out probe episodes 100–199)

| Robot | Detection F1 | False alarms | Location error (on detected steps) |
|---|---|---|---|
| ViperX 300 s | jaws 0.62–0.69, palm 0.76 | ≤ 2.6 % | 19–28 mm |
| LEAP hand | 0.94–0.96 | ≤ 2.6 % | 19–21 mm |
| Panda (LIBERO) | fingers 0.91–0.94, hand 0.35 | ≤ 2.6 % | 30–40 mm |

- **Camera prior:** location error −25 to −53 % by contact group (ViperX 20.1 → 13.1 mm, LEAP 19.1 → 11.5,
  Panda 31.7 → 18.2). On the Panda it raises finger false alarms 0.5–0.7 % → 2.1 %.
- **CRLB:** moving during contact sharpens location (ViperX jaws 34 → 25 mm, LEAP thumb 31 → 17 mm).
- **Latency:** 12 ms for impacts, 32 ms for slow presses.
- **Robustness (Wave A):** harmless — lag, stale readings, torque-constant and offset errors. Harmful — current bias
  and load-dependent friction (palm false alarms up to 11.9 % with all errors on). The upper arm is undetectable.
  WidowX 250 s transfer keeps F1 0.72–0.78.
- **Audit checks (11-17):** sensitivity sweep of hand-picked constants moves F1 ≤ 0.017 (ViperX) / ≤ 0.032 (LEAP).
  Learned-torque MLP baseline: contact AUC 0.49 vs observer 0.96 on the ViperX, 0.988 vs 0.969 on the LEAP.
  v2 guards (friction gate, particle hold) gave no gain, so v1 is kept.

## 4. Imitation learning on LIBERO-Object (BC transformer, 5 seeds × 200 episodes)

| What the policy sees | Success |
|---|---|
| Plain image | 0.719 |
| Other overlays (markers, current-in-state, binary, ec2c) | 0.65–0.77 |
| Perfect contact (full oracle) | 0.804 ± 0.094 |
| Perfect contact, fingers only | 0.898 |
| **SVC point estimate** | **0.914 ± 0.025** |

- SVC vs plain: permutation p = 0.004, passes Holm over 7 conditions; every SVC seed above every plain seed;
  Wilcoxon over the 10 tasks p = 0.002.
- **Cross-sensor:** trained on SVC, tested on perfect contact 0.914 → 0.911 (no loss); trained on perfect contact,
  tested on SVC 0.804 → 0.721. Removing the overlay costs 0.52–0.59.
- **Noise-matched oracle:** removes the swap loss (+0.002) but stays at 0.80.
- **Oracle controls:** only the Panda hand group matters. Perfect contact on the fingers only = 0.898 ≈ SVC
  (p = 0.69). **Honest claim: SVC matches perfect contact drawn the same way; it does not beat it.**

## 5. Reinforcement learning (PPO, residual control on a scripted plan, 150 deterministic evaluation episodes)

Observation sets: `blind` (camera + joints), `svc` (ours), `oracle` (true F/T + tactile), `current` (raw motor
current), `cat` (Current-as-Touch recipe: raw current + joint history over 10 steps), `svc_h10` (svc with 10-step
history), `oracle_plus` (true force + true mass, privileged), `svc_basic` (contact flag + force only).

### 5.1 Every task, seeds 0–2 (placed fraction per seed, `report/review/reeval_v2_table.json`)

| Task / robot | blind | current | cat | oracle | svc | svc_h10 | oracle_plus |
|---|---|---|---|---|---|---|---|
| Grasp, ViperX gripper | .53 .56 .55 | .51 .47 .55 | – | .43 .53 .47 | .49 .47 .55 | – | – |
| Grasp, ViperX + LEAP | .00 .01 .00 | .00 .00 .51 | – | .59 .00 .63 | .63 .00 | – | – |
| Grasp, UR5e + LEAP | .00 .00 .00 | .45 .00 .57 | .13 | .00 .00 .37 | **.00 .00 .00** | .00 | .00 |
| **Weight sort, ViperX** | .18 .24 .12 | .00 .00 .17 | .00 .00 .25 | .12 .09 .01 | **.41 .33 .45** | .31 .34 .21 | .41 .32 .43 |
| Weight sort, ViperX + LEAP | 0 0 0 | 0 0 .03 | – | 0 0 0 | 0 0 0 | – | – |
| Weight sort, UR5e + LEAP | 0 0 0 | 0 0 0 | – | 0 0 0 | 0 0 0 | – | – |

Reading it bluntly:

- **ViperX weight sorting is the only RL task where SVC clearly wins** (right-tray accuracy svc 0.96 vs blind 0.56,
  oracle 0.37). Baselines collapse in some seeds (cat and current lost 2 of 3 seeds).
- **ViperX gripper grasp is a tie**: blind 0.55 is as good as any sensor.
- **LEAP grasps are seed luck**: each set either learns (0.37–0.65) or gets 0. **SVC scored 0 on all 3 UR5e + LEAP
  seeds.**
- **Hand weight sorting, wipe:** 0 for every set. Free Cartesian gripper control: 0 of 15 seeds learned (why residual
  control is used). Peg insertion is solved blind, so it tests nothing.
- **From scratch** (no scripted reach or tare): every policy scores 0. The RL results are about the force-dependent
  part (grip, carry, sort) on top of a scripted reach.
- Masking the force input on UR5e + LEAP force-informed seeds drops them to ≤ 0.16 (McNemar p < 1e-15).
- Unseen masses (weight sort, svc): right-tray accuracy 0.94–1.00 for lighter/heavier, 0.77–0.80 for a narrower
  mass gap.

### 5.2 ViperX weight sorting with 5 seeds (seeds 3–4 added 2026-11-24/25)

Same config as seeds 0–2 (8M steps, 16 envs, shaped reward, residual gripper; `outputs/cmds/ws_seeds34.sh`).
150 deterministic evaluation episodes per run (`eval_v2`). Table: `python analysis/ws_5seed_table.py`.

| Sensor | Seeds | Placed per seed | Placed | Right tray | p svc > it (placed) | p svc > it (tray) |
|---|---|---|---|---|---|---|
| No force (blind) | 0–4 | .18 .24 .12 .00 .00 | 0.11 ± 0.11 | 0.34 ± 0.33 | **0.004** | **0.004** |
| Raw motor current | 0–4 | .00 .00 .17 .21 .03 | 0.08 ± 0.10 | 0.26 ± 0.27 | **0.004** | **0.004** |
| Current as Touch | 0–4 | .00 .00 .25 .00 .23 | 0.10 ± 0.13 | 0.23 ± 0.31 | **0.004** | **0.004** |
| Real F/T + tactile sensor | 0–4 | .12 .09 .01 .03 .20 | 0.09 ± 0.07 | 0.39 ± 0.07 | **0.004** | **0.004** |
| **SVC (ours)** | 0–4 | **.41 .33 .45 .37 .43** | **0.40 ± 0.05** | **0.97 ± 0.03** | – | – |
| SVC, 10-step history | 0–4 | .31 .34 .21 .00 .37 | 0.25 ± 0.15 | 0.78 ± 0.43 | 0.020 | 0.27 |
| Privileged: true force + true mass | 0–4 | .41 .32 .43 .46 .45 | 0.41 ± 0.06 | 0.97 ± 0.05 | 0.71 | 0.58 |
| SVC basic (contact flag + force only) | 0–2 | .00 .06 .11 | 0.06 ± 0.05 | 0.40 ± 0.46 | 0.018 | 0.018 |

- **Every SVC seed (0.33–0.45) beats every seed of all four baselines (best baseline seed 0.25).** p = 0.004 is
  the smallest possible value at 5 vs 5 seeds, so this is now a clean result, not a 3-seed one.
- SVC is the most *reliable* learner: 5/5 seeds sort correctly (right tray 0.97–1.00). Baselines collapse in some
  seeds (blind 2/5 placed 0 — seeds 3 and 4 time out in 86–94 % of episodes; CaT 3/5; current 2/5 near 0).
  Part of the gap is this training reliability, and the per-seed numbers above show it openly.
- The real F/T set learns poorly in every seed (0.01–0.20 placed, tray 0.33–0.50). A likely reason, not tested: with
  PPO the raw wrench is harder to use than SVC's mass estimate m̂. In imitation (§6 A) the same F/T signal is as good as SVC,
  so the PPO gap is about learnability, not information.
- SVC ties the privileged set (true force + true mass, 0.41 vs 0.40, p = 0.71), which is the ceiling.
- SVC with 10-step history is *less* reliable than plain SVC in PPO: seed 3 collapsed (0 placed, 96 % timeouts).
  Plain SVC is the version to report for RL.
- Still one task and one robot.

## 6. Imitation on the RL tasks (privileged-teacher behaviour cloning, `data/il/RESULTS_v3.md`)

A PPO teacher acts; every sensor's reading is logged from the same episodes; students (3×256 MLP, same demos, same
training) differ only in what they observe. Evaluated on the PPO evaluation seeds 10000–10149.

**A. ViperX weight sort, 1284 demos, 5 seeds (placed / right tray):**
blind 0.29 / 0.71 · current 0.32 / 0.75 · Current as Touch 0.35 / 0.89 · real F/T 0.42 / 0.98 ·
**SVC 0.41 / 0.99** · SVC h10 0.43 / 0.98 · privileged 0.43 / 0.99 (teacher ceiling 0.43).
SVC > blind, current, CaT at p ≤ 0.008. SVC ≈ F/T (p = 0.74).

**B. Fewer demos (3 seeds, right tray):**

| Demos | blind | CaT | real F/T | **SVC** | **SVC h10** | privileged |
|---|---|---|---|---|---|---|
| 25 | 0.52 | 0.60 | 0.71 | **0.96** | **0.98** | 0.98 |
| 50 | 0.46 | 0.69 | 0.89 | **0.98** | **0.99** | 0.99 |
| 100 | 0.59 | 0.77 | 0.97 | 0.95 | 0.98 | 0.99 |
| 400 | 0.72 | 0.85 | 0.99 | 0.99 | 0.99 | 0.99 |

SVC > F/T at 25 and 50 demos (p = 0.05); F/T catches up from 100 demos.

**C. Unseen masses (right tray):** SVC ≈ F/T on lighter/heavier (0.97–1.00). Narrow gap: SVC 0.92, SVC h10 0.96,
F/T 0.98, CaT 0.57, blind 0.56.

**D. Real-servo current imperfections at test time (right tray):** all on together — SVC h10 0.98, SVC 0.93,
current 0.76, CaT 0.69. Bias ×3 is the weak spot: SVC 0.87, SVC h10 0.89 (CaT 0.79, current 0.71).

**E. Hand grasp by imitation** (ViperX + LEAP and UR5e + LEAP): every set 0.59–0.63 placed, blind included. Tie.

**F. Real F/T sensor imperfections (right tray, SVC stays 0.99):** white noise up to 1 N barely matters (0.98);
offset after tare 0.5 N → 0.96, 1 N → 0.73, 2 N → 0.60, noise 0.5 + offset 1 N → 0.74.

**G. Hand weight sort by imitation** (hybrid teacher: hand grasp policy + scripted push to tray B, 673/1500 placed):
every set ≈ 0.43 placed, 0.86–0.91 right tray, blind 0.89. Tie — the weight leaks through proprioception (finger
sag), so this is not a force test.

## 7. Software F/T sensor

- ViperX gripper: weighs objects to 17–38 g error, grip force within ±0.06 N, jaw contact F1 0.98–0.995.
- LEAP hand: 40/40 objects placed, weight error 20–70 g.
- Per-finger force on the LEAP is **not** accurate (F1 0.48–0.86, errors up to 14 N via the near-singular finger
  Jacobian). Do not claim it.

## 8. Dropped or negative (kept on record on purpose)

- Active-probe RL: probing poses only 0–16 % better than random on the CRLB.
- Learned likelihood head: overfits; not used anywhere.
- LEAP grip calibration: switched off.
- Free-control gripper RL: 0/15 seeds.
- Wipe RL and LEAP weight-sort RL: nothing learned for any set.
- Guarded force channel (`svc_channel_v2`): doubles UR5e payload error; dropped.
- Reward-variant (B) and SAC (C) chains: cancelled 2026-11-18 (single seeds on cells where even the oracle shows
  no gain).
- First v3 write-up framing was called out as spin (2026-11-20); reporting is now blunt.

## 9. Run log (main jobs and studies)

| Date | What | Outcome |
|---|---|---|
| 10-27 | Workspace, envs `svc`, `svc-libero`, `svc-lerobot` | built |
| 10-29/30 | Estimator tuning per robot; LIBERO go/no-go G0 (oracle 0.887 vs plain 0.727) | gate passed |
| 10-30 → 11-03 | LIBERO sweep, jobs 34507–34555, 5 seeds × 8 conditions | SVC 0.914 vs plain 0.719 |
| 11-01/02 | Camera fusion on 3 robots | loc. error −35 to −43 % |
| 11-02 | Wave A robustness | bias + load friction harmful |
| 11-03 | LEAP pick-and-place (scripted), RL pilots 34844/34845 | 40/40 placed |
| 11-05 → 11-12 | RL matrix: grasp, weight sort, peg, wipe on 3 setups | see §5 |
| 11-08 | Free vs residual gripper control | free 0/15; residual adopted |
| 11-13 | Current as Touch baseline `cat`, svc_h10, oracle_plus (jobs 36398–36402) | see §5 |
| 11-15/16 | Cross-sensor + noise-matched LIBERO (jobs 36408, 36413/14) | §4 |
| 11-16/17 | Audit, estimator v2, learned-torque baseline, sensitivity sweep | v1 kept |
| 11-17/18 | Oracle controls 36428–36433; RL re-evaluation of 94 runs (eval_v2 + scratch) | §4, §5 |
| 11-20 → 11-23 | Imitation on RL tasks, tests A–G (CPU only, login node) | §6 |
| 11-24 | PPO weight-sort seeds 3–4: jobs 36456/36457 (wave 1), 36458/36459 (wave 2) | §5.2 |
| 11-26 | Roads not taken, run first: ViLT 36558–36560 (h100), peg v2 36561–36564 (a100), from-scratch 30M 36565–36573 (3 chains), Wave B loop (cpu, first job 36557) | §10 |
| 11-28 | Limitation tests (3 days left): Wave C unmodelled servo effects, estimator v3 bias audit, test-time realism on finished policies (login node); reverse-curriculum from scratch 36587–36590 (gpu) | §10 |

## 10a. Results in (2026-11-29)

Full tables and meaning: `report/SVC_BTP_Technical_Manual_v2.md` §13.1, §13.5, §13.7, §16.2.

- **Wave B** (16 variants, 60 eps): lag 10 ms, stale reads harmless; bias 10/20 mA, k_t drift 10/30 %/min, load friction 0.2/0.4 harmful (palm F1 0.79 → 0.28–0.55, palm FA up to 58.6 %); stacks break detection (palm FA 53.5 / 82.6 %). `report/review/wave_b_summary.json`.
- **Wave C** (7 variants): backlash 10/30 ms no change; PID hunt 15 mA palm F1 0.79 → 0.74; warm-up friction ≤ 0.01; stack A+C palm F1 0.54, FA 14.9 %. `report/review/wave_c_summary.json`.
- **Estimator v3**: small gain only (bias 20 mA left-jaw F1 0.407 → 0.426, FA ~43 % unchanged; wa_all palm FA 12.3 → 7.4 %). v1 kept.
- **Servo errors on PPO weight-sort policies** (placed, 5 seeds): svc 0.40 clean / 0.40 backlash30 / 0.40 hunt15 / 0.29 bias20 / 0.30 bias20_v3 / 0.35 stack / 0.37 stack_v3; svc_h10 0.19–0.28; cat 0.07–0.10; current 0.07–0.09. Peg cat s0: 0.97 → 0.82 (bias20) → 0.06 (stack).
- **Peg v2** (3 seeds, * = training value): svc 0.98 / 0.97* / 0.97*; oracle 0.99 / 0.99* / 0.00; cat 0.97 / 0.00* / 0.43*; current 0.00* / 0.98 / 0.00; blind 0.45 / 0.41* / 0.00*.
- **From scratch 30M** (s0, s2): 0 placed for every set (svc s0 crushes 83 %).
- **ViLT** (LIBERO, seeds 0–1): plain 0.46 / 0.48, svc_point 0.75 / 0.86, oracle 0.94 / 0.96; s2 running (36582), 36583/36584 queued.
- Deliverables: `report/slides/SVC_final_presentation_v5.pptx` (+ `_notes.md`), `report/SVC_BTP_Technical_Manual_v2.md`.

## 10. Status (2026-11-28, 02:10): running

Tests for the limitation list (technical manual §18.1), started 11-28; the 11-26 jobs below are all kept as queued.

| Limitation | Test | Where | Output |
|---|---|---|---|
| Unmodelled servo effects (backlash, servo PID, temperature friction) | **Wave C**: gear backlash 10 / 30 ms, PID hunting 5 / 15 mA at 8 Hz, gearbox warm-up friction +100 / +300 %/min, and a stack with all of Wave A; ViperX probes 100–159, estimator v1 | login node, `slurm/wave_c_login.sh` (log `outputs/slurm/wave_c_login.log`) | `data/wave_c/`, `python slurm/wave_c.py status` |
| Current bias is the weak spot | **Estimator v3** (bias column in friction ID, `svc/estimator/svc_estimator_v3.py`) vs v1 / v2 on clean, Wave A bias / all, Wave B bias10 / bias20 / stack_mid / stack_high, episodes 100–139 | login node, `slurm/audit_v3_login.sh` | `report/review/audit_v3/*.json` |
| Simulated-only robustness of the policies | **Test-time realism** on finished weight-sort (svc, svc_h10, cat, current × 5 seeds) and peg-v2 (svc, cat) policies: backlash30, hunt15, bias20, stack (Wave A sensor-side + backlash10 + hunt5), each also with v3 where it matters; 150 eval_v2 seeds | login node, `slurm/eval_realism_login.sh`, `svc/rl/eval_realism.py` | `<run>/eval_realism/<cond>.json` |
| The reach is scripted; from scratch places nothing | **Reverse curriculum from scratch**: no residual plan, 80 % of training episodes start from a scripted handover state with the plan removed, annealed to 0 by 12M; 20M steps; svc / blind / oracle / cat; evaluation from home | gpu partition 36587–36590 (s0, s1; 2 segments each, after 36567) via `outputs/cmds/next_runs_1128.sh` | `data/rl_tasks/weight_sort/vx300s/*-scratchhandover0.8-trainreplayFalse_s*/` |
| One RL task / one LIBERO architecture | peg v2 and ViLT, already queued 11-26 (below) | | |
| Hands; LIBERO's Panda is not a hobby servo | not tested in this window (no cheap test fits 3 days) | | |

Interim at 02:00: from scratch (11-26 config) s0 reached ~30M with 0 placed in every observation set; peg v2 svc
0.95–0.97 on all three seeds, oracle 0.00 on s2 and cat 0.00 on s1 (training numbers).
Code added 11-28 (defaults keep every earlier run unchanged): Wave C fields in `svc/sim/current.py` RealismConfig and
`svc/sim/probe.py`; `scratch_handover` + `set_cfg` in `svc/rl/grasp_env.py`; `--anneal` in `svc/rl/train_ppo.py`;
`svc/rl/eval_realism.py`; `slurm/wave_c.py`, `slurm/wave_c_login.sh`, `slurm/audit_v3_login.sh`, `slurm/eval_realism_login.sh`.
Note (found 11-28): the "200 Hz / 20 Hz" control labels are really 250 Hz / 25 Hz (n_sub = round(2.5) = 2, so 4 ms
proprio steps and 40 ms actions); every run used the same timing, so comparisons are unaffected.

### Status before that (2026-11-26, 23:10)

Launched with `bash outputs/cmds/next_runs_1126.sh` (GPU) and `nohup bash slurm/cpu_pack_loop.sh slurm/wave_b.py svc-waveb &`
(CPU, log `outputs/slurm/cpu_pack_loop_waveb.log`). ACT / Diffusion Policy dropped on 11-26 (too much porting code).

| Experiment | Jobs | What | Output |
|---|---|---|---|
| Second imitation architecture | 36576–36581 (gpu-h100, cells 0 3 6 1 4 7), 36582–36584 (gpu-a100 after peg, cells 2 5 8); one run per job | LIBERO ViLT (`bc_vilt_policy`), plain / svc_point / oracle × seeds 0–2, 50 epochs, `slurm/train_arch.sbatch`. First try (36558, 3 runs per GPU) timed out at epoch 37 of 50 with no evaluation; ViLT is ~3× slower than BC-T. Its partial runs are kept as `*__timeout_3per_gpu_1126`; 36559/36560 cancelled 11-27 | `data/xeval_stage/policies/libero_arch/*_bc_vilt_policy/` |
| Peg insertion v2 | 36561 → 36562 → 36563 → 36564 → 36575 (resume of svc s0 at 6.1M and blind s0 at 7.4M, which ran out of the 10.5 h) (gpu-a100) | PPO 8M, reward `peg_search`, svc / oracle / cat / blind / current × 3 seeds | `data/rl_tasks/peg_insert_v2/vx300s/` |
| RL from scratch | 36565–36567 (gpu, s0; segment 1 started 11-27 11:34 on node2); 36568–36570 (h100 after the last ViLT job 36581, s1); 36571–36573 (a100 after peg, s2) | ViperX weight sort, `train_replay=False demo_reset=0.0` (no scripted prefix, no residual plan), 30M steps in 3 × 10.5 h resumed segments, svc / blind / oracle / cat | `data/rl_tasks/weight_sort/vx300s/*-trainreplayFalse_s*/` |
| Wave B | login node from 11-27 11:36 (`slurm/wave_b_login.sh`, 6 processes, nice 15, log `outputs/slurm/wave_b_login.log`); the cpu-partition loop starved behind GPU jobs | servo-error severity ladder (14 single effects at 2 levels + 2 stacks), ViperX probes | `data/wave_b/`, `python slurm/wave_b.py status` |

Code added 11-26 (defaults keep every earlier run unchanged): `train_replay` in `svc/rl/grasp_env.py`,
`peg_insert_v2` in `svc/rl/tasks.py`, reward `peg_search` in `svc/rl/rewards.py`, `slurm/train_arch.sbatch`.
Check after the first from-scratch segment (~13M steps): if every run is still at 0 placed, ask before spending segments 2–3.

### Status before that (2026-11-25, 15:30)

- **Nothing is running.** All 38 weight-sort PPO runs (7 observation sets × 5 seeds, plus svc_basic × 3) are trained
  and evaluated. Jobs 36456–36459 finished; evaluations ran on the login node (nice 15, 6 processes).
- Re-run the table any time: `python analysis/ws_5seed_table.py` (svc env).
- Gotchas logged 11-25: the first evaluation attempt ran with the system Python (no MuJoCo) and failed on every
  command (`outputs/il/ws34_eval_fail_wrongpython.log`), so always put `~/.conda/envs/svc/bin` first on PATH.
  Parallel evaluation chunks finish together and none writes `eval_v2.json`; one extra
  `python -m svc.rl.eval_v2 <run> --n 150` per run writes it.

## 11. Where everything is

| What | Path |
|---|---|
| This summary | `README_BTP_ALL_RESULTS.md` |
| Repo how-to (envs, one command per result) | `README.md` |
| Previous whole-project summary | `report/BTP_progress_summary_2026-11-19.md` |
| Imitation results A–G | `data/il/RESULTS_v3.md` (code `svc/il/`, report `svc/il/report_il_v3.py`) |
| PPO results table (seeds 0–2, all tasks) | `report/review/reeval_v2_table.json` (`analysis/reeval_v2_table.py`) |
| PPO weight sort, 5 seeds | `data/rl_tasks/weight_sort/vx300s/ws_5seed.json` (`analysis/ws_5seed_table.py`) |
| RL runs | `data/rl/<robot>/<obs>_s<seed>/`, `data/rl_tasks/weight_sort/<robot>/…` (`eval_v2.json`, `progress.csv`, `media/`) |
| Audit (flaws, claim checks, run plan) | `report/review/audit_2026-11-16.md` |
| Paper / report PDFs | `report/paper/paper_v3.pdf`, `report/main_v3.pdf` |
| Decks | `report/slides/SVC_final_v3.pptx` (full), `SVC_final_presentation_v3.pptx` (talk) |
| Website | `website/site/index_v3.html` |
| Viva notes | `report/defense/` (01–07) |
| Command files and launchers | `outputs/cmds/`, `slurm/parallel.sbatch`, `slurm/local_pack.sh` |
| Logs | `outputs/slurm/`, `outputs/il/` |

## 12. Publishing (checked 2026-11-24)

Best target: **IROS 2027** (Florence, paper deadline ~1 March 2027, tentative), with an ICRA 2027 workshop as the
fallback. RSS 2027 (Stage 1 on 4 Dec 2026) is too soon for simulation-only work; ICRA 2027's main deadline has passed.
Claim that holds: *current-only contact estimation replaces F/T + tactile on force-dependent manipulation, beats
other current-based methods, and beats a real F/T sensor when demos are scarce or the sensor drifts.* Weak points
reviewers will hit: no real robot, one task carries the RL result (now 5 seeds there; the other RL cells have 3).

## 13. Open items

- A second force-dependent RL task where SVC can be tested (the hand tasks are ties or zeros).
- Real-servo current bias is the estimator's weak spot (§3, §6 D).
- Coded but not run: peg v2, Wave B severity sweep, a second imitation architecture.
