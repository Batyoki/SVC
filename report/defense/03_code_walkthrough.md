# Part 3. Code walkthrough: every package, every important function, and why it is written that way

The repository is `BTP/`. About 8 000 lines of Python live in `svc/`, plus `analysis/`, `scripts/`, `slurm/`,
`configs/`, `tests/` and `report/`. Read this part next to the code: each section names the file, its key
functions, how data flows through them, and the design reasons. Paths are relative to `BTP/`.

---

## 0. Map of the repository

```
svc/                    the library (pip-installed in editable mode: pyproject.toml)
  robots/               robot descriptions: spec.py (YAML -> RobotSpec), surface.py (surface samples), compose.py (arm + LEAP)
  sim/                  the simulated world: current.py (servo model), domain_rand.py, ground_truth.py, probe.py,
                        pick_place.py, scenes.py
  estimator/            the method: dynamics.py, observer.py, friction.py, likelihood.py, particle_filter.py,
                        svc_estimator.py (orchestrates), offline.py (run + score), wrench.py (software F/T), learned.py (off)
  observability/        fisher.py (sensitivity, Fisher, CRLB), maps.py (per-robot CRLB maps)
  vision/               free_space.py (camera prior, "tip, not create")
  render/               camera.py, overlay.py, conditions.py (8 conditions), replay.py, synced.py, pick_place_video.py
  data/                 episode_store.py (HDF5), robosuite_adapter.py (logger), libero_replay.py (offline pipeline),
                        libero_online.py (live env), noise_matched.py (error model)
  rl/                   grasp_env.py (core env), weight_sort_env.py, peg_env.py, wipe_env.py, tasks.py (registry),
                        obs_variants.py (cat, svc_h10, oracle_plus), svc_channel.py (5 improvements), rewards.py,
                        train_ppo.py, ablate_force.py, eval_ood_mass.py, run_media.py, grip_ref.py, glc.py, lockin.py, ...
  train.py              sweep cell -> backend command (LIBERO BC-T, LeRobot ACT/DP)
  libero_train.py       LIBERO's trainer with the live SVC eval env patched in
  cross_eval.py         evaluate trained weights with another contact source
  train_xsensor.py      train on one source, LIBERO's final eval on another
  utils/                paths.py (repo paths, env overrides), config.py (OmegaConf -> dataclasses)
configs/                robot/*.yaml, estimator/*.yaml, sweep/*.yaml, task/*.yaml, overlay/default.yaml, config.yaml (Hydra)
scripts/                job entry points: collect_probe.py, calibrate_sigma.py, eval_estimator.py, observability_map.py,
                        render_overlays.py, pick_place_demo.py, make_showcase.py, train_learned.py, make_submission.sh
analysis/               every table and figure from saved results (make_figures.py, report_tables.py, rl_results.py,
                        rl_stats.py, xeval_table.py, nm_table.py, tuning_table.py, wave_a_report.py, ...)
slurm/                  sbatch wrappers (common.sh sets the environment), packers (parallel.sbatch, xeval_pack.sbatch,
                        train_xsensor.sbatch), command generators (make_cmds.py, wave_a.py, ablate_gen.py)
tests/                  test_estimator_core.py (physics and math checks), test_rl_envs.py
report/                 main.tex + sections/, paper/, slides/ (decks and their builders), media/, review/, defense/ (this guide)
third_party/            LIBERO (and its robosuite 1.4 pin)
data/, outputs/         results, logs (data is large; some of it lives on the login node's NVMe)
```

**The dependency direction is strict:**
- `robots → sim → estimator → render/data → rl/train`. The estimator never imports the simulator's scene
  modules; it receives only arrays.
- That is why the same estimator runs on logs, inside LIBERO, and inside the RL envs.

---

## 1. `svc/robots/`: describing a robot

### `spec.py`
- **`CurrentSpec`:** `kt` per reduced joint; `lsb` (2.69 mA by default, the Dynamixel X-series resolution);
  `noise_std`.
- **`EncoderSpec`:** 4096 ticks per revolution; a velocity step of 0.229 rpm; velocity noise.
- **`RobotSpec`:** name, mjcf, root body, joints, contact groups, couplings, home pose, sampling ranges, current
  and encoder specs, surface points per group.
  - `reduced_joints`: the joints that are not slaves of a coupling.
  - `coupling_matrix()` builds `A` with `q_full = A q_reduced`. A mimic joint with ratio −1 gets −1 in its
    master's column.
- **`RobotIndex`** (same file): maps the spec onto a compiled MuJoCo model. It provides:
  - the DoF indices of each joint and `A`;
  - `set_state(data, q, qd)`, which writes reduced coordinates into a full `qpos`/`qvel`;
  - `reduce(x) = Aᵀ x[dofs]`, which projects full forces to reduced ones;
  - `group_bodies`, `body_to_group`, `robot_bodies`, `joint_ranges()`, `home_q()`, and the actuator list.

  **Why an index object:** the same robot appears inside different scenes (probe scenes with obstacles, LIBERO's
  arena, RL scenes), where body and DoF ids differ. `RobotIndex` hides that.
- **`load_robot_spec(name)`** reads `configs/robot/<name>.yaml`. **`load_robot_model(spec)`** compiles the robot
  alone. A spec whose `mjcf` is `compose:<builder>` calls `svc/robots/compose.py`; `robosuite` means "take the
  model from the env".

### `surface.py`
- **`geom_trimesh(model, gid)`** turns each collision geom into a `trimesh` mesh: boxes, spheres, capsules,
  cylinders and ellipsoids via the trimesh primitives, and **meshes via their convex hull**, because MuJoCo
  collides with the hull.
- **`build_surfaces(...)`** builds a `SurfaceSet` per contact group:
  - area-uniform sampling of every collision geom of the group's bodies;
  - outward normals;
  - points and normals stored in the owning body's frame, so they move with the link;
  - a kNN graph (`neighbors`, `edge_len`) built in the home configuration;
  - farthest-point `anchors` and `anchor_of`.
- **`to_world(data, idx, sel)`** transforms a selection of samples to world coordinates for the current pose.
- **`geodesic(...)`** gives shortest paths on the kNN graph (`scipy.sparse.csgraph`). It is used to report the
  *geodesic* location error: distance along the surface, which matters on thin parts where two points are close
  in space but on opposite faces.

**Why area-uniform samples:**
- uniform prior over the surface;
- a particle "hop" is a step along the surface without any projection code;
- `anchor_of` links any sample to a coarse anchor class for the learned head.

### `compose.py`
Builds `ur5e_leap` and `vx300s_leap` with `mujoco.MjSpec`:
- attaches the Menagerie LEAP hand to the tool flange;
- adds the mount plate and a wrist camera;
- sets grasp options.

For the ViperX it sets the joint torque limits to the Dynamixel stall torques (`VX_STALL`; XM540 10.6 N·m, two
in tandem on the shoulder and elbow). **Why `MjSpec`:** it is programmatic model editing with no XML string
surgery, and the original assets stay untouched.

---

## 2. `svc/sim/`: the world the estimator is tested in

### `current.py`
- **`RealismConfig`:** the real-servo effects, all 0 by default: `current_lag_tau`, `stale_prob`,
  `current_bias_std`, `current_bias_walk`, `kt_drift_per_min`, `q_offset_std`, `load_friction`,
  `gripper_force_limit`.
- **`ServoSensors.read(model, data)`** returns `(q, q̇, i, τ_motor)`:
  1. `τ_motor = reduce(qfrc_actuator + gravity compensation)`;
  2. `i = τ_motor / k_t(t)`, with `k_t` drifting;
  3. an optional lag filter, then bias and noise, then **quantisation** `round(i/lsb)·lsb`;
  4. q quantised after the offset, q̇ quantised after noise;
  5. stale reads repeat the previous packet. The motor still acts; the host just sees old data.
- **Design detail:** random draws happen only for the effects that are switched on. With everything off, the
  random stream is unchanged, so old episodes reproduce bit for bit. This matters for comparing realism variants
  on *identical* physics.

### `domain_rand.py`
**`apply_dr(model, idx, cfg, rng)`** multiplies the *true* model's damping, friction loss, armature, masses and
inertias, and draws `kt_true` and `noise_scale`. It returns everything it sampled, which is stored in the episode
attributes. The estimator never sees those values.

### `ground_truth.py`
- **`robot_contacts`:**
  - loops over `data.contact`;
  - skips inactive contacts (`efc_address < 0`) and robot self-contacts;
  - converts `mj_contactForce` (the force of geom1 on geom2, in the contact frame) into the force on the robot in
    the world frame, with the normal pointing out of the robot.
- **`external_torque`:** `Σ Jpᵀ f + Jrᵀ t`, reduced.
- **`aggregate_by_group`:** a force-weighted centroid, total force and normal per group.

A unit test checks `external_torque` against MuJoCo's constraint forces
(`test_ground_truth_torque_matches_constraint_forces`).

### `scenes.py`
**`build_scene(robot, obstacles, cameras, floor, timestep)`** assembles an `MjSpec` from the robot, the obstacles
(box, sphere, cylinder), the cameras and the lights. `lookat_quat` aims a camera.

### `probe.py`: the benchmark generator
- **`ProbeConfig`:** targets per episode, press depth (4–15 mm), slide (0–12 mm), phase durations, rates (proprio
  200 Hz, camera 10 Hz, physics 2 ms), scenario (`press` / `impact` / `push`), push parameters, `dr`, `realism`.
- **Planning:**
  - `plan_target`: choose a group (palm at half weight), a random pose of the upstream joints, a random surface
    point; solve IK so that point reaches its approach position; place an obstacle through it
    (`_obstacle_touching`).
  - `_plan_press` repeats this per target and checks that the path does not touch anything else.
  - `joint_trajectory` builds min-jerk segments.
- **`run_probe_episode`:**
  1. build the scene; apply DR; make the `ServoSensors`;
  2. precompute the position-servo commands with gravity feed-forward (`ctrl = q_des + g/kp`);
  3. step physics `n_sub` times per proprio step;
  4. read the sensors; log `q, q̇, i, τ_motor, τ_ext` (all contacts and groups only), `q_des`, the phase, `qpos`,
     per-group ground truth and body poses, and camera frames if rendering.
  - `push` mode applies forces through `xfrc_applied` at body points, including ones outside the friction cone.
  - `load_friction` scales friction loss with the actuator torque, inside the physics loop.
- **`upstream_joints`, `movable_groups`:** a fixed palm is not probed, because no joint feels it.

### `pick_place.py`
The scripted pick-and-place for the software F/T demo, and the RL environments' plans:
- objects (`OBJECTS`, `HAND_OBJECTS`), with mass, size and friction;
- `plan()`: IK poses for approach, grasp, lift, carry and place, with the dither during weighing;
- `grip_targets`;
- `pinch_wrench`: the true wrench at the pinch site;
- `run_pick_place`.

The hands grasp from the side (power grasp) on stands.

---

## 3. `svc/estimator/`: the method

### `dynamics.py: NominalDynamics`
- In `__init__` it compiles the robot alone and **disables contact**. Self-contacts would otherwise add
  constraint forces to the "known" torques.
- **`update(q, qd)`:**
  - `mj_fwdPosition` and `mj_fwdVelocity`;
  - full `M` via `_full_mass`, which handles the MuJoCo ≥ 3.3 signature change, because LIBERO pins 3.2.7;
  - reduces `M`, the bias, passive forces (minus gravity compensation, which belongs to the motor) and nominal
    friction (`frictionloss · tanh(q̇/ε)`).
- **`body_jacobian` (cached per update) and `point_jacobians`:** `Jp(x) = Jp(o) − [x−o]× Jr`, batched with `skew`.
  Tested against `mj_jac` (`test_point_jacobian_matches_mj_jac`).
- **Why cache:** each step evaluates ~1200 points (3 groups × (300 particles + anchors)) on a handful of bodies.
  One Jacobian per body plus a cross product per point is cheap.

### `observer.py: MomentumObserver`
It is about 40 lines:
- `reset(M, qd)` stores `p₀ = M q̇`;
- `step(M, qd, tau_known, bias)`:
  - `Ṁq̇` by finite difference;
  - integrates `τ_known + Ṁq̇ − bias + r`;
  - `r = K(Mq̇ − p₀ − ∫)`;
  - the optional output low-pass (`alpha = dt/(τ_f + dt)`).

Tests:
- `test_observer_converges_to_applied_wrench`: apply a known wrench and check that `r` converges to `Jᵀ W`;
- `test_observer_filter_reduces_velocity_noise`.

### `friction.py: FrictionID`
- the per-joint `θ = (Δf_c, Δb)` and `P`;
- `regressor(qd) = [−tanh(q̇/ε), −q̇]`;
- `update(...)` low-passes the regressor with the observer gain (`phi_f`) and updates only free, moving joints
  away from their limits;
- `correction(qd)` is added to `τ_known`.

Test: `test_friction_id_recovers_parameters`.

### `likelihood.py`
- `tangent_basis(n)`;
- `cone_edges(normals, mu, m)`: the inward-pushing edges, normalised;
- **`fit_cone_forces(r, Jp, normals, sigma, mu, m, ridge, iters)`:**
  - builds `A = Jpᵀ D` for all N candidates (`einsum`);
  - whitens by `1/σ`;
  - forms `Q = AᵀA + ridge·I` and `c = Aᵀr`;
  - `L` = the largest eigenvalue per problem;
  - FISTA for `iters` steps, fully batched;
  - returns `ConeFit(err, force, tau)`.

Test: `test_cone_fit_recovers_known_contact`. **Why `einsum` everywhere:** N small QPs as one tensor
computation, with no Python loop over candidates.

### `particle_filter.py: SurfaceParticleFilter`
- `reset()`: uniform indices, uniform log-weights;
- `predict()`: `hops` rounds of hop-with-probability `p_hop` to a random kNN neighbour, plus `p_reinit` fresh
  particles;
- `update(loglik)`: add the log-likelihood, normalise in log space (subtract the max first, for numerical
  stability), resample systematically if `ESS < resample_ess·N`;
- `moments(points)`: the weighted mean and covariance.

**Why log-weights:** likelihoods like `exp(−e/2)` with `e` in the hundreds underflow in linear space.

### `svc_estimator.py: SVCEstimator` (the orchestrator)
- **`EstimatorConfig`:** every knob, with defaults. Per-robot values are in `configs/estimator/*.yaml`, and σ comes
  from the calibration files.
- **`__init__`:** the nominal dynamics, surfaces, one particle filter per group, two observers (corrected and raw),
  `FrictionID` (with the excluded joints masked), σ_move and σ_still.
- **`reset(q, qd)`:** resets everything, and the vision prior.
- **`residual(q, qd, current, free=None)`:**
  1. update the dynamics; `τ_known = k_t·i + passive − nominal friction`;
  2. if friction ID is on: step the raw observer, update the friction ID (free = no group at P ≥ 0.2), add the
     correction;
  3. blend σ_move and σ_still by `tanh(|q̇|/2ε)`;
  4. step the corrected observer and return its filtered output.
- **`step(q, qd, current)`:** `residual`, then the history, then `_localize` every `pf_every` steps (LIBERO:
  once per policy step).
- **`_localize(r)`:**
  1. `pf.predict()` for every group;
  2. candidates = particles + anchors, with their world points, normals and Jacobians;
  3. order the groups by their best solo error;
  4. 2 Gibbs sweeps; on the last, `_update_group`.
- **`_update_group`:**
  - EMA of P;
  - reset if `P_inst < 0.5`;
  - otherwise anchor re-seed, the log-likelihood with temperature, the optional learned term, `pf.update`;
  - moments, MAP point and normal and index, force;
  - `cov_crlb` from `sensitivity` + `crlb` at the MAP point.
- **`set_vision_prior(...)` / `_err(...)`:** the camera prior as an additive penalty on the cone error. With
  `bonus_in_detection` / `tip_margin` it implements "tip, not create".
- **`contact_probability`:** the Hill curve.
- **`calibrate_sigma`, `calibrate_sigma_split`:** σ from contact-free residuals.

### `offline.py`
- `residuals_only`: the observer only, for calibration and diagnostics.
- `run_estimator`: runs the estimator over an episode, optionally with the vision prior. It records every output
  per step and the ground-truth sample index (the nearest surface sample to the true contact).
- **`score`:**
  - detection: F1, precision, recall, false-alarm rate;
  - latency per contact onset (`detection_latency`: rising edges after ≥ 0.3 s quiet);
  - location error (Euclidean MAP and mean; geodesic);
  - force angle and magnitude ratio;
  - coverage of the 90 % region (the particle cov + CRLB + a 2 mm floor, with the chi-square threshold);
  - NLL.
- **Why "None, not 0":** a group never touched and never predicted has no defined F1. Writing 0 would drag the
  averages down.

### `wrench.py: site_wrench`
`W = (J Jᵀ + λI)⁻¹ J τ` per time step, using the site Jacobian of the nominal model.

### `learned.py`: built, kept off
- `ContactPriorNet`: Conv1d ×2 → GRU → per-group contact logits and anchor logits;
- `LearnedLikelihood`: an inference wrapper;
- `make_windows`: training windows.

Trained by `scripts/train_learned.py`. Enabled by `learned_weight > 0`; it is 0 everywhere.

---

## 4. `svc/observability/`
- **`fisher.py`:**
  - `sensitivity(Jp, Jr, t1, t2, f)` gives `G = [Jrᵀ(t₁×f), Jrᵀ(t₂×f), Jpᵀ]`;
  - `crlb(G_list, normals, σ, priors, normal_force_only, tangents)` sums the Fisher information over poses, then
    gives the rank, the smallest singular value, and `cov = (I + prior)⁻¹`, lifted to 3-D.

  Tests: `test_sensitivity_matches_finite_differences`, `test_crlb_rank_and_prior`.
- **`maps.py`:**
  - `crlb_map(dyn, surface, qs, σ, force_n, ...)`: one bound per surface sample, with the tangents fixed in the
    body frame across poses, so `u` means the same material direction;
  - `summarize`: the median / p90 σ, the fraction resolvable below 5 mm, a rank histogram.
- **Entry point:** `scripts/observability_map.py` (C2 figures).

---

## 5. `svc/vision/free_space.py` (camera fusion, off in the policy pipeline)
- **`VisionConfig`:** cameras, resolution, depth noise (2 mm), holes, `delta_mm` / `tol_mm` bands, the update
  rate, `eps` (the prior of "free"), `support_gain`, `support_in_detection`, `tip_margin`, mounted cameras (an
  ALOHA-style wrist camera for the ViperX).
- **`RayDepthCamera`:** depth by MuJoCo ray casting (`mj_multiRay`, CPU only, no GL), one ray per pixel centre, plus Gaussian noise.
- **`FreeSpacePrior.update(qpos)` / `classify(points, normals)` / `logp(labels)`:** labels each surface sample as
  free / supported / unknown. A point slightly outside the surface along its normal is checked against the
  observed depth.
- **`surface_labels`:** per group.

**Entry points:** `analysis/vision_prior_feasibility.py`, `analysis/fusion_report.py`.

---

## 6. `svc/render/`
- **`camera.py`:** `PinholeCamera` (`project`, `projection_jacobian`, `project_gaussian`, `unproject`),
  `mujoco_camera` (fovy → K; MuJoCo → OpenCV axes), `plucker_rays` (a helper, unused).

  Test: `test_projection_round_trip_and_covariance`.
- **`overlay.py`:**
  - `OverlayStyle`: max alpha 0.85, 2σ support, a 2 px floor, a fixed 6 px σ for point/oracle, 1 cm/N arrows
    capped at 8 cm and optionally at a fraction of the width;
  - `draw_gaussian`: Mahalanobis alpha that fades to 0 at 2σ;
  - `draw_force_arrow`: projected and capped; `_drawable` guards against int32 overflow for points just in front
    of the camera;
  - `draw_posterior`, `draw_marker`.
- **`conditions.py`:** `render_condition(name, image, cam, frame, style)` returns `(image, extra_state)` for the 8
  conditions. `_fixed_cov` gives an isotropic 3-D covariance that projects to about 6 px.
- **`replay.py`, `synced.py`, `pick_place_video.py`:** offline re-rendering and the synced multi-stream videos
  (scene, close-up, graphs, readout).

---

## 7. `svc/data/`
- **`episode_store.py`:** one HDF5 file per episode. Nested dicts become groups; attributes are JSON (config,
  seed, git hash, DR draw). **Why HDF5:** large arrays, partial reads (`keys=`), the same format LIBERO uses.
- **`robosuite_adapter.py`:**
  - `RobosuiteLogger` wraps `env.sim.step` (and `step2` in robosuite 1.5), so every physics step is logged
    regardless of the policy rate;
  - `nominal_from_env` makes a frozen copy of the env's compiled model as the estimator's model (robot rows only);
  - `close()` removes the hook, because robosuite can replace `env.sim` on reset.
- **`libero_replay.py`:** the subcommands `log` / `calib` / `estimate` / `render`.
  - `log_suite` replays demos from their initial states and records success and max position error.
  - `calibrate_suite` computes σ from the first 3 demos per task (contact-free steps, the first second skipped).
  - `libero_estimator_config` merges the tuned YAML with the calibrated σ and sets `pf_every` to the physics steps
    per action.
  - `estimate_suite` runs the estimator.
  - `render_condition_dataset` writes the HDF5 copies with the images re-rendered (flipped for drawing, flipped
    back) or `svc_state` appended. Failed replays are excluded.
  - `osc_mismatch` gives the command-execution mismatch for `ec2c`.
- **`libero_online.py: SVCRenderEnv`:**
  - a subclass of LIBERO's `OffScreenRenderEnv`;
  - on `reset` / `set_init_state` it starts a logger and resets the estimator. The surfaces are built once, since
    the robot does not change;
  - each `step` consumes the logged physics rows, then `_render` draws the condition into both cameras;
  - the condition and style come from environment variables (`SVC_CONDITION`, `SVC_CALIB`, `SVC_SEED`,
    `SVC_ARROW_MAX_FRAC`), because LIBERO constructs the env itself and offers no hook for arguments.
- **`noise_matched.py`:**
  - `fit` builds the error model from demos 30–49: confidence quantile functions per force tercile, an AR(1) ρ,
    robust location offsets, force log-ratio and direction noise;
  - `Synth.episode` draws a synthetic estimate from ground truth;
  - `render` writes the `oracle_nm` dataset with the same `svc_point` renderer;
  - `check` compares synthetic and real statistics on demos 0–29.

---

## 8. Training entry points
- **`svc/train.py`:**
  - `sweep_cell(sweep, index)` takes the product of tasks × conditions × seeds and picks one cell. The run
    directory is `data/policies/<sweep>/<task>__<cond>__s<seed>`; there is also a dataset tag (v2 = capped arrows).
  - `backend_command(cell)` returns LIBERO's command with environment variables, or LeRobot's `lerobot-train` for
    ACT or Diffusion Policy.
  - `eval_only_overrides` loads `multitask_model_ep<E>.pth` with `n_epochs=0`.
  - `main` runs it in the run directory, because LIBERO writes `./experiments`.
- **`svc/libero_train.py`:**
  - `metric.OffScreenRenderEnv = SVCRenderEnv`, the one-line swap of the evaluation env;
  - `svc_state` added to the low-dim modalities for state conditions;
  - `SequenceDataset.__getstate__` / `__setstate__` patched so spawned DataLoader workers can pickle it (they drop
    the open h5py handle and carry the obs-key registry);
  - `multiprocessing.set_start_method("spawn")`, then LIBERO's `main()` is imported and run.
- **`svc/cross_eval.py`:**
  - the same cell, with `SVC_CONDITION` swapped to `test_condition`;
  - `stage=` rewrites the paths to `data/xeval_stage`;
  - results go to `<run_dir>/xeval_<test>`;
  - it aborts on "cannot load pretrained model".
- **`svc/train_xsensor.py`:** trains on a cell's dataset with LIBERO's final evaluation set to `deploy_condition`.

---

## 9. `svc/rl/`
- **`grasp_env.py: GraspEnv`**, the core:
  - `GraspEnvConfig` lists every task parameter, with a comment saying *why* it has its value. These comments are
    the experiment log in code.
  - `_build`: the scene, objects (unused ones parked off the table), stand and tray, actuators, the estimator
    (`SVCEstimator` with the robot's estimator config).
  - `reset`:
    - DR, mass, friction, width and fragility draws;
    - the tray height and its camera estimate;
    - the full task or a handover: `demo_reset`, `_handover_k` stratified before and after the lift, and a demo
      bank of saved states (`_snapshot` / `_restore_snapshot`), so most resets restore a stored state instead of
      replaying the plan, which is about 3× faster.
  - `_ctrl`: position targets with gravity feed-forward.
  - `_physics`:
    - `n_prop` proprio steps of `n_sub` physics steps;
    - `sensors.read`;
    - for the svc sets, the observer residual (friction ID gated by "free"), the bias fit and subtraction,
      `_svc_forces` (wrench + grip), the tare in the carry pose, and `SVCPlus.update`.
  - `_svc_forces`: the damped pseudo-inverse of the site Jacobian for the wrench. Grip: gripper residual / 2, or
    per finger through that finger's Jacobian.
  - `_true_forces`: the oracle wrench at the pinch site (`pinch_wrench`) and true group normal forces.
  - `_obs`: assembles the observation (Part 2 §7.3); the in-hand occlusion keeps the last camera view.
  - `step`: clips the action, updates the grip rate, residual or free targets, IK, physics, then the true forces
    and `_reward_done`.
  - `_residual_q`: plan progress ≥ `plan_min_rate`, a bounded offset, interpolation between plan steps, IK for the
    offset.
  - `_reward_done`:
    - outcome logic: crushed (smoothed grip > break, after a grace period), placed, dropped, lost, timeout (a miss
      penalty if never lifted), unstable (MuJoCo NaN);
    - the potential `phi` and shaping;
    - press, impact and squeeze costs;
    - the remaining time cost on failures.
  - `make_env(robot, obs, seed, **kw)` for vectorised envs.
- **`weight_sort_env.py`:** a subclass. Two trays 12 cm apart; light/heavy classes (gripper 50–120 g vs
  250–350 g; hand 100–250 g vs 600–900 g); `wrong_bin` outcome; the residual offset bound widened toward tray B.
- **`peg_env.py`, `wipe_env.py`:** peg insertion (solved blind at 0.96, so not force-necessary as configured);
  force-controlled wiping.
- **`tasks.py`:** the registry `task → env class + config`; `make` applies `obs_variants` when needed.
- **`obs_variants.py`:** `VariantMixin` overrides `_obs` to add history frames or oracle extras.
  `force_index()` gives the contiguous force block for ablations.
- **`svc_channel.py`:** the `SVCPlus` improvements and their config, plus `--calibrate` for the (off) grip
  calibration.
- **`rewards.py`:** `RewardConfig` and `VARIANTS` (shaped, sparse, no_squeeze, gentle, success_heavy, dense,
  no_miss, pre_fix).
- **`train_ppo.py`:**
  - arguments: task, robot, obs, reward, algo, seed, steps (20 M default), envs (16), batch (4096), hours
    (11 h budget);
  - `SubprocVecEnv` + `VecMonitor` + `VecNormalize`;
  - PPO or SAC;
  - checkpoints every 1 M with matching `vecnorm_*.pkl`, clean stop and resume;
  - `progress.csv` logs every outcome share (including `placed_full`, the full-task share);
  - the final `evaluate` writes `eval.json`: 150 full-task + 150 handover episodes, deterministic, seeds
    10000+, rebuilding the env per chunk.
- **`ablate_force.py`, `ablate_media.py`:** force masking (features set to the VecNormalize mean); side-by-side
  videos.
- **`eval_ood_mass.py`:** out-of-range masses.
- **`run_media.py`:** per-run `curve.png`, and the first success and first failure as `camera.mp4` / `force.mp4` /
  `summary.png`, with a README.
- **`grip_ref.py`:** the gentlest scripted grip that holds each object (the fragility reference).
- **`glc.py`, `eval_glc.py`:** the sensorless grip–load-coupling controller. It is inspired by human grasping:
  grip tracks load with a margin, a slip reflex, and a risk-optimal chance-constrained target. **Result: no better
  than an oracle-tuned position grasp**, limited by contact artefacts in the simulator. Kept as a documented
  negative result.
- **`lockin.py`, `eval_lockin.py`:** dither the hand and demodulate the wrench at the dither frequency to read
  inertial mass. **Result: no correlation with mass**, because the compliant grasp isolates the object above about
  4 Hz and the servos roll off. A documented negative result. `eval_lockin.py` also hosts the realism ladder for
  the mass estimators.
- **`probe_cat.py`:** a supervised probe. It shows that the raw CaT input *contains* the mass information (an MLP
  sorts 0.84–0.93) but is broken by encoder offsets (0.55–0.66), unless offset augmentation is used (0.79–0.86).

---

## 10. Configuration (`configs/`, `svc/utils`)
- `configs/robot/*.yaml`: the robot specs (section 1).
- `configs/estimator/*.yaml`: per-robot estimator settings. The tuned threshold and temperature come from
  `analysis/tuning_table.py`; σ comes from the calibration files written by `scripts/calibrate_sigma.py`.
- `configs/sweep/*.yaml`: LIBERO sweeps:
  - `libero_main`: plain etc.;
  - `libero_svc`: the overlay conditions, v2 style;
  - `libero_svc_more`: seeds 3–4;
  - `libero_nm`: noise-matched.
- `configs/config.yaml` + `configs/task/*.yaml`: the Hydra config for the probe and estimator jobs.
- `svc/utils/paths.py`: `BTP_ROOT`, `DATA_DIR`, `CONFIG_DIR`, `MENAGERIE_DIR`, all overridable by environment
  variables (for containers and clusters); `git_hash()` is stamped into every result.
- `svc/utils/config.py`: OmegaConf nodes → plain dataclasses (`estimator_config(robot)`).

**Why dataclasses + YAML (Hydra/OmegaConf):**
- typed defaults in code;
- overrides from the command line (`key=value`);
- every run's full config is saved next to its results.

---

## 11. Jobs and the cluster (`slurm/`, `scripts/`)
- **`slurm/common.sh`:** activates the environment and sets the threads. Multi-process jobs must then export
  `OMP_NUM_THREADS=1`.
- **Packers:**
  - `parallel.sbatch` runs a command file with K parallel slots;
  - `xeval_pack.sbatch` runs `sweep:index:test` items, K at a time;
  - `train_xsensor.sbatch` trains several cells on one GPU, then cross-evaluates each.
- **Generators:** `make_cmds.py` (probe and estimator command files), `wave_a.py` (realism variants),
  `ablate_gen.py`, and `outputs/cmds/rl_plan.py` (RL blocks, chained).
- **Policies:**
  - at most 64 CPUs per job;
  - one GPU job per partition (QOS);
  - chains with `--dependency`;
  - checkpoints and a clean stop before 12 h;
  - read-only frozen copies of command files, because a race once failed 12 jobs in 0 s.

---

## 12. Tests (`tests/`)

| Test | What it proves |
|---|---|
| `test_point_jacobian_matches_mj_jac` | our surface-point Jacobian = MuJoCo's |
| `test_sensitivity_matches_finite_differences` | the analytic CRLB sensitivity is right |
| `test_ground_truth_torque_matches_constraint_forces` | the ground-truth `τ_ext` = MuJoCo's contact constraint forces |
| `test_cone_fit_recovers_known_contact` | the cone fit finds a planted contact and its force |
| `test_observer_converges_to_applied_wrench` | the observer tracks a known external wrench |
| `test_projection_round_trip_and_covariance` | camera projection and covariance propagation |
| `test_crlb_rank_and_prior` | the rank detection and prior handling |
| `test_friction_id_recovers_parameters` | RLS recovers planted friction errors |
| `test_observer_filter_reduces_velocity_noise` | the output filter does its job |
| `test_reset_step_and_outcome` (RL) | every task and robot resets, steps and ends with a valid outcome |
| `test_force_channel_is_the_tail` (RL) | the force block sits where the masking code expects |
| `test_reward_variants_exist` | every reward variant builds |

**Why these tests:** each targets a place where a sign or frame error would silently corrupt every number while
still producing plausible-looking output.

---

## 13. The bugs that taught us something (good viva material)

| Bug | Symptom | Fix / lesson |
|---|---|---|
| velocity noise in the observer | 4 N·m residual floor (Panda) | 25 ms output low-pass → 1 N·m |
| friction model error | 0.9 N·m residual on the ViperX elbow | online friction ID |
| ghost blobs | P = 0.27 at zero evidence | Hill curve |
| tuning rule | "best F1" chose 27 % false alarms | best F1 with FA ≤ 5 % |
| learned term "won" | windows from the same episode in train and test | episode-level split; term off |
| giant arrows in the wrist camera | half the 128 px image | cap at 15 % of the width (dataset v2) |
| OpenCV 5 crash | `addWeighted` rejected a NumPy alpha | cast to float |
| int32 overflow when drawing | points just in front of the camera | `_drawable` guard |
| LIBERO upside-down images | overlays mirrored | draw on the flipped view, flip back |
| DataLoader pickling | spawned workers crashed | patch `SequenceDataset` state |
| G0 weights not saved | `eval_every = epochs+1` saved only epoch 0 | save every 10 epochs |
| LIBERO silent load failure | evaluated an untrained policy | stream the output, abort on the error line |
| `common.sh` threads | load 260, 10× slower | `OMP_NUM_THREADS=1` per process |
| RL command-file race | 12 jobs failed in 0 s | frozen read-only copies |
| reference grip 1.3e-7 N | −1e6 returns | references > 0.5 N only, capped squeeze |
| reward hacking (pilot 8) | knocking the object off beat waiting | failures pay the remaining time cost |
| training shares hid failure (block A v1) | 0 placed from the full task in 11 of 14 runs | always evaluate the full task; log `placed_full` |
| `load_friction` not in the RL envs | RL "all realism" excluded gear friction | documented; footnote wherever quoted |

---

## 14. How to reproduce the main results (commands)

```bash
# estimator benchmark (ViperX): collect, calibrate, evaluate, tables
python scripts/collect_probe.py robot=vx300s task=probe_vx300s n_episodes=50 episode_offset=0   # x4 offsets: 200 episodes
python scripts/calibrate_sigma.py robot=vx300s        # writes data/calib/vx300s.yaml from episodes 0-49
python scripts/eval_estimator.py robot=vx300s n_episodes=10   # see slurm/eval_estimator.sbatch for the held-out split
python analysis/estimator_table.py

# LIBERO pipeline (svc-libero env)
python -m svc.data.libero_replay log      --suite libero_object --out data/libero_logs
python -m svc.data.libero_replay calib    --suite libero_object --logs data/libero_logs
python -m svc.data.libero_replay estimate --suite libero_object --logs data/libero_logs --out data/libero_estimates
python -m svc.data.libero_replay render   --suite libero_object --logs data/libero_logs --estimates data/libero_estimates --condition svc_point
python -m svc.train sweep=libero_svc sweep_index=15         # one (task, condition, seed) cell
python -m svc.cross_eval sweep=libero_svc sweep_index=15 test_condition=oracle
python analysis/xeval_table.py

# RL
python -m svc.rl.train_ppo --task weight_sort --robot vx300s --obs svc --seed 0
python -m svc.rl.ablate_force <run dir>
python -m svc.rl.eval_ood_mass <run dir>
python analysis/rl_results.py; python analysis/rl_stats.py
```

Every table in the report is regenerated by `analysis/report_tables.py` and `analysis/make_figures.py` from these
outputs. Nothing is typed by hand.

Continue with Part 4: `04_viva_questions.md`.
