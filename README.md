# SVC — Sensorless Visible Contact

Estimate *where* an end effector is touched from joint state and servo current alone, quantify how well that
is identifiable per embodiment, and render the resulting contact posterior into camera images for visuomotor
policies. Stage 1 is simulation (MuJoCo); Stage 2 is the MERLIN Interbotix + LEAP hardware.

Pipeline (`svc/`): servo current model → momentum-observer residual → friction-cone likelihood over the
end-effector surface → contact particle filter per jaw/finger → CRLB covariance → projected Gaussian overlay.
Only `configs/robot/<robot>.yaml` and the MJCF change between a gripper and a hand.

Living progress report (LaTeX, Overleaf-ready): [report/main.tex](report/main.tex) -- refresh its tables with `python analysis/report_tables.py`, upload `outputs/report_overleaf.zip`. Full write-up: [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md). Paper/slide figures: `python analysis/make_figures.py`
→ `figures/` (PDF + 300 dpi PNG, numbers in `figures/numbers.json`); GPU-rendered condition tiles:
`analysis/render_condition_figure.py`.

## Environments

| env | contents | status |
| --- | --- | --- |
| `svc` (`~/.conda/envs/svc`) | MuJoCo 3.10, robosuite 1.5.1, ManiSkill 3, torch 2.11 cu128, hydra, this package | built; `environment/setup_svc.sh` rebuilds it |
| `svc-libero` | LIBERO + robosuite 1.4.1 + BC-Transformer, torch 2.4.1 cu121, mujoco 3.2.7 | built; `environment/setup_libero.sh`; Panda spec `panda_libero` |
| `svc-lerobot` | LeRobot 0.4.4 (ACT, Diffusion Policy) + gym-aloha, torch 2.10 cu128 | built; `environment/setup_lerobot.sh` |

robosuite and ManiSkill in `svc` are the editable CamPose sources in `../pre-BTP/CamPoseOpensource`.
Robot models come from MuJoCo Menagerie in `third_party/mujoco_menagerie` (VX300s, LEAP hand, ALOHA 2).
Headless rendering needs `MUJOCO_GL=egl PYOPENGL_PLATFORM=egl` on a GPU node (`srun -p gpu-a100 --gres=gpu:1`; the
GPU partitions reject jobs without `--gres`). The login node has no GL (not even libGL), so collect and estimate there
(or on CPU), and render or create LIBERO/ALOHA envs with cameras on `gpu-a100` / `gpu-h100`. LIBERO datasets are not
downloaded yet: `python third_party/LIBERO/benchmark_scripts/download_libero_datasets.py --datasets libero_object --use-huggingface`
in `svc-libero` (they go to `data/libero_datasets`, now archived on the login node's NVMe; see the
Archive note in `docs/TECHNICAL_REPORT.md` §12).

```bash
conda activate /export/home/kote/.conda/envs/svc
cd /export/home/kote/yash/BTP
pytest -q                                   # must pass before any policy job (Jacobians, GT torques, QP, observer, projection)
```

## One command per result

| result | command |
| --- | --- |
| probe dataset (gripper) | `python scripts/collect_probe.py robot=vx300s task=probe_vx300s n_episodes=200` |
| probe dataset (hand) | `python scripts/collect_probe.py robot=leap_right task=probe_leap n_episodes=200` |
| σ_r calibration | `python scripts/calibrate_sigma.py robot=vx300s task=probe_vx300s n_episodes=50` |
| estimator metrics (H1) | `python scripts/eval_estimator.py robot=vx300s task=probe_vx300s episode_offset=150 n_episodes=50` |
| estimator table | `python analysis/estimator_table.py data/estimates` |
| observability maps (C2) | `python scripts/observability_map.py robot=leap_right task=probe_leap` |
| learned likelihood | `python scripts/train_learned.py robot=vx300s task=probe_vx300s n_episodes=150` then `estimator.learned_weight=0.5` |
| overlays, all conditions | `MUJOCO_GL=egl python scripts/render_overlays.py robot=vx300s task=probe_vx300s` |
| robosuite (Panda) check | `python scripts/robosuite_demo.py --episodes 2` |
| final media (HD video + stills, median episode) | `MUJOCO_GL=egl python scripts/make_showcase.py robot=vx300s task=probe_vx300s est_dir=data/estimates/vx300s` |
| LIBERO replay → σ → estimates (one job) | `sbatch slurm/libero_pipeline.sbatch libero_object` (svc-libero env) |
| LIBERO condition datasets | `python -m svc.data.libero_replay render --suite libero_object --condition svc_posterior` |
| LIBERO policy (one condition) | `SVC_CONDITION=oracle python -m svc.libero_train benchmark_name=LIBERO_OBJECT lifelong=multitask folder=...` |
| policy sweep cell | `python -m svc.train sweep=libero_main sweep_index=17 dry_run=true` |

SLURM: the cluster QOS allows one GPU job per partition per user (12 h; `gpu-a100`, `gpu-h100`, `gpu`) and only
10-minute CPU jobs, so arrays serialise. Pack work into one job instead: write one command per line and run
`sbatch -c 64 slurm/parallel.sbatch outputs/cmds/<file>.txt` (`slurm/make_cmds.py` writes collect/estimate files).
Everything writes under `$SVC_DATA` (default `data/`), with the git hash and full config in each file's attributes.

Estimator protocol (per robot): σ calibrated on probe episodes 0–49, likelihood temperature and detection
threshold tuned on 50–99, metrics reported on 100–199; the learned term trains on 0–99 only (episode-level split).
LEAP runs without the observer output filter (`estimator.filter_tau=0`): its light fingers have little velocity
noise, so the filter only adds lag.

Media: only `make_showcase.py` writes video, for a few episodes picked near the median error (index.json records
the pick). Policy-condition datasets are regenerated from logs when needed and can be deleted after training.

## RL: can force from motor current replace F/T + tactile sensors? (2026-11)

Environments in `svc/rl/` (`grasp_env.py`, `weight_sort_env.py`, `peg_env.py`, `wipe_env.py`; registry `tasks.py`),
observation sets `blind | svc | svc_basic | oracle | current` (only the force channel differs; `svc_channel.py` is
the improved current-based F/T + grip channel), PPO/SAC in `train_ppo.py`, per-run media in `run_media.py`.

| result | command |
| --- | --- |
| one RL run | `python -m svc.rl.train_ppo --task grasp --robot vx300s --obs svc --seed 0 --env residual_gripper=True --steps 15e6 --envs 16` |
| evaluation only | add `--eval-only` (150 full-task + 150 handed-over episodes, deterministic) |
| videos + graphs for a run | `MUJOCO_GL=egl python -m svc.rl.run_media data/rl/vx300s/svc-residualgripperTrue_s0 --ckpt final` |
| whole experiment plan | `python outputs/cmds/rl_plan.py` (writes `outputs/cmds/plan/*.txt`; `--submit G --split` chains SLURM jobs) |
| run ledger, matrix, task tables | `python analysis/rl_results.py` → `figures/rl_runs.csv/.md`, `report/generated/rl_*.tex`, `report/figures/fig_rl_*.png` |
| bootstrap CIs vs blind, force-masking ablation | `python -m svc.rl.ablate_force <run dir>` (or `python slurm/ablate_gen.py pending`), then `python analysis/rl_stats.py` → `report/generated/rl_stats.tex`, `rl_ablation.tex`, `report/figures/fig_rl_ablation.png` |
| RL tests | `PYTHONPATH=. pytest -q tests/test_rl_envs.py` (every task builds and steps; force channel is the observation tail) |
| svc channel vs ground truth | `python analysis/svc_channel_report.py` → `data/svc_plus/<robot>.json` |
| everything (tables, report, paper, deck) | `bash scripts/final_build.sh` (`TECTONIC`, `DECK_NODE_PATH`, `APPLY_THEME` env vars) |
| submission archive | `bash scripts/make_submission.sh` → `outputs/submission/BTP_SVC_<date>.zip` |
| project website | `python website/build_site.py` → `website/site/index.html` (static; `python -m http.server -d website/site`) |

Gripper grasp-type tasks use `--env residual_gripper=True` (free Cartesian control learned the grasp on 0 of 15
seeds; residual control on the scripted plan on 15 of 15). Archives of earlier variants stay in `data/rl_*`
(`rl_blockA_v1`, `rl_blockA_v2_free`, `rl_pilot_v1..v11`, `rl_matrix_v1`); every one is listed in the ledger.
Paper: `report/paper/paper.tex`; living report: `report/main.tex`; deck: `report/slides/SVC_final.pptx`.

## Layout

```
configs/      robot/ (embodiments), task/ (probe scenes), estimator/, overlay/, sweep/ (array index -> cell)
svc/robots    RobotSpec + RobotIndex (joint coupling, groups), surface sampling with kNN graph
svc/sim       scenes (MjSpec), servo current/encoder model, domain randomisation, GT contacts, probe episodes
svc/estimator nominal dynamics, momentum observer, cone-likelihood QP, particle filter, learned term, offline runner
svc/observability  sensitivity, Fisher information, CRLB maps
svc/render    pinhole camera + covariance projection, overlays, the 8 policy conditions, re-rendering from logs
svc/data      HDF5 episode store, robosuite/LIBERO adapters
scripts/      Hydra entry points          analysis/  tables and figures      slurm/  array templates
tests/        unit tests                  environment/  env build scripts
```

## Conventions

- Reduced coordinates: mimic joints (VX300s jaws) are folded into one coordinate, so the single gripper servo's
  current is what the estimator sees, exactly as on hardware.
- The estimator never sees the scene: its model is the robot MJCF alone (or a frozen copy of the robosuite
  model), with nominal parameters, while the simulated robot is domain-randomised per episode.
- Forces are those the environment applies to the robot; surface normals point out of the robot.
- Cameras use the OpenCV convention (x right, y down, z forward); `T_cam_world` maps world to camera.
- Residual: momentum observer (+ optional output low-pass) with online friction identification on contact-free
  motion (`svc/estimator/friction.py`); σ is per joint and switches between a moving and a stiction-band value.
- LIBERO (500 Hz physics, 20 Hz policy): residual every physics step, localisation once per policy step, both in
  the offline estimates (training data) and the online estimator used in evaluation rollouts
  (`svc/data/libero_online.py`). Its OSC Panda has no joint targets, so `ec2c` uses the end-effector goal error.

## Findings so far (2026-10-30) and known issues

Checks of the outputs against what the physics predicts (`analysis/check_friction_id.py`, `analysis/error_vs_physics.py`):
- Friction ID recovers the true randomised friction on the VX300s arm (elbow Coulomb corr 0.98, error 5× below the
  true deviation; damping corr 0.94–0.97). It does not work on the gripper (too little free motion) and raised its
  σ, so `estimator/vx300s.yaml` excludes it: jaw F1 +0.05–0.06 (paired, 100 test episodes, ~5 s.e.).
- Recall vs force behaves as expected (misses are almost all < 2 N). Localisation error *grows* with force on LEAP,
  but that is confounded by where the contact is: distal links (4 joints upstream) 12–18 mm, middle/proximal links
  (1–3 joints) 21–33 mm, and the strongest presses land on proximal links — the C2 observability ordering. Multi-point
  contacts (2+ points per finger) add ~10 mm.
- The per-step CRLB is not a lower bound for this estimator (median error/CRLB ≈ 0.6): the estimator also uses the
  mesh prior and temporal filtering. Coverage of `cov + cov_crlb` is 0.7–0.8 (target 0.9); calibrating the overlay
  covariance scale on validation episodes is the open fix.
- The learned term overfits from the first epoch once validation holds out whole episodes (the earlier good numbers
  came from the leaky window split); training now keeps the best epoch. It needs far more data or a smaller model
  before it is worth evaluating.
- LIBERO: the default detection threshold gave 33% hand false alarms (57% of them with no contact at all:
  max-over-candidates noise). Tuned on held-out demos 3–12 (`data/libero_tuning`), threshold 64 / temperature 10
  (`configs/estimator/panda_libero.yaml`) brings hand false alarms to 4% and finger false alarms to 0.5% while
  finger F1 rises to 0.96/0.94. Hand detection stays weak (F1 ≈ 0.38): hand contacts are rare and carry little
  torque. Wrist-camera force arrows were far too long; the main sweep (`configs/sweep/libero_svc.yaml`) caps them
  at 15% of the image width and renders into `data/policy_datasets_v2`, leaving G0's data (`libero_main`) untouched.
- **G0 (LIBERO-Object, BC-Transformer, 50 epochs, 20 rollouts × 10 tasks × 3 seeds):** oracle contact overlays
  0.887 ± 0.028 success vs plain images 0.727 ± 0.065 (+16 pts; Welch p = 0.036 over seeds, Wilcoxon p = 0.027
  over tasks, 532/600 vs 436/600 rollouts). Oracle wins on 8 of 10 tasks (task 0 +0.48, task 9 +0.37) and also
  cuts the seed-to-seed spread; it loses on task 7 (−0.13). So visible contact *can* help this policy, and the
  main sweep (SVC conditions) has a 16-point gap to recover. Logs: `outputs/slurm/train_libero_main_*`.
- Overlay blobs now fade to zero on the n-σ ellipse (`draw_gaussian`); the old truncated Gaussian drew a visible
  square edge around large posteriors. G0 was rendered before this change; the v2 sweep re-renders all conditions.
- Showcase media cover the longest detected contact stretch (±1.5 s) with the camera aimed there, and stills are
  taken only where a contact is both real and detected (the first version framed the whole probe episode and
  could show stills with nothing drawn).
- Policy training check (2026-10-30): train and evaluation images match. The evaluation env draws the same overlay at
  the same place and time as the re-rendered demos (`outputs/checks/eval_vs_train.py`, LIBERO's own SubprocVectorEnv
  path); demo images and replay agree to <1° per joint with zero time lag. One bug: G0 saved only the untrained
  epoch-0 weights (`eval_every = epochs+1`). Its success numbers are still valid, because LIBERO evaluates the
  final in-memory policy, but no trained G0 checkpoint exists. Runs now save `multitask_model_ep{0,10,..,50}.pth`.
- Main sweep `libero_svc` launched 2026-10-30 (render 34506, training 34507–34517; indices 3–23, plain reused from
  G0). Rendering it exposed a crash in `markers`/`binary`: a reference point a few mm in front of the wrist camera
  projects to coordinates OpenCV cannot take. Such points (and arrows starting at them) are now skipped
  (`overlay._drawable`), and the render job now fails if any condition fails, so dependent training never starts on
  missing data.
- LIBERO estimation also runs on CPU (login node): `MUJOCO_GL=glx` keeps robosuite from loading EGL, and no GL
  context is ever created without cameras.
- P(contact) is a zero-anchored Hill curve (`contact_probability`): the logistic it replaced gave 0.27 for zero
  evidence at LEAP's low threshold and drew ghost blobs (e.g. on the fixed palm) into the overlays.
