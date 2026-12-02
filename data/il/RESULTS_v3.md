# Imitation results, 2026-11-20..22

Same demos for every student (privileged PPO teacher, successful episodes only), same 3x256 MLP; evaluated on the PPO eval_v2 episodes. PPO columns: report/review/reeval_v2_table.json (3 seeds).

## A. ViperX weight sorting, all 1284 demos

| Sensor | n | BC placed | BC right tray | p svc > it (BC) | PPO placed | PPO right tray | p svc > it (PPO) |
|---|---|---|---|---|---|---|---|
| No force (blind) | 5 | 0.29 ± 0.01 | 0.71 ± 0.03 | 0.004 | 0.18 ± 0.06 | 0.56 ± 0.18 | 0.050 |
| Raw motor current | 5 | 0.32 ± 0.03 | 0.75 ± 0.05 | 0.008 | 0.06 ± 0.10 | 0.11 ± 0.20 | 0.050 |
| Current as Touch | 5 | 0.35 ± 0.03 | 0.89 ± 0.04 | 0.008 | 0.08 ± 0.15 | 0.20 ± 0.35 | 0.050 |
| Real F/T + tactile sensor | 5 | 0.42 ± 0.03 | 0.98 ± 0.02 | 0.742 | 0.07 ± 0.05 | 0.37 ± 0.05 | 0.050 |
| Real F/T + tactile, 10-step history | 5 | 0.42 ± 0.04 | 0.99 ± 0.01 | 0.738 | – | – | – |
| **SVC (ours)** | 5 | 0.41 ± 0.04 | 0.99 ± 0.01 | – | 0.39 ± 0.06 | 0.96 ± 0.04 | – |
| **SVC (ours), 10-step history** | 5 | 0.43 ± 0.03 | 0.98 ± 0.01 | 0.802 | 0.28 ± 0.07 | 0.97 ± 0.02 | 0.100 |
| Privileged: true force + true mass | 5 | 0.43 ± 0.02 | 0.99 ± 0.01 | 0.853 | 0.38 ± 0.06 | 0.96 ± 0.06 | 0.400 |

## B. Fewer demos (ViperX weight sorting, 3 seeds, placed / right tray)

| Sensor | 25 demos | 50 demos | 100 demos | 200 demos | 400 demos | 1284 demos |
|---|---|---|---|---|---|---|
| No force (blind) | 0.18 / 0.52 | 0.17 / 0.46 | 0.21 / 0.59 | 0.23 / 0.63 | 0.29 / 0.72 | 0.29 / 0.71 |
| Current as Touch | 0.24 / 0.60 | 0.24 / 0.69 | 0.30 / 0.77 | 0.32 / 0.83 | 0.32 / 0.85 | 0.35 / 0.89 |
| Real F/T + tactile sensor | 0.27 / 0.71 | 0.31 / 0.89 | 0.40 / 0.97 | 0.40 / 0.98 | 0.42 / 0.99 | 0.42 / 0.98 |
| **SVC (ours)** | 0.34 / 0.96 | 0.36 / 0.98 | 0.38 / 0.95 | 0.39 / 1.00 | 0.41 / 0.99 | 0.41 / 0.99 |
| **SVC (ours), 10-step history** | 0.38 / 0.98 | 0.41 / 0.99 | 0.41 / 0.98 | 0.40 / 0.99 | 0.40 / 0.99 | 0.43 / 0.98 |
| Privileged: true force + true mass | 0.43 / 0.98 | 0.44 / 0.99 | 0.42 / 0.99 | 0.42 / 0.98 | 0.40 / 0.99 | 0.43 / 0.99 |

p (svc > it, placed) per demo count:

- No force (blind): 25: 0.05, 50: 0.05, 100: 0.05, 200: 0.05, 400: 0.05
- Current as Touch: 25: 0.10, 50: 0.05, 100: 0.05, 200: 0.05, 400: 0.05
- Real F/T + tactile sensor: 25: 0.05, 50: 0.05, 100: 0.60, 200: 0.80, 400: 0.80
- **SVC (ours), 10-step history**: 25: 0.95, 50: 1.00, 100: 0.90, 200: 0.75, 400: 0.30
- Privileged: true force + true mass: 25: 1.00, 50: 1.00, 100: 0.95, 200: 0.95, 400: 0.25

## C. Unseen masses (full-data students, 100 episodes from seed 20000, placed / right tray)

| Sensor | light_lighter | heavy_heavier | gap_narrow |
|---|---|---|---|
| No force (blind) | 0.33 / 0.74 | 0.30 / 0.78 | 0.25 / 0.56 |
| Raw motor current | 0.32 / 0.77 | 0.33 / 0.81 | 0.25 / 0.58 |
| Current as Touch | 0.37 / 0.95 | 0.37 / 0.93 | 0.22 / 0.57 |
| Real F/T + tactile sensor | 0.44 / 1.00 | 0.38 / 0.97 | 0.28 / 0.98 |
| **SVC (ours)** | 0.41 / 0.97 | 0.39 / 0.98 | 0.28 / 0.92 |
| **SVC (ours), 10-step history** | 0.39 / 1.00 | 0.42 / 0.98 | 0.26 / 0.96 |
| Privileged: true force + true mass | 0.41 / 1.00 | 0.38 / 0.96 | 0.22 / 0.98 |

## D. Real-servo current imperfections at test time (full-data students, seeds 10000-10099)

| Sensor | clean | lag_stale | bias | bias_x3 | kt_drift | all_sensor |
|---|---|---|---|---|---|---|
| Raw motor current | 0.32 / 0.75 | 0.33 / 0.76 | 0.28 / 0.71 | 0.29 / 0.71 | 0.31 / 0.76 | 0.27 / 0.76 |
| Current as Touch | 0.35 / 0.89 | 0.37 / 0.86 | 0.35 / 0.83 | 0.35 / 0.79 | 0.33 / 0.85 | 0.25 / 0.69 |
| **SVC (ours)** | 0.41 / 0.99 | 0.39 / 0.98 | 0.39 / 0.98 | 0.36 / 0.87 | 0.40 / 0.99 | 0.33 / 0.93 |
| **SVC (ours), 10-step history** | 0.43 / 0.98 | 0.42 / 0.98 | 0.41 / 0.97 | 0.36 / 0.89 | 0.43 / 0.98 | 0.38 / 0.98 |

(F/T sensor students are unaffected by current imperfections by construction.)

## E. grasp_vx300s_leap: imitation vs PPO (teacher oracle_s2, obs oracle)

| Sensor | n | BC placed | p svc > it (BC) | PPO placed | p svc > it (PPO) |
|---|---|---|---|---|---|
| No force (blind) | 5 | 0.62 ± 0.02 | 0.623 | 0.00 ± 0.00 | 0.400 |
| Raw motor current | 5 | 0.62 ± 0.02 | 0.567 | 0.17 ± 0.30 | 0.400 |
| Current as Touch | 5 | 0.62 ± 0.05 | 0.500 | – | – |
| Real F/T + tactile sensor | 5 | 0.63 ± 0.03 | 0.726 | 0.41 ± 0.35 | 0.700 |
| Real F/T + tactile, 10-step history | 5 | 0.62 ± 0.03 | 0.560 | – | – |
| **SVC (ours)** | 5 | 0.62 ± 0.03 | – | 0.32 ± 0.45 | – |
| **SVC (ours), 10-step history** | 5 | 0.63 ± 0.03 | 0.714 | – | – |
| Privileged: true force + true mass | 5 | 0.62 ± 0.03 | 0.532 | – | – |

## E. grasp_ur5e_leap: imitation vs PPO (teacher current_s2, obs current)

| Sensor | n | BC placed | p svc > it (BC) | PPO placed | p svc > it (PPO) |
|---|---|---|---|---|---|
| No force (blind) | 5 | 0.60 ± 0.01 | 0.944 | 0.00 ± 0.00 | 1.000 |
| Raw motor current | 5 | 0.59 ± 0.03 | 0.619 | 0.34 ± 0.30 | 1.000 |
| Current as Touch | 5 | 0.59 ± 0.02 | 0.671 | 0.13 ± 0.00 | – |
| Real F/T + tactile sensor | 5 | 0.61 ± 0.02 | 0.956 | 0.12 ± 0.22 | 1.000 |
| Real F/T + tactile, 10-step history | 5 | 0.60 ± 0.01 | 0.901 | – | – |
| **SVC (ours)** | 5 | 0.59 ± 0.02 | – | 0.00 ± 0.00 | – |
| **SVC (ours), 10-step history** | 5 | 0.61 ± 0.02 | 0.984 | 0.00 ± 0.00 | – |
| Privileged: true force + true mass | 5 | 0.58 ± 0.04 | 0.500 | 0.00 ± 0.00 | – |

## F. Real F/T + tactile sensor imperfections at test time (seeds 10000-10099, placed / right tray)

| Sensor | ideal | noise 0.3 N | noise 1 N | offset 0.5 N | offset 1 N | offset 2 N | noise 0.5 + offset 1 N |
|---|---|---|---|---|---|---|---|
| Real F/T + tactile sensor | 0.42 / 0.98 | 0.39 / 0.99 | 0.38 / 0.98 | 0.33 / 0.96 | 0.24 / 0.73 | 0.15 / 0.60 | 0.25 / 0.74 |
| Real F/T + tactile, 10-step history | 0.42 / 0.99 | 0.39 / 0.99 | 0.36 / 0.98 | 0.31 / 0.96 | 0.26 / 0.81 | 0.17 / 0.65 | 0.25 / 0.80 |
| **SVC (ours)** (own estimation noise, unchanged) | 0.41 / 0.99 | 0.41 / 0.99 | 0.41 / 0.99 | 0.41 / 0.99 | 0.41 / 0.99 | 0.41 / 0.99 | 0.41 / 0.99 |
| **SVC (ours), 10-step history** (own estimation noise, unchanged) | 0.43 / 0.98 | 0.43 / 0.98 | 0.43 / 0.98 | 0.43 / 0.98 | 0.43 / 0.98 | 0.43 / 0.98 | 0.43 / 0.98 |

Offset = per-episode error after taring (drift); noise = white noise per reading. Forces in N; the weight classes differ by 1.3-3.0 N.

## G. Hand weight sorting (ViperX + LEAP) by imitation; teacher grasp policy + scripted tray-B shift (oracle_s2); PPO: every set 0

| Sensor | n | BC placed | BC right tray | p svc > it (BC) | PPO placed | PPO right tray | p svc > it (PPO) |
|---|---|---|---|---|---|---|---|
| No force (blind) | 5 | 0.43 ± 0.02 | 0.89 ± 0.06 | 0.353 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.000 |
| Raw motor current | 5 | 0.43 ± 0.03 | 0.88 ± 0.04 | 0.468 | 0.01 ± 0.02 | 0.33 ± 0.58 | 1.000 |
| Current as Touch | 5 | 0.43 ± 0.01 | 0.87 ± 0.03 | 0.167 | – | – | – |
| Real F/T + tactile sensor | 5 | 0.43 ± 0.03 | 0.87 ± 0.03 | 0.345 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.000 |
| Real F/T + tactile, 10-step history | 5 | 0.43 ± 0.05 | 0.87 ± 0.04 | 0.401 | – | – | – |
| **SVC (ours)** | 5 | 0.44 ± 0.02 | 0.86 ± 0.02 | – | 0.00 ± 0.00 | 0.00 ± 0.00 | – |
| **SVC (ours), 10-step history** | 5 | 0.43 ± 0.03 | 0.88 ± 0.03 | 0.238 | – | – | – |
| Privileged: true force + true mass | 5 | 0.43 ± 0.03 | 0.91 ± 0.01 | 0.440 | – | – | – |
