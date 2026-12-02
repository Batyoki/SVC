# Imitation (BC) vs PPO, ViperX weight sorting (2026-11-20)

Teacher: PPO oracle_plus s0 (true force + true mass), 3000 demo episodes (seeds 0-2999), 1284 placed kept. Students: same demos, same 3x256 MLP, 5 seeds each; evaluated on the PPO eval_v2 episodes 10000-10149. PPO: report/review/reeval_v2_table.json (3 seeds). p: one-sided exact permutation, svc > row, on placed. Code: svc/il/{record_demos,bc,report_il}.py; logs outputs/il/.

| Sensor | BC placed | BC right tray | p (svc > it, BC) | PPO placed | PPO right tray | p (svc > it, PPO) |
|---|---|---|---|---|---|---|
| No force (blind) | 0.29 ± 0.01 (n=5) | 0.71 ± 0.03 (n=5) | 0.004 | 0.18 ± 0.06 (n=3) | 0.56 ± 0.18 (n=3) | 0.050 |
| Raw motor current | 0.32 ± 0.03 (n=5) | 0.75 ± 0.05 (n=5) | 0.008 | 0.06 ± 0.10 (n=3) | 0.11 ± 0.20 (n=3) | 0.050 |
| Current as Touch (current + q history) | 0.35 ± 0.03 (n=5) | 0.89 ± 0.04 (n=5) | 0.008 | 0.08 ± 0.15 (n=3) | 0.20 ± 0.35 (n=3) | 0.050 |
| Real F/T + tactile sensor | 0.42 ± 0.03 (n=5) | 0.98 ± 0.02 (n=5) | 0.742 | 0.07 ± 0.05 (n=3) | 0.37 ± 0.05 (n=3) | 0.050 |
| Real F/T + tactile, 10-step history | 0.42 ± 0.04 (n=5) | 0.99 ± 0.01 (n=5) | 0.738 | – | – | – |
| SVC, ours (sensorless contact estimate) | 0.41 ± 0.04 (n=5) | 0.99 ± 0.01 (n=5) | – | 0.39 ± 0.06 (n=3) | 0.96 ± 0.04 (n=3) | – |
| SVC, ours, 10-step history | 0.43 ± 0.03 (n=5) | 0.98 ± 0.01 (n=5) | 0.802 | 0.28 ± 0.07 (n=3) | 0.97 ± 0.02 (n=3) | 0.100 |
| Privileged: true force + true mass (teacher) | 0.43 ± 0.02 (n=5) | 0.99 ± 0.01 (n=5) | 0.853 | 0.38 ± 0.06 (n=3) | 0.96 ± 0.06 (n=3) | 0.400 |
