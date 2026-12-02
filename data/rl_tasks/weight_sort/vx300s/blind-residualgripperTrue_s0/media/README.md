# Media for data/rl_tasks/weight_sort/vx300s/blind-residualgripperTrue_s0

task weight_sort, robot vx300s, observation set blind, reward shaped, algorithm ppo, policy file ppo.zip (config.json in the run dir has every argument).
Episodes: fixed seeds from 10000, deterministic actions, full task (no handover).

| folder | episode |
|---|---|
| ep10000_wrong_bin | seed 10000, failure, 47 steps, return -7.19, metrics {'heavy': 1.0, 'sorted': 0.0} |
| ep10004_placed | seed 10004, success, 72 steps, return 16.00, metrics {'heavy': 0.0, 'sorted': 1.0} |

curve.png: share of training episodes per outcome vs training steps (progress.csv).
