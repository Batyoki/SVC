# Media for data/rl/ur5e_leap/current_s2

task grasp, robot ur5e_leap, observation set current, reward shaped, algorithm ppo, policy file ppo.zip (config.json in the run dir has every argument).
Episodes: fixed seeds from 10000, deterministic actions, full task (no handover).

| folder | episode |
|---|---|
| ep10000_placed | seed 10000, success, 87 steps, return 16.59, metrics {} |
| ep10003_lost | seed 10003, failure, 67 steps, return -6.14, metrics {} |

curve.png: share of training episodes per outcome vs training steps (progress.csv).
