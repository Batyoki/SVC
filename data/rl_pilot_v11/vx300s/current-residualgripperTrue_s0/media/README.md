# Media for data/rl_pilot_v11/vx300s/current-residualgripperTrue_s0

task grasp, robot vx300s, observation set current, reward shaped, algorithm ppo, policy file ppo.zip (config.json in the run dir has every argument).
Episodes: fixed seeds from 10000, deterministic actions, full task (no handover).

| folder | episode |
|---|---|
| ep10000_timeout | seed 10000, failure, 290 steps, return -5.93, metrics {} |
| ep10004_placed | seed 10004, success, 66 steps, return 16.34, metrics {} |

curve.png: share of training episodes per outcome vs training steps (progress.csv).
