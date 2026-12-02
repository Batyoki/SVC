# Media for data/rl_pilot_v11/vx300s/svc-residualgripperTrue_s0

task grasp, robot vx300s, observation set svc, reward shaped, algorithm ppo, policy file ppo.zip (config.json in the run dir has every argument).
Episodes: fixed seeds from 10000, deterministic actions, full task (no handover).

| folder | episode |
|---|---|
| ep10000_placed | seed 10000, success, 66 steps, return 15.96, metrics {} |
| ep10002_timeout | seed 10002, failure, 290 steps, return -5.86, metrics {} |

curve.png: share of training episodes per outcome vs training steps (progress.csv).
