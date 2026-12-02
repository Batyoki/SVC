# Media for data/rl_pilot_v9/vx300s_leap/svc-demoreset0.8_s40

task grasp, robot vx300s_leap, observation set svc, reward shaped, algorithm ppo, policy file ppo.zip (config.json in the run dir has every argument).
Episodes: fixed seeds from 10000, deterministic actions, full task (no handover).

| folder | episode |
|---|---|
| ep10000_lost | seed 10000, failure, 76 steps, return -7.19, metrics {} |
| ep10001_placed | seed 10001, success, 98 steps, return 15.84, metrics {} |

curve.png: share of training episodes per outcome vs training steps (progress.csv).
