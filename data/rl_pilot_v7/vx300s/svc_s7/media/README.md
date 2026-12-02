# Media for data/rl/vx300s/svc_s7

task grasp, robot vx300s, observation set svc_basic, reward shaped, algorithm ppo, policy file ckpt_3127k.zip (config.json in the run dir has every argument).
Episodes: fixed seeds from 10000, deterministic actions, full task (no handover).

| folder | episode |
|---|---|
| ep10000_placed | seed 10000, success, 46 steps, return 17.78, metrics {} |
| ep10002_timeout | seed 10002, failure, 290 steps, return -4.87, metrics {} |

curve.png: share of training episodes per outcome vs training steps (progress.csv).
