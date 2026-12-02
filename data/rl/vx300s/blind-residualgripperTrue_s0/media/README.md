# Media for data/rl/vx300s/blind-residualgripperTrue_s0

task grasp, robot vx300s, observation set blind, reward shaped, algorithm ppo, policy file ppo.zip (config.json in the run dir has every argument).
Episodes: fixed seeds from 10000, deterministic actions, full task (no handover).

| folder | episode |
|---|---|
| ep10000_placed | seed 10000, success, 65 steps, return 16.11, metrics {} |
| ep10002_timeout | seed 10002, failure, 290 steps, return -5.99, metrics {} |

curve.png: share of training episodes per outcome vs training steps (progress.csv).
