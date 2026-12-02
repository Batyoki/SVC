# Media for data/rl/ur5e_leap/blind_s2

task grasp, robot ur5e_leap, observation set blind, reward shaped, algorithm ppo, policy file ppo.zip (config.json in the run dir has every argument).
Episodes: fixed seeds from 10000, deterministic actions, full task (no handover).

| folder | episode |
|---|---|
| ep10000_timeout | seed 10000, failure, 290 steps, return -5.02, metrics {} |

curve.png: share of training episodes per outcome vs training steps (progress.csv).
