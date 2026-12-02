# Media for data/rl/ur5e_leap/svc_basic_s1

task grasp, robot ur5e_leap, observation set svc_basic, reward shaped, algorithm ppo, policy file ppo.zip (config.json in the run dir has every argument).
Episodes: fixed seeds from 10000, deterministic actions, full task (no handover).

| folder | episode |
|---|---|
| ep10000_lost | seed 10000, failure, 40 steps, return -5.36, metrics {} |
| ep10002_placed | seed 10002, success, 95 steps, return 16.44, metrics {} |

curve.png: share of training episodes per outcome vs training steps (progress.csv).
