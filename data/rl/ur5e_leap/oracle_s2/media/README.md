# Media for data/rl/ur5e_leap/oracle_s2

task grasp, robot ur5e_leap, observation set oracle, reward shaped, algorithm ppo, policy file ppo.zip (config.json in the run dir has every argument).
Episodes: fixed seeds from 10000, deterministic actions, full task (no handover).

| folder | episode |
|---|---|
| ep10000_lost | seed 10000, failure, 229 steps, return -7.53, metrics {} |
| ep10007_placed | seed 10007, success, 239 steps, return 11.30, metrics {} |

curve.png: share of training episodes per outcome vs training steps (progress.csv).
