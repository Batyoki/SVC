# Media for data/rl_pilot_v10/vx300s_leap/svc-planminrate0.3_s40

task grasp, robot vx300s_leap, observation set svc, reward shaped, algorithm ppo, policy file ppo.zip (config.json in the run dir has every argument).
Episodes: fixed seeds from 10000, deterministic actions, full task (no handover).

| folder | episode |
|---|---|
| ep10000_lost | seed 10000, failure, 73 steps, return -3.98, metrics {} |
| ep10001_placed | seed 10001, success, 133 steps, return 14.62, metrics {} |

curve.png: share of training episodes per outcome vs training steps (progress.csv).
