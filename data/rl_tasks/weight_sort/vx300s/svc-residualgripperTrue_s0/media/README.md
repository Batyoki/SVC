# Media for data/rl_tasks/weight_sort/vx300s/svc-residualgripperTrue_s0

task weight_sort, robot vx300s, observation set svc, reward shaped, algorithm ppo, policy file ppo.zip (config.json in the run dir has every argument).
Episodes: fixed seeds from 10000, deterministic actions, full task (no handover).

| folder | episode |
|---|---|
| ep10000_placed | seed 10000, success, 66 steps, return 14.89, metrics {'heavy': 1.0, 'sorted': 1.0} |
| ep10001_crushed | seed 10001, failure, 55 steps, return -3.49, metrics {'heavy': 1.0, 'sorted': 0.0} |

curve.png: share of training episodes per outcome vs training steps (progress.csv).
