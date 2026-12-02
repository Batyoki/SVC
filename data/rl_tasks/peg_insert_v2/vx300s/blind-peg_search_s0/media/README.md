# Media for data/rl_tasks/peg_insert_v2/vx300s/blind-peg_search_s0

task peg_insert_v2, robot vx300s, observation set blind, reward peg_search, algorithm ppo, policy file ppo.zip (config.json in the run dir has every argument).
Episodes: fixed seeds from 10000, deterministic actions, full task (no handover).

| folder | episode |
|---|---|
| ep10000_inserted | seed 10000, success, 45 steps, return 11.22, metrics {'peak_force': 7.1221658571651645, 'steps': 55.0, 'inserted': 1.0, 'hole_err_mm': 5.317538665139158} |
| ep10001_jammed | seed 10001, failure, 50 steps, return -8.15, metrics {'peak_force': 15.027333676452246, 'steps': 60.0, 'inserted': 0.0, 'hole_err_mm': 2.367180593051189} |

curve.png: share of training episodes per outcome vs training steps (progress.csv).
