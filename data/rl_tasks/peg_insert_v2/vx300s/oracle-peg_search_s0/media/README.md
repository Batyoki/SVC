# Media for data/rl_tasks/peg_insert_v2/vx300s/oracle-peg_search_s0

task peg_insert_v2, robot vx300s, observation set oracle, reward peg_search, algorithm ppo, policy file ppo.zip (config.json in the run dir has every argument).
Episodes: fixed seeds from 10000, deterministic actions, full task (no handover).

| folder | episode |
|---|---|
| ep10000_inserted | seed 10000, success, 50 steps, return 11.10, metrics {'peak_force': 6.478118248986028, 'steps': 60.0, 'inserted': 1.0, 'hole_err_mm': 5.317538665139158} |

curve.png: share of training episodes per outcome vs training steps (progress.csv).
