"""Reward / cost variants for the RL tasks, so the same task can be trained under several reward designs and the
results compared (train_ppo --reward NAME; the run directory and config.json record it).

Every term is a weight in RewardConfig; a variant is a set of overrides. The default ("shaped") is what all runs
before 2026-11-05 used.

  shaped         potential-based shaping (approach -> grasp -> lift -> over the tray -> low over it), +10 placed,
                 -5 crushed, -3 dropped / lost, a squeeze cost above 0.7 x the break force, a press penalty, a small
                 time cost. Potential-based, so it cannot change the optimal policy (Ng et al. 1999).
  sparse         outcomes and the time cost only: the hardest to learn, the cleanest test of what the force buys
  no_squeeze     shaped without the squeeze cost: the policy only learns about fragility from crushing
  gentle         shaped plus an impact cost on the tray force at touchdown and a doubled squeeze cost: rewards
                 handling quality, not only success (where a force channel should help most)
  success_heavy  shaped with +20 placed / -10 crushed: outcome terms dominate the shaping
  no_miss        shaped without the timeout-without-lift cost
  pre_fix        no miss cost and no rest-of-episode time cost on failures: block A v1's reward (until 2026-11-07)
  dense          a classic non-potential dense reward (minus the distance to the current sub-goal each step) in
                 place of the potential: known to create local optima (hovering), kept as a baseline
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RewardConfig:
    time_cost: float = 0.01
    shaping: float = 2.0          # potential-based shaping weight (0: none)
    gamma: float = 0.99           # shaping discount (= PPO's)
    place: float = 10.0
    crush: float = 5.0
    drop: float = 3.0
    lost: float = 3.0
    miss: float = 1.5             # timeout without ever lifting the object (added 2026-11-07; 0 = before). Below
                                  # lost (3): at 3 (pilot 8) knocking the object off beat waiting
    fail_rest_time: bool = True   # a failure (crushed / dropped / lost) also pays the time cost of the steps left,
                                  # so ending an episode early by failing never saves time cost (2026-11-07)
    squeeze: float = 0.5          # x clip(grip / break - 0.7, 0, 2) per step
    press: float = 0.05           # x min(tray force / weight - press_limit, 10) per step while held
    impact: float = 0.0           # x min(tray force / weight - 3, 20) per step (hard touchdowns)
    dense_dist: float = 0.0       # x distance [m] to the current sub-goal per step (non-potential)


VARIANTS: dict[str, dict] = {
    "shaped": {},
    "sparse": dict(shaping=0.0, squeeze=0.0, press=0.0),
    "no_squeeze": dict(squeeze=0.0),
    "gentle": dict(impact=0.02, squeeze=1.0),
    "success_heavy": dict(place=20.0, crush=10.0),
    "dense": dict(shaping=0.0, dense_dist=1.0),
    "no_miss": dict(miss=0.0),
    "pre_fix": dict(miss=0.0, fail_rest_time=False),     # block A v1's reward (before 2026-11-07)
    "peg_search": dict(time_cost=0.05),                 # peg_insert_v2 (svc/rl/peg_env_v2.py); listed here so the CLI accepts it
}


def reward_config(name: str) -> RewardConfig:
    if name not in VARIANTS:
        raise ValueError(f"unknown reward variant {name!r}; known: {sorted(VARIANTS)}")
    return RewardConfig(**VARIANTS[name])
