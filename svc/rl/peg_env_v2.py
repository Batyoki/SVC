"""Peg insertion, force-necessary version (audit 2026-11-16 §4.8; the v1 task is solved blind at 0.96).

What made v1 blind-solvable: a ±5 mm hole offset the camera reports to 3 mm, a 12 s horizon and a 0.01 time cost, so
a learned blind spiral finds the hole. v2: the hole offset is ±12 mm and the camera reports it with 8 mm noise (the
peg lands on the block, not the rim), the horizon is 8 s, the time cost is 0.05 per step and jamming starts at 15 N,
so a blind search is expensive and risky while the contact moment points at the hole. Deterministic reset as in
svc/rl/grasp_env_v2.py.

    python -m svc.rl.train_ppo --task peg_insert_v2 ...   (register below in svc/rl/tasks_v2.TASKS first)
"""

from __future__ import annotations

from dataclasses import dataclass

from svc.rl import rewards
from svc.rl.grasp_env_v2 import DeterministicResetMixin
from svc.rl.peg_env import PegInsertConfig, PegInsertEnv

rewards.VARIANTS.setdefault("peg_search", dict(time_cost=0.05))   # a reward variant, added at import, not edited in


@dataclass
class PegInsertConfigV2(PegInsertConfig):
    hole_jitter: float = 0.012
    hole_vision_noise: float = 0.008
    jam_force: float = 15.0
    horizon_s: float = 8.0
    reward: str = "peg_search"


class PegInsertEnvV2(DeterministicResetMixin, PegInsertEnv):
    pass
