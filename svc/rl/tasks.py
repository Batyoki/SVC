"""Registry of the force-sensing RL tasks (all share GraspEnv's robots, physics, servo current model, observation
sets and reward variants). train_ppo --task NAME.

  grasp        pick-and-place of fragile objects of unseen width onto a tray of uncertain height (svc/rl/grasp_env.py)
  weight_sort  same-looking objects, light or heavy: put light ones on tray A, heavy ones on tray B 12 cm further;
               only the felt weight tells which (svc/rl/weight_sort_env.py)
  peg_insert   ViperX: a held peg into a hole with 1.5 mm clearance whose position the camera knows to ±5 mm; feeling
               the contact (and not jamming) finds the hole (svc/rl/peg_env.py)
  wipe         press on a surface of unknown height and tilt at a target force while sweeping along it: the force
               error is the score (svc/rl/wipe_env.py)
"""

from __future__ import annotations

import importlib

TASKS = {
    "grasp": ("svc.rl.grasp_env", "GraspEnv", "GraspEnvConfig"),
    "weight_sort": ("svc.rl.weight_sort_env", "WeightSortEnv", "WeightSortConfig"),
    "peg_insert": ("svc.rl.peg_env", "PegInsertEnv", "PegInsertConfig"),
    "peg_insert_v2": ("svc.rl.peg_env_v2", "PegInsertEnvV2", "PegInsertConfigV2"),   # force-necessary peg (2026-11-26)
    "wipe": ("svc.rl.wipe_env", "WipeEnv", "WipeConfig"),
}


def classes(task: str):
    mod, env, cfg = TASKS[task]
    m = importlib.import_module(mod)
    return getattr(m, env), getattr(m, cfg)


def make(task: str, robot: str, obs: str, seed: int, reward: str = "shaped", **kw):
    Env, Cfg = classes(task)
    from svc.rl import obs_variants as ov
    if obs in ov.VARIANTS:                  # cat, svc_h10, oracle_plus, ... (svc/rl/obs_variants.py)
        return ov.make(Env, Cfg, obs, robot, seed, reward, **kw)
    return Env(Cfg(robot=robot, obs=obs, reward=reward, **kw), seed=seed)


def make_env(task: str, robot: str, obs: str, seed: int, reward: str = "shaped", **kw):
    def _f():
        return make(task, robot, obs, seed, reward, **kw)
    return _f


def outcomes(task: str) -> tuple[str, ...]:
    return classes(task)[0].OUTCOMES


def success(task: str) -> str:
    return classes(task)[0].SUCCESS
