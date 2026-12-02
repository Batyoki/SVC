"""svc.rl.tasks with the deterministic-reset envs (svc/rl/grasp_env_v2.py) and, optionally, the guarded force
channel (svc/rl/svc_channel_v2.py). Same make() signature; `channel="v2"` swaps SVCPlus for SVCPlusV2.

    env = tasks_v2.make("weight_sort", "vx300s", "svc", seed, "shaped", residual_gripper=True)
"""

from __future__ import annotations

from svc.rl import tasks as v1

TASKS = {
    "grasp": ("svc.rl.grasp_env_v2", "GraspEnvV2", "svc.rl.grasp_env", "GraspEnvConfig"),
    "weight_sort": ("svc.rl.grasp_env_v2", "WeightSortEnvV2", "svc.rl.weight_sort_env", "WeightSortConfig"),
    "peg_insert_v2": ("svc.rl.peg_env_v2", "PegInsertEnvV2", "svc.rl.peg_env_v2", "PegInsertConfigV2"),
}


def classes(task: str):
    if task not in TASKS:                      # peg / wipe: no v2 yet, v1 classes
        return v1.classes(task)
    import importlib
    em, en, cm, cn = TASKS[task]
    return getattr(importlib.import_module(em), en), getattr(importlib.import_module(cm), cn)


def make(task: str, robot: str, obs: str, seed: int, reward: str = "shaped", channel: str = "v1", **kw):
    if channel == "v2":
        import svc.rl.grasp_env as ge
        from svc.rl.svc_channel_v2 import SVCPlusConfigV2, SVCPlusV2
        ge.SVCPlus = SVCPlusV2                 # GraspEnv._build looks the name up at call time
        kw.setdefault("svc_plus", SVCPlusConfigV2())
    Env, Cfg = classes(task)
    from svc.rl import obs_variants as ov
    if obs in ov.VARIANTS:
        return ov.make(Env, Cfg, obs, robot, seed, reward, **kw)
    return Env(Cfg(robot=robot, obs=obs, reward=reward, **kw), seed=seed)


def make_env(task, robot, obs, seed, reward="shaped", **kw):
    def _f():
        return make(task, robot, obs, seed, reward, **kw)
    return _f


outcomes, success = v1.outcomes, v1.success
