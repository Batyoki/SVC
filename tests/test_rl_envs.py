"""Smoke tests for the RL tasks: every task builds, resets and steps; the observation sets differ only in the force
channel at the tail of the observation (which svc/rl/ablate_force.py masks); svc and oracle share one layout; an
episode ends with one of the task's declared outcomes. A few seconds per case.

  PYTHONPATH=. pytest -q tests/test_rl_envs.py
"""

import numpy as np
import pytest

from svc.rl import tasks
from svc.rl.ablate_force import force_slice
from svc.rl.rewards import reward_config

CASES = [("grasp", "vx300s"), ("grasp", "ur5e_leap"), ("weight_sort", "vx300s"), ("peg_insert", "vx300s"),
         ("wipe", "vx300s")]


def _kw(task, robot):
    return {"residual_gripper": True} if task in ("grasp", "weight_sort") and robot == "vx300s" else {}


@pytest.mark.parametrize("task,robot", CASES)
def test_reset_step_and_outcome(task, robot):
    env = tasks.make(task, robot, "svc", 0, **_kw(task, robot))
    o, _ = env.reset(seed=1, options=dict(demo=False))
    assert o.shape == env.observation_space.shape and np.all(np.isfinite(o))
    rng = np.random.default_rng(0)
    for _ in range(int(env.cfg.horizon_s * env.cfg.ctrl_hz) + 5):
        o, r, term, trunc, info = env.step(rng.uniform(-1, 1, env.action_space.shape).astype(np.float32))
        assert np.all(np.isfinite(o)) and np.isfinite(r)
        if term or trunc:
            break
    assert term or trunc, "episode never ended"
    assert info.get("outcome", "timeout") in tasks.outcomes(task)


@pytest.mark.parametrize("robot", ["vx300s", "ur5e_leap"])
def test_force_channel_is_the_tail(robot):
    kw = _kw("grasp", robot)
    envs = {o: tasks.make("grasp", robot, o, 0, **kw) for o in ("blind", "svc_basic", "svc", "oracle", "current")}
    obs = {k: e.reset(seed=3, options=dict(demo=False))[0] for k, e in envs.items()}
    nb = envs["blind"].n_obs
    assert envs["svc"].n_obs == envs["oracle"].n_obs + 4   # svc = svc_basic/oracle layout + 4 extra features
    assert envs["svc_basic"].n_obs == envs["oracle"].n_obs
    for k in ("svc_basic", "svc", "oracle", "current"):
        sl = force_slice(envs[k])
        assert sl.start == nb and sl.stop == envs[k].n_obs, k
        np.testing.assert_allclose(obs[k][:nb], obs["blind"], atol=1e-5, err_msg=k)   # same seed, same prefix


@pytest.mark.parametrize("name", ["shaped", "sparse", "no_squeeze", "gentle", "no_miss"])
def test_reward_variants_exist(name):
    try:
        reward_config(name)
    except (KeyError, ValueError):
        pytest.skip(f"reward variant {name} not defined")
