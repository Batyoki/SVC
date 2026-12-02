"""svc/estimator/svc_estimator_v2.py: with the new fields at their defaults it must reproduce v1 exactly; the
friction gate must still learn a wrong friction model (large innovations while theta is uncertain pass) and must
refuse updates once a converged fit meets a residual it cannot explain (a contact).

  PYTHONPATH=. pytest -q tests/test_estimator_v2.py
"""

import numpy as np

from svc.estimator.friction import FrictionID
from svc.estimator.svc_estimator import EstimatorConfig, SVCEstimator
from svc.estimator.svc_estimator_v2 import EstimatorConfigV2, SVCEstimatorV2
from svc.robots.spec import load_robot_spec


def _synthetic_episode(spec, n_steps: int, seed: int = 0):
    """Free motion of the nominal robot with a wrong friction model and a 'contact' torque in the last third."""
    from svc.estimator.dynamics import NominalDynamics
    rng = np.random.default_rng(seed)
    dyn = NominalDynamics(spec)
    n, dt = dyn.n, 0.005
    kt = np.asarray(spec.current.kt, float)
    theta = np.stack([rng.uniform(-0.3, 0.3, n), rng.uniform(-0.05, 0.05, n)], 1)
    q0 = dyn.idx.home_q()
    t = np.arange(n_steps) * dt
    amp = 0.3 * np.ones(n)
    q = q0[None] + amp[None] * np.sin(0.8 * t[:, None] + np.arange(n)[None])
    qd = amp[None] * 0.8 * np.cos(0.8 * t[:, None] + np.arange(n)[None])
    cur, tau_ext = [], np.zeros((n_steps, n))
    tau_ext[2 * n_steps // 3:, 1] = 1.5     # a steady 1.5 N m external torque on joint 1 (an undetected contact)
    for k in range(n_steps):
        dyn.update(q[k], qd[k])
        qdd = (qd[min(k + 1, n_steps - 1)] - qd[k]) / dt
        fric_err = -theta[:, 0] * np.tanh(qd[k] / dyn.vel_eps) - theta[:, 1] * qd[k]
        tau_m = dyn.M @ qdd + dyn.bias - dyn.passive + dyn.friction - fric_err - tau_ext[k]
        cur.append(tau_m / kt)
    return dict(q=q, qd=qd, current=np.array(cur)), dict(dt=dt), theta


def test_v2_defaults_reproduce_v1():
    spec = load_robot_spec("vx300s")
    arrays, attrs, _ = _synthetic_episode(spec, 300)
    cfg1 = EstimatorConfig(sigma_r=0.05)
    cfg2 = EstimatorConfigV2(**vars(cfg1))
    e1, e2 = SVCEstimator(spec, cfg1, attrs["dt"]), SVCEstimatorV2(spec, cfg2, attrs["dt"])
    e1.reset(arrays["q"][0], arrays["qd"][0])
    e2.reset(arrays["q"][0], arrays["qd"][0])
    for q, qd, i in zip(arrays["q"], arrays["qd"], arrays["current"]):
        o1, o2 = e1.step(q, qd, i), e2.step(q, qd, i)
        for g in o1:
            assert o1[g].p_contact == o2[g].p_contact
            np.testing.assert_array_equal(o1[g].map_point, o2[g].map_point)
    np.testing.assert_array_equal(e1.friction.theta, e2.friction.theta)


def test_gate_learns_friction_then_refuses_contact():
    spec = load_robot_spec("vx300s")
    arrays, attrs, theta = _synthetic_episode(spec, 2400)
    cfg = EstimatorConfigV2(sigma_r=0.02, friction_id=True, friction_gate=4.0, friction_id_exclude=["left_finger"])
    est = SVCEstimatorV2(spec, cfg, attrs["dt"])
    est.reset(arrays["q"][0], arrays["qd"][0])
    n = len(arrays["q"])
    gated_before = None
    for k, (q, qd, i) in enumerate(zip(arrays["q"], arrays["qd"], arrays["current"])):
        est.residual(q, qd, i, free=True)        # the detector is bypassed: only the gate protects the fit
        if k == 2 * n // 3 - 1:
            theta_free = est.friction.theta.copy()
            gated_before = est.n_gated
    # free motion: the wrong friction is identified on the moving arm joints (large innovations passed the gate)
    arm = slice(0, 6)
    assert np.abs(theta_free[arm] - theta[arm]).max() < 0.08, theta_free[arm] - theta[arm]
    # contact phase: the gate refuses the 1.5 N m step on joint 1, so theta stays where free motion left it
    assert est.n_gated > gated_before + 100
    assert abs(est.friction.theta[1, 0] - theta_free[1, 0]) < 0.05


def test_hold_keeps_particles_through_brief_misses():
    from svc.robots.surface import build_surfaces
    spec = load_robot_spec("vx300s")
    cfg = EstimatorConfigV2(sigma_r=0.05, pf_hold_steps=3)
    est = SVCEstimatorV2(spec, cfg, 0.005)
    q0 = est.idx.home_q()
    est.reset(q0, np.zeros(est.dyn.n))
    g = next(iter(est.pf))
    est.pf[g].idx[:] = 7                       # a converged filter: every particle on one sample
    cand = est._candidates(g) if hasattr(est, "_sel") else None
    est._sel = {}
    cand = est._candidates(g)
    fit = est._fit(np.zeros(est.dyn.n), cand)
    for _ in range(3):                         # three misses: held
        est._update_group(g, cand, fit, 0.0, 0.0, None)
        assert np.all(est.pf[g].idx == 7)
    est._update_group(g, cand, fit, 0.0, 0.0, None)   # the fourth resets
    assert not np.all(est.pf[g].idx == 7)
