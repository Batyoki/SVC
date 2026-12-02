"""Checks that must pass before any policy job: Jacobians, ground-truth torques, cone fit, observer, projection."""

import mujoco
import numpy as np
import pytest

from svc.estimator.dynamics import NominalDynamics
from svc.estimator.likelihood import cone_edges, fit_cone_forces, tangent_basis
from svc.estimator.observer import MomentumObserver
from svc.observability.fisher import crlb, sensitivity
from svc.render.camera import PinholeCamera, mujoco_camera
from svc.robots.spec import RobotIndex, load_robot_spec
from svc.robots.surface import build_surfaces
from svc.sim.ground_truth import external_torque, robot_contacts
from svc.sim.scenes import CameraSpec, Obstacle, build_scene

ROBOTS = ["vx300s", "leap_right"]


@pytest.fixture(scope="module", params=ROBOTS)
def robot(request):
    spec = load_robot_spec(request.param)
    dyn = NominalDynamics(spec)
    rng = np.random.default_rng(0)
    rngs = dyn.idx.joint_ranges()
    q = rng.uniform(rngs[:, 0] * 0.5, rngs[:, 1] * 0.5)
    dyn.update(q, rng.normal(size=dyn.n))
    return spec, dyn, build_surfaces(dyn.model, dyn.data, dyn.idx, n_points=300)


def test_point_jacobian_matches_mj_jac(robot):
    spec, dyn, surf = robot
    for s in surf.values():
        p, _ = s.to_world(dyn.data, dyn.idx, np.arange(0, s.n, 37))
        b = s.body_ids(dyn.idx)[np.arange(0, s.n, 37)]
        Jp, Jr = dyn.point_jacobians(p, b)
        jp, jr = np.zeros((3, dyn.model.nv)), np.zeros((3, dyn.model.nv))
        for k in range(len(p)):
            mujoco.mj_jac(dyn.model, dyn.data, jp, jr, p[k], int(b[k]))
            np.testing.assert_allclose(Jp[k], jp[:, dyn.idx.dofs] @ dyn.idx.A, atol=1e-10)
            np.testing.assert_allclose(Jr[k], jr[:, dyn.idx.dofs] @ dyn.idx.A, atol=1e-10)


def test_sensitivity_matches_finite_differences(robot):
    spec, dyn, surf = robot
    s = next(iter(surf.values()))
    sel = np.arange(0, s.n, 50)
    p, n = s.to_world(dyn.data, dyn.idx, sel)
    b = s.body_ids(dyn.idx)[sel]
    t1, t2 = tangent_basis(n)
    f = -3.0 * n + 0.5 * t1
    Jp, Jr = dyn.point_jacobians(p, b)
    G = sensitivity(Jp, Jr, t1, t2, f)
    h = 1e-6
    for i, t in enumerate([t1, t2]):
        Jp_p, _ = dyn.point_jacobians(p + h * t, b)
        Jp_m, _ = dyn.point_jacobians(p - h * t, b)
        fd = (np.einsum("nkj,nk->nj", Jp_p, f) - np.einsum("nkj,nk->nj", Jp_m, f)) / (2 * h)
        np.testing.assert_allclose(G[..., i], fd, atol=1e-7)


def test_ground_truth_torque_matches_constraint_forces():
    spec = load_robot_spec("leap_right")
    _, m = build_scene(spec, [Obstacle("sphere", [0.02], [0, 0, 0])], floor=False)
    d = mujoco.MjData(m)
    idx = RobotIndex(m, spec)
    mujoco.mj_forward(m, d)
    tip = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "if_ds")]
    m.body_pos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obstacle_0")] = tip + [0, 0, -0.01]
    for _ in range(100):
        mujoco.mj_step(m, d)
    cs = robot_contacts(m, d, idx)
    assert cs and all(c.group == "index" for c in cs)
    assert all(c.force @ c.normal < 0 for c in cs), "environment must push into the robot surface"
    contact_rows = np.zeros(d.nefc, bool)   # rows of robot-environment contacts (self-contacts excluded)
    for c in d.contact[:d.ncon]:
        robot_side = [m.geom_bodyid[g] in idx.robot_bodies for g in (c.geom1, c.geom2)]
        if c.efc_address >= 0 and robot_side[0] != robot_side[1]:
            n_rows = 2 * (c.dim - 1) if m.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL else c.dim
            contact_rows[c.efc_address:c.efc_address + n_rows] = True
    ref = np.zeros(m.nv)
    mujoco.mj_mulJacTVec(m, d, ref, d.efc_force * contact_rows)
    np.testing.assert_allclose(external_torque(m, d, idx, cs), idx.reduce(ref), atol=1e-8)


def test_cone_fit_recovers_known_contact(robot):
    spec, dyn, surf = robot
    s = max(surf.values(), key=lambda s: s.n)
    p, n = s.to_world(dyn.data, dyn.idx)
    b = s.body_ids(dyn.idx)
    Jp, _ = dyn.point_jacobians(p, b)
    D = cone_edges(n, 0.6, 6)
    k = s.n // 3
    f_true = D[k] @ np.array([2.0, 0.5, 0, 0, 1.0, 0])
    r = Jp[k].T @ f_true
    sigma = np.full(dyn.n, 1e-3)
    fit = fit_cone_forces(r, Jp, n, sigma, iters=400)
    assert fit.err[k] < 1e-3 * np.sum((r / sigma) ** 2)
    assert np.all(fit.err >= -1e-9)
    np.testing.assert_allclose(Jp[k].T @ fit.force[k], r, atol=1e-3 * np.abs(r).max() + 1e-9)


def test_observer_converges_to_applied_wrench():
    """Perfect model, noiseless current, a constant external force: r -> Jᵀ F."""
    spec = load_robot_spec("vx300s")
    _, m = build_scene(spec, floor=False)
    d = mujoco.MjData(m)
    idx = RobotIndex(m, spec)
    dyn = NominalDynamics(spec)
    q0 = idx.home_q()
    idx.set_state(d, q0, np.zeros(idx.n))
    mujoco.mj_forward(m, d)
    body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_finger_link")
    F = np.array([0.0, 2.0, -3.0])
    dt = m.opt.timestep
    obs = MomentumObserver(idx.n, 50.0, dt)
    dyn.update(idx.q(d), idx.qd(d))
    obs.reset(dyn.M, idx.qd(d))
    for k in range(1500):
        d.ctrl[[a for a, _ in idx.actuators]] = q0[[j for _, j in idx.actuators]]
        d.xfrc_applied[body, :3] = F if k > 200 else 0.0
        mujoco.mj_step1(m, d)          # positions, velocities, actuator forces at the current state
        tau_m = idx.reduce(d.qfrc_actuator)
        q, qd = idx.q(d), idx.qd(d)
        dyn.update(q, qd)
        r = obs.step(dyn.M, qd, tau_m + dyn.passive - idx.reduce(d.qfrc_constraint * 0), dyn.bias)
        mujoco.mj_step2(m, d)
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, jp, jr, d.xipos[body], body)
    expected = idx.reduce(jp.T @ F)
    # frictionloss is a constraint the nominal observer only approximates; compare joints without it
    ok = m.dof_frictionloss[idx.dofs][idx.red_rows] == 0
    np.testing.assert_allclose(r[ok], expected[ok], atol=0.05 * np.abs(expected).max())


def test_projection_round_trip_and_covariance():
    spec = load_robot_spec("vx300s")
    _, m = build_scene(spec, cameras=[CameraSpec("front", [0.8, 0.4, 0.5], [0.3, 0, 0.2], 60, 320, 240)])
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cam = mujoco_camera(m, d, "front", 320, 240)
    X = np.random.default_rng(1).uniform([0.1, -0.2, 0.0], [0.5, 0.2, 0.4], (20, 3))
    uv, z = cam.project(X)
    assert np.all(z > 0)
    np.testing.assert_allclose(cam.unproject(uv, z), X, atol=1e-9)
    # the lookat point lands at the image centre
    c, _ = cam.project(np.array([[0.3, 0, 0.2]]))
    np.testing.assert_allclose(c[0], [160, 120], atol=1e-6)
    # first-order covariance propagation agrees with sampling for a small Gaussian
    mu, S = X[0], np.diag([1e-4, 4e-4, 1e-4])
    _, S2, _ = cam.project_gaussian(mu, S)
    samples = np.random.default_rng(2).multivariate_normal(mu, S, 20000)
    np.testing.assert_allclose(np.cov(cam.project(samples)[0].T), S2, rtol=0.1)


def test_crlb_rank_and_prior(robot):
    spec, dyn, surf = robot
    s = next(iter(surf.values()))
    p, n = s.to_world(dyn.data, dyn.idx)
    Jp, Jr = dyn.point_jacobians(p, s.body_ids(dyn.idx))
    t1, t2 = tangent_basis(n)
    G = sensitivity(Jp, Jr, t1, t2, -5.0 * n)
    res = crlb([G], n, np.full(dyn.n, 0.05))
    assert np.all(res.rank <= min(5, dyn.n))
    assert np.all(res.sigma_pos <= np.sqrt(2) * 0.03 + 1e-9), "prior bounds the CRLB"
    assert np.all(np.linalg.eigvalsh(res.cov_pos) > -1e-12)


def test_friction_id_recovers_parameters():
    """Synthetic first-order-filtered disturbance from wrong friction: RLS recovers (Δf_c, Δb)."""
    from svc.estimator.friction import FrictionID
    rng = np.random.default_rng(0)
    dt, K, eps = 0.004, 40.0, 0.02
    theta = np.array([[0.8, 0.3], [-0.2, 0.05]])
    fid = FrictionID(2, eps, K, dt, forget=1.0)
    r = np.zeros(2)
    for k in range(5000):
        qd = np.array([np.sin(0.7 * k * dt), 0.5 * np.cos(1.3 * k * dt)])
        d = np.einsum("jk,jk->j", fid.regressor(qd), theta)
        r += K * dt * (d - r)                     # observer: ṙ = K(d - r)
        fid.update(qd, r + rng.normal(0, 0.05, 2), free=True)
    assert np.allclose(fid.theta, theta, atol=0.03), fid.theta


def test_observer_filter_reduces_velocity_noise():
    """White velocity noise enters r through K·M·q̇; the output low-pass must cut it without bias."""
    from svc.estimator.observer import MomentumObserver
    rng = np.random.default_rng(1)
    dt, M = 0.004, np.eye(1) * 3.0
    outs = {}
    for tau in (0.0, 0.025):
        obs = MomentumObserver(1, 40.0, dt, tau)
        obs.reset(M, np.zeros(1))
        rs = [obs.step(M, rng.normal(0, 0.01, 1), np.array([1.0]), np.zeros(1)).copy() for _ in range(3000)]
        outs[tau] = np.array(rs[500:])[:, 0]
    assert outs[0.025].std() < 0.5 * outs[0.0].std()
    assert abs(outs[0.025].mean() - outs[0.0].mean()) < 0.05
