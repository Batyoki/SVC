"""Probe episodes: the robot presses chosen points of its end-effector surface against random obstacles.

Obstacles are placed after sampling (pose, surface point) so every target is reachable and the contact
location covers the whole surface. Each episode logs servo-level proprioception, ground-truth contacts,
and optionally camera frames, at the rates a real Dynamixel bus and camera would deliver.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import mujoco
import numpy as np

from svc.estimator.dynamics import NominalDynamics
from svc.estimator.likelihood import tangent_basis
from svc.robots.spec import RobotIndex, RobotSpec
from svc.robots.surface import SurfaceSet, build_surfaces
from svc.sim.current import RealismConfig, ServoSensors
from svc.sim.domain_rand import DRConfig, apply_dr
from svc.sim.ground_truth import ContactGT, aggregate_by_group, external_torque, robot_contacts
from svc.sim.scenes import CameraSpec, Obstacle, build_scene


@dataclass
class ProbeConfig:
    n_targets: int = 3
    group_weights: dict[str, float] = field(default_factory=dict)  # default: uniform, palm halved
    press_depth: tuple[float, float] = (0.004, 0.015)
    approach_dist: float = 0.03
    slide_dist: tuple[float, float] = (0.0, 0.012)
    move_time: float = 1.0
    press_time: float = 0.6
    hold_time: float = 0.5
    slide_time: float = 0.5
    retract_time: float = 0.5
    free_time: float = 0.6        # contact-free motion at the start: negatives and σ_r calibration
    proprio_hz: float = 200.0
    camera_hz: float = 10.0
    timestep: float = 0.002
    floor: bool = True
    render: bool = False
    cameras: list[CameraSpec] = field(default_factory=list)
    dr: DRConfig = field(default_factory=DRConfig)
    max_tries: int = 60
    ik_tol: float = 3e-3          # approach pose accuracy [m]
    gravity_ff: bool = True
    scenario: str = "press"       # press: quasi-static press/hold/slide · impact: hit the obstacle at speed ·
                                  # push: no obstacles, an external force (a hand) pushes random surface points
    impact_approach: tuple[float, float] = (0.08, 0.15)   # start this far from the surface [m] ...
    impact_time: tuple[float, float] = (0.06, 0.15)       # ... and cover it plus the press depth in this time [s]
    push_force: tuple[float, float] = (2.0, 15.0)         # peak push magnitude [N]
    push_time: tuple[float, float] = (0.3, 1.0)           # push duration [s]
    push_ramp: float = 0.08                               # onset / release time [s]
    push_pull_frac: float = 0.2   # fraction of pushes outside the friction cone (pulls, shear); the rest inside
    push_in_motion: float = 0.3   # fraction of pushes applied while the arm moves (the rest while it holds still)
    realism: RealismConfig = field(default_factory=RealismConfig)


# ---------------------------------------------------------------------------------------- planning
def _ik_point(dyn: NominalDynamics, q0, body: int, p_body, target, ranges, iters=60, lam=1e-4):
    q = q0.copy()
    for _ in range(iters):
        dyn.update(q, np.zeros_like(q))
        R, o = dyn.data.xmat[body].reshape(3, 3), dyn.data.xpos[body]
        x = R @ p_body + o
        err = target - x
        if np.linalg.norm(err) < 2e-4:
            break
        Jp, _ = dyn.point_jacobians(x[None], np.array([body]))
        J = Jp[0]
        q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + lam * np.eye(3), err), ranges[:, 0], ranges[:, 1])
    return q, float(np.linalg.norm(err))


def _random_q(idx: RobotIndex, rng, joints: np.ndarray) -> np.ndarray:
    """Home pose with the joints in `joints` (bool mask) drawn from their sampling ranges."""
    rngs = idx.joint_ranges()
    for j, name in enumerate(idx.spec.reduced_joints):
        if name in idx.spec.sample_ranges:
            rngs[j] = idx.spec.sample_ranges[name]
    q = idx.home_q()
    q[joints] = rng.uniform(rngs[joints, 0], rngs[joints, 1])
    return q


def upstream_joints(dyn: NominalDynamics, s: SurfaceSet) -> np.ndarray:
    """Mask of reduced joints that move any body of the group."""
    m = np.zeros(dyn.n, bool)
    for b in np.unique(s.body_ids(dyn.idx)):
        jp, jr, _ = dyn.body_jacobian(int(b))
        m |= (np.abs(jp).sum(0) + np.abs(jr).sum(0)) > 1e-9
    return m


def _obstacle_touching(x, n, rng) -> Obstacle:
    """An obstacle whose surface passes through x with its outward normal along -n (facing the robot)."""
    shape = rng.choice(["box", "sphere", "cylinder"])
    t1, t2 = tangent_basis(n[None])
    if shape == "sphere":
        r = rng.uniform(0.015, 0.04)
        return Obstacle("sphere", [r], list(x + n * r))
    if shape == "box":
        h = [rng.uniform(0.01, 0.04), rng.uniform(0.01, 0.04), rng.uniform(0.006, 0.03)]
        a = rng.uniform(0, 2 * np.pi)
        ex = np.cos(a) * t1[0] + np.sin(a) * t2[0]
        R = np.stack([ex, np.cross(n, ex), n], axis=1)       # box z along n: -z face touches x
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, R.ravel())
        return Obstacle("box", h, list(x + n * h[2]), list(q))
    r, hl = rng.uniform(0.01, 0.03), rng.uniform(0.02, 0.06)
    a = rng.uniform(0, 2 * np.pi)
    axis = np.cos(a) * t1[0] + np.sin(a) * t2[0]
    R = np.stack([np.cross(axis, n), n, axis], axis=1)       # cylinder axis (z) tangent to the surface
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    return Obstacle("cylinder", [r, hl], list(x + n * r), list(q))


def movable_groups(dyn: NominalDynamics, surfaces: dict[str, SurfaceSet]) -> list[str]:
    """Groups some sensed joint can move. A fixed palm is not probed: no joint feels its contacts."""
    out = []
    for g, s in surfaces.items():
        jp, jr, _ = dyn.body_jacobian(int(s.body_ids(dyn.idx)[0]))
        if np.abs(jp).max() + np.abs(jr).max() > 1e-9:
            out.append(g)
    return out


def plan_target(cfg: ProbeConfig, rng, dyn: NominalDynamics, surfaces: dict[str, SurfaceSet]) -> dict:
    """One (pose, surface point) pair, its approach/press/slide joint targets and a touching obstacle."""
    idx = dyn.idx
    groups = movable_groups(dyn, surfaces)
    w = np.array([cfg.group_weights.get(g, 0.5 if g == "palm" else 1.0) for g in groups])
    ranges = idx.joint_ranges()
    g = groups[rng.choice(len(groups), p=w / w.sum())]
    s = surfaces[g]
    dyn.update(idx.home_q(), np.zeros(dyn.n))
    q = _random_q(idx, rng, upstream_joints(dyn, s))
    k = int(rng.integers(s.n))
    dyn.update(q, np.zeros_like(q))
    x, n = (a[0] for a in s.to_world(dyn.data, idx, np.array([k])))
    body = int(s.body_ids(idx)[k])
    depth = rng.uniform(*cfg.press_depth)
    impact = cfg.scenario == "impact"
    approach = rng.uniform(*cfg.impact_approach) if impact else cfg.approach_dist
    t1, t2 = tangent_basis(n[None])
    ang = rng.uniform(0, 2 * np.pi)
    slide = rng.uniform(*cfg.slide_dist) * (np.cos(ang) * t1[0] + np.sin(ang) * t2[0])
    q_app, e0 = _ik_point(dyn, q, body, s.points[k], x - approach * n, ranges)
    q_press, e1 = _ik_point(dyn, q, body, s.points[k], x + depth * n, ranges)
    q_slide, _ = _ik_point(dyn, q_press, body, s.points[k], x + depth * n + slide, ranges)
    # the press target lies inside the obstacle, so only how far short of the surface it stops matters
    dyn.update(q_press, np.zeros_like(q))
    reach = float((dyn.data.xmat[body].reshape(3, 3) @ s.points[k] + dyn.data.xpos[body] - x) @ n)
    return dict(group=g, point=k, x=x, n=n, depth=depth, q_touch=q, q_app=q_app, q_press=q_press,
                q_slide=q_slide, ik_err=e0, reach=reach, obstacle=_obstacle_touching(x, n, rng),
                press_time=rng.uniform(*cfg.impact_time) if impact else cfg.press_time)


def _min_jerk(q0, q1, T, dt):
    s = np.linspace(0, 1, max(2, int(round(T / dt))))
    s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
    return q0[None] + s[:, None] * (q1 - q0)[None]


def joint_trajectory(home, targets, cfg: ProbeConfig, dt) -> tuple[np.ndarray, np.ndarray]:
    """Desired joint positions at control rate, and the target index active at each step (-1 = free)."""
    segs, tag = [np.repeat(home[None], int(cfg.free_time / dt), 0)], [-1]
    q = home
    for i, t in enumerate(targets):
        for q1, T, lab in [(t["q_app"], cfg.move_time, -1), (t["q_press"], t.get("press_time", cfg.press_time), i),
                           (t["q_press"], cfg.hold_time, i), (t["q_slide"], cfg.slide_time, i),
                           (t["q_app"], cfg.retract_time, i)]:
            segs.append(_min_jerk(q, q1, T, dt))
            tag.append(lab)
            q = q1
        segs.append(_min_jerk(q, home, cfg.move_time, dt))
        tag.append(-1)
        q = home
    labels = np.concatenate([np.full(len(s), l) for s, l in zip(segs, tag)])
    return np.concatenate(segs), labels


# ---------------------------------------------------------------------------------------- rollout
def _touched(model, data, idx, q) -> set:
    """Bodies in contact with the robot at q ('self' for robot-robot contacts)."""
    idx.set_state(data, q, np.zeros(idx.n))
    mujoco.mj_forward(model, data)
    out = set()
    for c in data.contact[:data.ncon]:
        b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
        r1, r2 = b1 in idx.robot_bodies, b2 in idx.robot_bodies
        if r1 and r2:
            out.add("self")
        elif r1 or r2:
            out.add(int(b2 if r1 else b1))
    return out


def _path_touches(model, data, idx, q0, q1, n=10) -> set:
    out = set()
    for a in np.linspace(0, 1, n):
        out |= _touched(model, data, idx, (1 - a) * q0 + a * q1)
    return out


def _plan_press(spec, cfg: ProbeConfig, rng, dyn, surfaces) -> list[dict]:
    targets = []
    for attempt in range(cfg.max_tries):
        t = plan_target(cfg, rng, dyn, surfaces)
        if t["ik_err"] > cfg.ik_tol or t["reach"] < 0.5 * t["depth"]:
            continue
        trial = targets + [t]
        mspec, model = build_scene(spec, [x["obstacle"] for x in trial], cfg.cameras, cfg.floor, cfg.timestep)
        data = mujoco.MjData(model)
        idx = RobotIndex(model, spec)
        home = idx.home_q()
        # free motions (home <-> approach) must touch nothing, and a press may touch only its own obstacle,
        # otherwise the phase labels are wrong and self-contacts pollute the residual
        own = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"obstacle_{len(trial) - 1}")
        free = all(not _path_touches(model, data, idx, home, x["q_app"]) for x in trial)
        press = _path_touches(model, data, idx, t["q_app"], t["q_press"]) | \
            _path_touches(model, data, idx, t["q_press"], t["q_slide"])
        if free and press <= {own}:
            targets = trial
            if len(targets) == cfg.n_targets:
                break
    if not targets:
        raise RuntimeError("could not place any obstacle; relax ProbeConfig ranges")
    return targets


def _plan_push(spec, cfg: ProbeConfig, rng, dyn, surfaces, dt) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Collision-free tour of random poses; one push per leg, during the move or the hold that follows.
    Push direction is fixed in the touched body's frame: inside the friction cone (μ = 0.6) about the inward
    normal, or (push_pull_frac) anywhere outside it, which the estimator's cone prior cannot explain."""
    _, model = build_scene(spec, [], [], cfg.floor, cfg.timestep)
    data = mujoco.MjData(model)
    idx = RobotIndex(model, spec)
    home = idx.home_q()
    groups = movable_groups(dyn, surfaces)
    w = np.array([cfg.group_weights.get(g, 0.5 if g == "palm" else 1.0) for g in groups])
    all_j = np.ones(idx.n, bool)
    segs, tag, pushes = [np.repeat(home[None], int(cfg.free_time / dt), 0)], [-1], []
    q, k0 = home, int(cfg.free_time / dt)
    for i in range(cfg.n_targets):
        for _ in range(cfg.max_tries):
            q1 = _random_q(idx, rng, all_j)
            if not _path_touches(model, data, idx, q, q1, n=15):
                break
        else:
            continue
        T = rng.uniform(*cfg.push_time)
        move, hold = int(cfg.move_time / dt), int((T + 0.6) / dt)
        in_motion = rng.random() < cfg.push_in_motion
        start = k0 + (int(rng.uniform(0.1, 0.4) * move) if in_motion else move + int(0.2 / dt))
        g = groups[rng.choice(len(groups), p=w / w.sum())]
        s = surfaces[g]
        p = int(rng.integers(s.n))
        n_in = -s.normals[p] / np.linalg.norm(s.normals[p])
        t1, t2 = tangent_basis(n_in[None])
        pull = rng.random() < cfg.push_pull_frac
        a = rng.uniform(np.arctan(0.6), np.pi) if pull else rng.uniform(0, np.arctan(0.6))
        b = rng.uniform(0, 2 * np.pi)
        d = np.cos(a) * n_in + np.sin(a) * (np.cos(b) * t1[0] + np.sin(b) * t2[0])
        pushes.append(dict(group=g, point=p, body=int(s.body_ids(idx)[p]), p_body=s.points[p].copy(),
                           n_body=-n_in, dir_body=d, mag=rng.uniform(*cfg.push_force), k0=start,
                           k1=start + int(T / dt), pull=bool(pull), in_motion=bool(in_motion)))
        segs += [_min_jerk(q, q1, cfg.move_time, dt), np.repeat(q1[None], hold, 0)]
        tag += [len(pushes) - 1, len(pushes) - 1]
        q, k0 = q1, k0 + move + hold
    segs.append(_min_jerk(q, home, cfg.move_time, dt))
    tag.append(-1)
    labels = np.concatenate([np.full(len(sg), l) for sg, l in zip(segs, tag)])
    return pushes, np.concatenate(segs), labels


def _push_force(p: dict, k: int, dt: float, ramp: float) -> float:
    if not p["k0"] <= k <= p["k1"]:
        return 0.0
    r = max(ramp / dt, 1.0)
    s = min((k - p["k0"]) / r, (p["k1"] - k) / r, 1.0)
    return p["mag"] * (3 * s ** 2 - 2 * s ** 3)


def run_probe_episode(spec: RobotSpec, cfg: ProbeConfig, seed: int, surfaces=None) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    dyn = NominalDynamics(spec)
    surfaces = surfaces or build_surfaces(dyn.model, dyn.data, dyn.idx, seed=0)
    n_sub = max(1, int(round(1.0 / (cfg.proprio_hz * cfg.timestep))))
    dt = n_sub * cfg.timestep

    if cfg.scenario == "push":
        targets = []
        pushes, q_des, phase = _plan_push(spec, cfg, rng, dyn, surfaces, dt)
    else:
        targets, pushes = _plan_press(spec, cfg, rng, dyn, surfaces), []
    mspec, model = build_scene(spec, [x["obstacle"] for x in targets], cfg.cameras, cfg.floor, cfg.timestep)
    data = mujoco.MjData(model)
    idx = RobotIndex(model, spec)
    home = idx.home_q()
    if targets:
        q_des, phase = joint_trajectory(home, targets, cfg, dt)

    dr = apply_dr(model, idx, cfg.dr, rng)
    fx = cfg.realism
    sensors = ServoSensors(idx, dr["kt_true"], rng, dr["noise_scale"], realism=fx, dt=dt)
    if fx.gripper_force_limit > 0:
        # every slide-joint actuator is a gripper rack drive (one per parallel-jaw gripper)
        for a, _ in idx.actuators:
            if model.jnt_type[model.actuator_trnid[a, 0]] == mujoco.mjtJoint.mjJNT_SLIDE:
                model.actuator_forcelimited[a] = 1
                model.actuator_forcerange[a] = [-fx.gripper_force_limit, fx.gripper_force_limit]
    fric0 = model.dof_frictionloss[idx.dofs].copy()

    ctrl = np.empty((len(q_des), len(idx.actuators)))
    kp = np.array([model.actuator_gainprm[a, 0] for a, _ in idx.actuators])
    jj = np.array([j for _, j in idx.actuators])
    for k, qk in enumerate(q_des):
        # a stiff servo holds its setpoint under gravity; Menagerie gains are soft, so add g(q)/kp
        dyn.update(qk, np.zeros(dyn.n))
        ctrl[k] = qk[jj] + (dyn.bias[jj] / kp if cfg.gravity_ff else 0.0)

    mujoco.mj_resetData(model, data)
    idx.set_state(data, home, np.zeros(idx.n))
    mujoco.mj_forward(model, data)
    groups = list(surfaces)
    renderer = mujoco.Renderer(model, cfg.cameras[0].height, cfg.cameras[0].width) if (cfg.render and cfg.cameras) else None
    cam_every = max(1, int(round(1.0 / (cfg.camera_hz * dt))))

    log = {k: [] for k in ["q", "qd", "current", "tau_motor", "tau_ext", "tau_ext_groups", "q_des", "phase", "qpos"]}
    gt = {g: {k: [] for k in ["active", "pos", "pos_body", "body", "force", "normal", "n"]} for g in groups}
    body_pose = {g: {"xpos": [], "xmat": []} for g in groups}
    cams = {c.name: {"rgb": [], "step": [], "K": None, "T_cam_world": []} for c in (cfg.cameras if renderer else [])}

    def applied(k):
        """External pushes at control step k as ContactGT, at the touched point's current world pose."""
        out = []
        for p in pushes:
            f = _push_force(p, k, dt, cfg.push_ramp)
            if f > 0:
                R, o = data.xmat[p["body"]].reshape(3, 3), data.xpos[p["body"]]
                out.append(ContactGT(idx.body_to_group.get(p["body"]), p["body"], R @ p["p_body"] + o,
                                     R @ p["n_body"], f * (R @ p["dir_body"]), np.zeros(3)))
        return out

    for k in range(len(q_des)):
        data.ctrl[[a for a, _ in idx.actuators]] = ctrl[k]
        if pushes:
            data.xfrc_applied[:] = 0
            for c in applied(k):
                data.xfrc_applied[c.body, :3] += c.force
                data.xfrc_applied[c.body, 3:] += np.cross(c.pos - data.xipos[c.body], c.force)
        for _ in range(n_sub):
            if fx.load_friction > 0 or fx.friction_temp_per_min > 0:
                f = fric0 * (1 + fx.load_friction * np.abs(data.qfrc_actuator[idx.dofs]))
                model.dof_frictionloss[idx.dofs] = f * (1 + fx.friction_temp_per_min * data.time / 60.0)
            mujoco.mj_step(model, data)
        q, qd, i, tau_m = sensors.read(model, data)
        contacts = robot_contacts(model, data, idx) + (applied(k) if pushes else [])
        agg = aggregate_by_group(contacts, groups, data, idx)
        for name, v in [("q", q), ("qd", qd), ("current", i), ("tau_motor", tau_m), ("q_des", q_des[k]),
                        ("phase", phase[k]), ("qpos", data.qpos.copy()),
                        ("tau_ext", external_torque(model, data, idx, contacts)),
                        ("tau_ext_groups", external_torque(model, data, idx, contacts, groups_only=True))]:
            log[name].append(v)
        for g in groups:
            for kk in gt[g]:
                gt[g][kk].append(agg[g][kk])
            b0 = idx.group_bodies[g][0]
            body_pose[g]["xpos"].append(data.xpos[b0].copy())
            body_pose[g]["xmat"].append(data.xmat[b0].reshape(3, 3).copy())
        if renderer and k % cam_every == 0:
            from svc.render.camera import mujoco_camera
            for c in cfg.cameras:
                renderer.update_scene(data, camera=c.name)
                cam = mujoco_camera(model, data, c.name, c.width, c.height)
                cams[c.name]["rgb"].append(renderer.render().copy())
                cams[c.name]["step"].append(k)
                cams[c.name]["K"] = cam.K
                cams[c.name]["T_cam_world"].append(cam.T_cam_world)

    arrays = {k: np.array(v) for k, v in log.items()}
    arrays["gt"] = {g: {k: np.array(v) for k, v in d.items()} for g, d in gt.items()}
    arrays["ee"] = {g: {k: np.array(v) for k, v in d.items()} for g, d in body_pose.items()}
    arrays["cameras"] = {n: {k: np.array(v) for k, v in d.items()} for n, d in cams.items() if d["rgb"]}
    attrs = dict(robot=spec.name, seed=seed, dt=dt, n_sub=n_sub, groups=groups,
                 reduced_joints=spec.reduced_joints, dr=dr, scene_xml=mspec.to_xml(),
                 cfg={k: v for k, v in asdict(cfg).items() if k not in ("cameras",)},
                 cameras=[asdict(c) for c in cfg.cameras],
                 targets=[{k: (v if not isinstance(v, Obstacle) else asdict(v)) for k, v in t.items()} for t in targets],
                 pushes=pushes)
    return arrays, attrs
