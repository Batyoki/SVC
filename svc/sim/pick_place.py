"""Scripted pick-and-place: one free object per episode, top-down grasp, lift, carry, place. Works for the ViperX
300 s with its parallel gripper and for arms carrying a LEAP hand (configs/robot/{ur5e,vx300s}_leap.yaml): for a hand
"open/close" are a pre-shape and a closing pose of all 16 joints, and the grasp frame is the palm's.

The robot, servo sensors, domain randomisation and ground truth are the probe pipeline's (svc/sim/probe.py), so
the estimator sees exactly the signals it was tuned on; only the motion and the scene differ. On top of the
contact estimate this gives the software force/torque readout: the estimated external joint torque mapped
through the arm Jacobian to a wrench at the pinch point (gripper centre), compared with the true wrench there.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import mujoco
import numpy as np

from svc.estimator.dynamics import NominalDynamics
from svc.robots.spec import RobotIndex, RobotSpec
from svc.robots.surface import build_surfaces
from svc.sim.current import RealismConfig, ServoSensors
from svc.sim.domain_rand import DRConfig, apply_dr
from svc.sim.ground_truth import aggregate_by_group, external_torque, robot_contacts
from svc.sim.probe import _min_jerk
from svc.sim.scenes import CameraSpec, Obstacle, build_scene

G = 9.81


@dataclass
class PickObject:
    label: str
    shape: str              # box | sphere | cylinder (upright)
    size: list[float]       # MuJoCo half-sizes (cylinder: radius, half-height)
    mass: float             # [kg]
    friction: float = 1.0
    rgba: list[float] = field(default_factory=lambda: [0.85, 0.45, 0.2, 1.0])
    hand_close: float = 0.6     # LEAP power grasp: closing command on the synergy (narrow objects need more)

    @property
    def half_height(self) -> float:
        return self.size[0] if self.shape == "sphere" else self.size[-1] if self.shape == "cylinder" else self.size[2]


# Everyday objects spanning 30-500 g and three shapes (ViperX 300 s rated payload: 750 g).
OBJECTS = {
    "foam_cube": PickObject("foam cube", "box", [0.02, 0.02, 0.02], 0.03, 1.0, [0.98, 0.85, 0.30, 1]),
    "tennis_ball": PickObject("tennis ball", "sphere", [0.032], 0.058, 1.0, [0.80, 0.92, 0.25, 1]),
    "wood_block": PickObject("wooden block", "box", [0.022, 0.03, 0.03], 0.15, 0.9, [0.72, 0.52, 0.32, 1]),
    "soda_can": PickObject("full soda can", "cylinder", [0.029, 0.055], 0.35, 1.0, [0.85, 0.12, 0.15, 1], 0.7),
    "steel_weight": PickObject("metal weight", "cylinder", [0.027, 0.034], 0.50, 1.0, [0.62, 0.65, 0.70, 1]),
}
# Taller objects for the LEAP hand's side power grasp (its finger columns span ~10 cm; 6 cm objects are too short).
HAND_OBJECTS = {
    "foam_box": PickObject("foam box", "box", [0.03, 0.03, 0.06], 0.04, 1.0, [0.98, 0.85, 0.30, 1], 0.5),
    "tea_box": PickObject("tea box", "box", [0.025, 0.035, 0.065], 0.12, 0.8, [0.20, 0.55, 0.35, 1], 0.55),
    "wood_cylinder": PickObject("wooden cylinder", "cylinder", [0.03, 0.06], 0.25, 0.9, [0.72, 0.52, 0.32, 1], 0.7),
    "soda_can": OBJECTS["soda_can"],
    "water_bottle": PickObject("water bottle (500 ml)", "cylinder", [0.033, 0.1], 0.55, 0.8, [0.55, 0.75, 0.95, 1],
                               0.6),
}
OBJECTS.update({k: v for k, v in HAND_OBJECTS.items() if k not in OBJECTS})


@dataclass
class PickPlaceConfig:
    obj: str = "wood_block"
    pick_xy: tuple[float, float] = (0.36, -0.14)
    place_xy: tuple[float, float] = (0.36, 0.16)
    xy_jitter: float = 0.01          # object position noise [m]
    approach_h: float = 0.14         # pre-grasp height above the grasp point [m]; = lift_h, so the empty arm is
                                     # tared in the carry configuration (same reach and height; only the waist differs)
    lift_h: float = 0.14             # carry height above the grasp point [m]
    pinch_min_z: float = 0.042       # finger tips reach ~36 mm below the pinch site: keep them off the floor
    pinch_below_top: float = 0.032   # grasp this far below the object top (keeps the palm off tall objects)
    gripper_open: float = 0.057
    gripper_close: float = 0.021     # commanded past the object: squeeze = kp * (contact gap - this)
    tray_h: float = 0.012            # place on a thin tray (visual target; a real support)
    stand_h: float = 0.0             # pick spot and tray on stands this high (arm + hand: side grasps need the
                                     # grasp point >= 0.16-0.2 m above the floor, or wrist and fingers hit it)
    t_free: float = 0.8
    t_move: float = 1.6
    t_descend: float = 1.0
    t_close: float = 0.7
    t_settle: float = 0.4
    t_lift: float = 1.0
    t_carry: float = 1.8
    t_weigh: float = 2.0             # tare (empty, above the object) and weighing (object held, above the tray):
    weigh_period: float = 1.0        # slow vertical dither of weigh_amp, whole periods, so Coulomb friction (which
    weigh_amp: float = 0.03          # holds an unknown share of a static load) and inertia average out [s, m]
    t_lower: float = 1.0
    t_open: float = 0.6
    t_retreat: float = 0.8
    hand_min_z: float = 0.065        # hand: lowest grasp height (the lowest finger column is ~5 cm below it)
    hand_palm_gap: float = 0.004     # hand: object surface this far in front of the palm at the grasp [m]
    hand_back: float = 0.12          # hand: approach / retreat back-off along the reach direction [m]
    hand_s_close: float | None = None  # hand: closing command on the synergy (0 pre-shape, 1 HAND_CLOSED; None: the
                                       # object's hand_close); the fingers stop on the object, the remaining position
                                       # error sets the squeeze
    proprio_hz: float = 200.0
    timestep: float = 0.002
    dr: DRConfig = field(default_factory=DRConfig)
    realism: RealismConfig = field(default_factory=RealismConfig)


# per-robot scene defaults (configs/robot/<name>.yaml); reachability of the side grasp checked by IK + collisions
ROBOT_DEFAULTS = {
    "vx300s": {},
    "vx300s_leap": dict(stand_h=0.10),
    "ur5e_leap": dict(pick_xy=(0.55, -0.15), place_xy=(0.55, 0.2), stand_h=0.14),
}


def config_for(robot: str, obj: str, **kw) -> "PickPlaceConfig":
    return PickPlaceConfig(obj=obj, **{**ROBOT_DEFAULTS.get(robot, {}), **kw})


PHASES = ["free", "move", "tare", "descend", "close", "settle", "lift", "carry", "weigh", "lower", "open", "retreat",
          "home"]


def scene_objects(cfg: PickPlaceConfig, rng) -> tuple[list[Obstacle], np.ndarray]:
    o = OBJECTS[cfg.obj]
    xy = np.asarray(cfg.pick_xy) + rng.uniform(-cfg.xy_jitter, cfg.xy_jitter, 2)
    h = cfg.stand_h
    obj = Obstacle(o.shape, list(o.size), [xy[0], xy[1], h + o.half_height + 1e-4], free=True, mass=o.mass,
                   friction=o.friction, rgba=list(o.rgba))
    tray = Obstacle("box", [0.06, 0.06, cfg.tray_h / 2], [*cfg.place_xy, h + cfg.tray_h / 2], rgba=[0.25, 0.55, 0.85, 1],
                    friction=1.0)
    out = [obj, tray]                  # obstacle_0 = object, obstacle_1 = tray (renderers rely on this order)
    if h > 0:                          # stands ("shelves") under the pick spot and the tray
        out += [Obstacle("box", [0.045, 0.045, h / 2], [*p, h / 2], rgba=[0.55, 0.53, 0.50, 1], friction=1.0)
                for p in (cfg.pick_xy, cfg.place_xy)]
    return out, xy


def _down_frame(xy) -> np.ndarray:
    """Top-down gripper grasp: gripper x (approach) points down, jaws close tangentially to the reach direction."""
    phi = np.arctan2(xy[1], xy[0])
    t = np.array([-np.sin(phi), np.cos(phi), 0.0])
    x = np.array([0.0, 0.0, -1.0])
    return np.stack([x, t, np.cross(x, t)], axis=1)


def _side_frame(xy) -> np.ndarray:
    """Hand side grasp (palm frame): the palm faces the object along the reach direction (palm normal -z = radial),
    fingers point tangentially and curl around the object horizontally, finger columns stacked vertically."""
    phi = np.arctan2(xy[1], xy[0])
    t = np.array([-np.sin(phi), np.cos(phi), 0.0])
    z = -np.array([np.cos(phi), np.sin(phi), 0.0])
    return np.stack([t, np.cross(z, t), z], axis=1)


def is_hand(spec: RobotSpec) -> bool:
    return "thumb" in spec.groups


def grip_targets(spec: RobotSpec, cfg: PickPlaceConfig, n: int) -> tuple[dict, dict]:
    """{reduced joint index: value} for the open and the closed grip."""
    if not is_hand(spec):
        return {n - 1: cfg.gripper_open}, {n - 1: cfg.gripper_close}   # gripper (left_finger): last reduced joint
    from svc.robots.compose import hand_pose
    red = spec.reduced_joints
    pre = {red.index(j): v for j, v in hand_pose(red, 0.0).items()}
    sc = cfg.hand_s_close if cfg.hand_s_close is not None else OBJECTS[cfg.obj].hand_close
    closed = {red.index(j): v for j, v in hand_pose(red, sc).items()}
    return pre, closed


def grasp_width(o: PickObject) -> float:
    """Object depth along the hand's reach direction (palm normal, ~world x at the pick position)."""
    return 2 * o.size[0]


def ik_pose(model, data, idx: RobotIndex, site: int, target, R_des, q0, iters=200, lam=1e-3) -> tuple[np.ndarray, float]:
    """Damped least squares on the 6 arm joints for the pinch site's position and orientation."""
    arm = np.arange(6)
    q = q0.copy()
    lo, hi = model.jnt_range[idx.jids[arm], 0], model.jnt_range[idx.jids[arm], 1]
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    qd, qe = np.zeros(4), np.zeros(4)
    for _ in range(iters):
        idx.set_state(data, q)
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        ep = target - data.site_xpos[site]
        mujoco.mju_mat2Quat(qd, R_des.ravel())
        mujoco.mju_mat2Quat(qe, data.site_xmat[site])
        er = np.zeros(3)
        mujoco.mju_subQuat(er, qd, qe)
        er = data.site_xmat[site].reshape(3, 3) @ er        # body-frame rotation vector -> world
        err = np.concatenate([ep, 0.3 * er])
        if np.linalg.norm(ep) < 2e-4 and np.linalg.norm(er) < 2e-3:
            break
        mujoco.mj_jacSite(model, data, jp, jr, site)
        J = np.vstack([jp, 0.3 * jr])[:, idx.dofs[arm]]
        q[arm] = np.clip(q[arm] + J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), err), lo, hi)
    return q, float(np.linalg.norm(ep))


def g(q, w: dict) -> np.ndarray:
    """q with the grip joints set (w: reduced index -> value, from grip_targets)."""
    q = q.copy()
    for j, v in w.items():
        q[j] = v
    return q


def plan(cfg: PickPlaceConfig, model, data, idx: RobotIndex, obj_xy, dt) -> tuple[np.ndarray, np.ndarray, dict]:
    """Joint-space waypoints by IK, min-jerk between them. Returns q_des (T, n), phase index (T,), info."""
    o = OBJECTS[cfg.obj]
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pinch")
    top = 2 * o.half_height
    home = idx.home_q()
    hand = is_hand(idx.spec)
    op, cl = grip_targets(idx.spec, cfg, idx.n)
    radial = lambda xy: np.array([*np.asarray(xy) / np.linalg.norm(xy), 0.0])
    if not hand:                    # gripper: top-down, the pinch site at the grasp point
        z_grasp = cfg.stand_h + max(cfg.pinch_min_z, top - cfg.pinch_below_top)
        frame, off, back, rise = _down_frame, (lambda xy: np.zeros(3)), 0.0, cfg.approach_h
    else:                           # hand: side power grasp, object pulled against the palm, fingers wrap around it
        from svc.robots.compose import POWER_POINT
        z_grasp = cfg.stand_h + float(np.clip(max(cfg.hand_min_z, o.half_height), None, top - 0.02))
        p_obj = np.asarray(POWER_POINT) - np.array([0.0, 0.0, grasp_width(o) / 2 + cfg.hand_palm_gap])
        d_local = model.site_pos[site] - p_obj               # site and object axis, palm frame
        frame, back, rise = _side_frame, cfg.hand_back, cfg.approach_h
        flip = np.diag([-1.0, -1.0, 1.0])                    # the same grasp turned 180 deg about the palm normal:
        pre = lambda f: np.array([*obj_xy, z_grasp + rise]) - back * radial(obj_xy) + f(obj_xy) @ d_local
        qa = ik_pose(model, data, idx, site, pre(_side_frame), _side_frame(obj_xy), g(home, op))[0]
        fb = lambda xy: _side_frame(xy) @ flip                # take the one needing less arm motion from home
        qb = ik_pose(model, data, idx, site, pre(fb), fb(obj_xy), g(home, op))[0]
        if np.abs(qb[:6] - home[:6]).sum() < np.abs(qa[:6] - home[:6]).sum():
            frame = fb
        off = lambda xy: frame(xy) @ d_local
    z_place = z_grasp + cfg.tray_h + 0.004
    wp, err = {}, {}
    q = home.copy()
    # hand: approach and retreat back off along the reach direction (and up), so the tare is taken in the same
    # orientation and height as the carry, as for the gripper
    for name, xy, z, bk in [("pre", obj_xy, z_grasp + rise, back), ("pre_up", obj_xy, z_grasp + rise + cfg.weigh_amp, back),
                            ("grasp", obj_xy, z_grasp, 0.0),
                            ("lift", obj_xy, z_grasp + cfg.lift_h, 0.0), ("carry", cfg.place_xy, z_place + cfg.lift_h, 0.0),
                            ("carry_up", cfg.place_xy, z_place + cfg.lift_h + cfg.weigh_amp, 0.0),
                            ("place", cfg.place_xy, z_place, 0.0), ("retreat", cfg.place_xy, z_place + rise, back)]:
        q, e = ik_pose(model, data, idx, site, np.array([*xy, z]) - bk * radial(xy) + off(xy), frame(xy), g(q, op))
        wp[name], err[name] = q.copy(), e

    home = g(home, op)

    def dither(q0, q1, T):
        """Raised-cosine excursions q0 -> q1 -> q0, whole periods: zero velocity at both ends."""
        t = np.arange(max(2, int(round(T / dt)))) * dt
        s = 0.5 * (1 - np.cos(2 * np.pi * t / cfg.weigh_period))
        return q0[None] + s[:, None] * (q1 - q0)[None]

    if hand:      # tare the empty hand in the carry pose itself (weighing happens there with the object): the arm's
        segs = [("free", home, home, cfg.t_free), ("move", home, g(wp["carry"], op), cfg.t_move),  # model error
                ("tare", g(wp["carry"], op), g(wp["carry_up"], op), cfg.t_weigh),                 # then cancels
                ("move", g(wp["carry"], op), g(wp["pre"], op), cfg.t_move),
                ("descend", g(wp["pre"], op), g(wp["grasp"], op), cfg.t_descend)]
    else:         # gripper: pre-grasp pose has the carry pose's reach and height (only the waist differs)
        segs = [("free", home, home, cfg.t_free), ("move", home, g(wp["pre"], op), cfg.t_move),
                ("tare", g(wp["pre"], op), g(wp["pre_up"], op), cfg.t_weigh),
                ("descend", g(wp["pre"], op), g(wp["grasp"], op), cfg.t_descend)]
    segs += [
            ("close", g(wp["grasp"], op), g(wp["grasp"], cl), cfg.t_close),
            ("settle", g(wp["grasp"], cl), g(wp["grasp"], cl), cfg.t_settle),
            ("lift", g(wp["grasp"], cl), g(wp["lift"], cl), cfg.t_lift),
            ("carry", g(wp["lift"], cl), g(wp["carry"], cl), cfg.t_carry),
            ("weigh", g(wp["carry"], cl), g(wp["carry_up"], cl), cfg.t_weigh),
            ("lower", g(wp["carry"], cl), g(wp["place"], cl), cfg.t_lower),
            ("open", g(wp["place"], cl), g(wp["place"], op), cfg.t_open),
            ("retreat", g(wp["place"], op), g(wp["retreat"], op), cfg.t_retreat),
            ("home", g(wp["retreat"], op), home, cfg.t_move)]
    q_des = np.concatenate([dither(a, b, T) if p in ("tare", "weigh") else _min_jerk(a, b, T, dt) for p, a, b, T in segs])
    phase = np.concatenate([np.full(max(2, int(round(T / dt))), PHASES.index(p)) for p, _, _, T in segs])
    return q_des, phase, dict(ik_err=err, z_grasp=z_grasp, z_place=z_place)


def pinch_wrench(model, data, site: int, contacts) -> np.ndarray:
    """True external wrench on the robot about the pinch site, world frame: [F (3), M (3)]."""
    p = data.site_xpos[site]
    F, M = np.zeros(3), np.zeros(3)
    for c in contacts:
        F += c.force
        M += np.cross(c.pos - p, c.force) + c.torque
    return np.concatenate([F, M])


def run_pick_place(spec: RobotSpec, cfg: PickPlaceConfig, seed: int, cameras: list[CameraSpec] = ()) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    dyn = NominalDynamics(spec)
    surfaces = build_surfaces(dyn.model, dyn.data, dyn.idx, seed=0)
    groups = list(surfaces)
    n_sub = max(1, int(round(1.0 / (cfg.proprio_hz * cfg.timestep))))
    dt = n_sub * cfg.timestep
    obstacles, obj_xy = scene_objects(cfg, rng)
    mspec, model = build_scene(spec, obstacles, cameras, True, cfg.timestep)
    data = mujoco.MjData(model)
    idx = RobotIndex(model, spec)
    q_des, phase, info = plan(cfg, model, data, idx, obj_xy, dt)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pinch")
    obj_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "obstacle_0")

    dr = apply_dr(model, idx, cfg.dr, rng)
    sensors = ServoSensors(idx, dr["kt_true"], rng, dr["noise_scale"], realism=cfg.realism, dt=dt)
    kp = np.array([model.actuator_gainprm[a, 0] for a, _ in idx.actuators])
    jj = np.array([j for _, j in idx.actuators])
    ctrl = np.empty((len(q_des), len(idx.actuators)))
    for k, qk in enumerate(q_des):      # stiff-servo gravity feed-forward of the nominal (object-free) arm
        dyn.update(qk, np.zeros(dyn.n))
        ctrl[k] = qk[jj] + dyn.bias[jj] / kp

    mujoco.mj_resetData(model, data)
    idx.set_state(data, q_des[0], np.zeros(idx.n))
    mujoco.mj_forward(model, data)
    log = {k: [] for k in ["q", "qd", "current", "tau_motor", "tau_ext", "tau_ext_groups", "q_des", "phase", "qpos",
                           "wrench_true", "pinch_pos", "pinch_mat", "obj_pos"]}
    gt = {g: {k: [] for k in ["active", "pos", "pos_body", "body", "force", "normal", "n"]} for g in groups}
    body_pose = {g: {"xpos": [], "xmat": []} for g in groups}
    for k in range(len(q_des)):
        data.ctrl[[a for a, _ in idx.actuators]] = ctrl[k]
        for _ in range(n_sub):
            mujoco.mj_step(model, data)
        q, qd, i, tau_m = sensors.read(model, data)
        contacts = robot_contacts(model, data, idx)
        agg = aggregate_by_group(contacts, groups, data, idx)
        for name, v in [("q", q), ("qd", qd), ("current", i), ("tau_motor", tau_m), ("q_des", q_des[k]),
                        ("phase", phase[k]), ("qpos", data.qpos.copy()),
                        ("tau_ext", external_torque(model, data, idx, contacts)),
                        ("tau_ext_groups", external_torque(model, data, idx, contacts, groups_only=True)),
                        ("wrench_true", pinch_wrench(model, data, site, contacts)),
                        ("pinch_pos", data.site_xpos[site].copy()), ("pinch_mat", data.site_xmat[site].reshape(3, 3).copy()),
                        ("obj_pos", data.xpos[obj_body].copy())]:
            log[name].append(v)
        for g in groups:
            for kk in gt[g]:
                gt[g][kk].append(agg[g][kk])
            b0 = idx.group_bodies[g][0]
            body_pose[g]["xpos"].append(data.xpos[b0].copy())
            body_pose[g]["xmat"].append(data.xmat[b0].reshape(3, 3).copy())
    arrays = {k: np.array(v) for k, v in log.items()}
    arrays["gt"] = {g: {k: np.array(v) for k, v in d.items()} for g, d in gt.items()}
    arrays["ee"] = {g: {k: np.array(v) for k, v in d.items()} for g, d in body_pose.items()}
    o = arrays["obj_pos"]
    rest_z = cfg.stand_h + cfg.tray_h + OBJECTS[cfg.obj].half_height     # standing on the tray
    placed = bool(np.linalg.norm(o[-1, :2] - np.asarray(cfg.place_xy)) < 0.05 and abs(o[-1, 2] - rest_z) < 0.02)
    attrs = dict(robot=spec.name, seed=seed, dt=dt, n_sub=n_sub, groups=groups, reduced_joints=spec.reduced_joints,
                 dr=dr, scene_xml=mspec.to_xml(), task="pick_place", obj=cfg.obj, obj_label=OBJECTS[cfg.obj].label,
                 obj_mass=OBJECTS[cfg.obj].mass, phases=PHASES, placed=placed,
                 lifted_max_z=float(o[:, 2].max()), plan=info,
                 cfg={k: v for k, v in asdict(cfg).items()},
                 targets=[dict(obstacle=asdict(x)) for x in obstacles], cameras=[asdict(c) for c in cameras])
    return arrays, attrs
