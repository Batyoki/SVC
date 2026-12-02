"""Arm + LEAP hand robots, composed from the Menagerie models with MjSpec. A robot config names a builder
(configs/robot/ur5e_leap.yaml: `mjcf: compose:ur5e_leap`) and svc.robots.spec.load_mjspec calls it, so the rest of the
pipeline treats the composite like any Menagerie robot.

    python -m svc.robots.compose          # build both, print mass and joint counts

Both arms carry, besides the hand, a wrist camera (RealSense D405 class: 60 g) on a 3D-printed mount plate (40 g).
Neither has a force/torque sensor: the arm's joint currents and the hand's 16 Dynamixel currents are the only force
signals. The hand is mounted palm-out on the tool flange (palm normal = tool axis); svc/sim/pick_place.py grasps
from the side with it (power grasp: object against the palm, fingers wrapped around it, thumb opposite).

  ur5e_leap    UR5e (5 kg payload, joint currents; Menagerie actuator limits 150/28 N m) + LEAP hand
  vx300s_leap  ViperX 300 s with the gripper removed (rated payload 750 g; the hand, camera and plate weigh ~0.85 kg,
               above that rating) + LEAP hand. Joint torque limits are set to the Dynamixel stall torques, so the sim
               shows what the real motors could hold.
"""

from __future__ import annotations

import warnings

import mujoco
import numpy as np

from svc.utils.paths import MENAGERIE_DIR

HAND_MJCF = MENAGERIE_DIR / "leap_hand" / "right_hand.xml"
CAM_MASS, PLATE_MASS = 0.06, 0.04
# Dynamixel stall torque at 12 V [N m]: XM540-W270 10.6, two in tandem on shoulder and elbow; XM430-W350 4.1.
VX_STALL = {"waist": 10.6, "shoulder": 21.2, "elbow": 21.2, "forearm_roll": 10.6, "wrist_angle": 10.6,
            "wrist_rotate": 4.1}
LEAP_STALL = 0.93          # XC330-M288 at 12 V
TIP_FRICTION = 1.0         # rubber-covered fingertips (assumption; the Menagerie model's bare tips have 0.5)
IMPRATIO, NOSLIP = 100.0, 4
TIP_TORSION = 0.005        # torsional friction [m] ~ (2/3) mu x patch radius of a ~7 mm soft pad
# Power grasp synergy: from a pre-shape (thumb swung under the palm, fingers PRESHAPE of the way) toward a fist
# tighter than any object used, so the fingers stop on the object while still commanded to close and the remaining
# position error squeezes it (capped by the servo stall torque). Fingers curl in the palm's x-z plane.
PRESHAPE = 0.15
HAND_CLOSED = dict(if_mcp=1.6, if_pip=1.5, if_dip=1.2, mf_mcp=1.6, mf_pip=1.5, mf_dip=1.2, rf_mcp=1.6, rf_pip=1.5,
                   rf_dip=1.2, th_cmc=1.5, th_axl=0.6, th_mcp=1.0, th_ipl=1.0)
# palm-frame point on the palm face (z = -0.035) in line with the middle-finger column (y = -0.022), between thumb
# and fingers (x = 0): an object's axis sits radius + gap in front of it. The "pinch" site (grasp centre, the point
# the software F/T reports about) sits 3 cm in front of it.
POWER_POINT = (0.0, -0.022, -0.035)
# wrist camera in the tool frame (z = approach): beside the palm on the side away from the fingers (the palm covers
# tool y -0.02..0.10), 2 cm forward of the flange, looking at the grasp point
CAM_OFFSET, CAM_LOOK = [0.0, -0.065, 0.02], [0.0, 0.02, 0.15]


def _quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q


def _mul(a, b) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, np.asarray(a, float), np.asarray(b, float))
    return q


def hand_pose(names: list[str], s: float, close: float = 1.0) -> dict[str, float]:
    """Joint targets along the closing synergy: s = 0 pre-shape, s = 1 HAND_CLOSED (x close)."""
    q = {k: close * v * (PRESHAPE + (1 - PRESHAPE) * s) for k, v in HAND_CLOSED.items()}
    q["th_cmc"], q["th_axl"] = HAND_CLOSED["th_cmc"], HAND_CLOSED["th_axl"]
    return {k: v for k, v in q.items() if k in names}


def _palm_back() -> float:
    """Height of the palm's back above the palm frame origin (the mount plate goes there)."""
    hs = mujoco.MjSpec.from_file(str(HAND_MJCF))
    palm = hs.body("palm")
    palm.pos, palm.quat = [0, 0, 0], [1, 0, 0, 0]
    m = hs.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    pid = m.body("palm").id
    return float(max(d.geom_xpos[g][2] + m.geom_rbound[g] for g in range(m.ngeom)
                     if m.geom_bodyid[g] == pid and (m.geom_contype[g] or m.geom_conaffinity[g])))


def _attach_hand(parent: mujoco.MjsBody, pos, quat_tool: np.ndarray, stall: float = LEAP_STALL) -> mujoco.MjSpec:
    """Attach the LEAP hand to `parent` at a tool frame (pos, quat_tool; tool z = approach direction)."""
    quat_tool = np.asarray(quat_tool, float) / np.linalg.norm(quat_tool)   # MJCF quats need not be unit
    hs = mujoco.MjSpec.from_file(str(HAND_MJCF))
    palm = hs.body("palm")
    palm.pos, palm.quat = [0, 0, 0], [1, 0, 0, 0]
    back = _palm_back()
    palm.add_site(name="pinch", pos=(np.asarray(POWER_POINT) - [0, 0, 0.03]).tolist(), size=[0.005, 0, 0], rgba=[0.6, 0.3, 0.3, 1], group=5)
    for a in hs.actuators:
        a.forcelimited, a.forcerange = mujoco.mjtLimited.mjLIMITED_TRUE, [-stall, stall]
    for gm in hs.geoms:                   # rubber fingertip covers (common on LEAP hands): friction 1.0, not 0.5, and
        if gm.meshname in ("tip", "thumb_tip"):   # a contact patch that resists twisting (torsional friction,
            gm.friction = [TIP_FRICTION, TIP_TORSION, 0.0001]  # condim 4); point contacts let a pinched object
            gm.condim = 4                                       # pivot about the thumb-finger line and fall out
    # palm frame in the tool frame: palm back on the plate, palm normal (-z_palm) along the tool z, fingers along x
    q_palm = _mul(quat_tool, [0.0, 1.0, 0.0, 0.0])
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, quat_tool)
    off = np.asarray(pos, float) + R.reshape(3, 3) @ np.array([0.0, 0.0, 0.006 + back])
    frame = parent.add_frame(pos=off.tolist(), quat=q_palm.tolist())
    for mat in hs.materials:              # avoid clashes with the arm's material names ("black", ...)
        old, mat.name = mat.name, "leap_" + mat.name
        for g in hs.geoms:
            if g.material == old:
                g.material = mat.name
    with warnings.catch_warnings():       # option conflicts (impratio, cone): set on the composite below
        warnings.simplefilter("ignore")
        frame.attach_body(palm, "", "")
    return hs


def _grasp_options(s: mujoco.MjSpec) -> None:
    """Elliptic friction cones and impratio 100 (as in the Menagerie LEAP model) plus a few no-slip iterations: without
    them static friction in MuJoCo creeps, and a held object slowly rotates out of a fingertip grasp."""
    s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    s.option.impratio = IMPRATIO
    s.option.noslip_iterations = NOSLIP


def _plate_and_camera(parent: mujoco.MjsBody, pos, quat_tool, cam_offset, cam_look) -> None:
    """Mount plate (on the flange) and the wrist camera body with a MuJoCo camera 'wrist' looking at the grasp."""
    quat_tool = np.asarray(quat_tool, float) / np.linalg.norm(quat_tool)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, quat_tool)
    R = R.reshape(3, 3)
    parent.add_geom(name="mount_plate", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.045, 0.003, 0],
                    pos=(np.asarray(pos) + R @ [0, 0, 0.003]).tolist(), quat=list(quat_tool), mass=PLATE_MASS,
                    rgba=[0.15, 0.15, 0.17, 1])
    cpos = np.asarray(pos) + R @ np.asarray(cam_offset)
    cam = parent.add_body(name="wrist_cam_body", pos=cpos.tolist())
    cam.add_geom(name="wrist_cam_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.021, 0.0125, 0.0115], mass=CAM_MASS,
                 rgba=[0.2, 0.2, 0.22, 1], quat=list(quat_tool))
    look = np.asarray(pos) + R @ np.asarray(cam_look)
    z = cpos - look                       # MuJoCo cameras look along -z
    z /= np.linalg.norm(z)
    x = np.cross(R @ [1.0, 0.0, 0.0], z)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(R @ [0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    cam.add_camera(name="wrist", quat=_quat(np.stack([x, np.cross(z, x), z], 1)).tolist(), fovy=87.0)


def ur5e_leap() -> mujoco.MjSpec:
    s = mujoco.MjSpec.from_file(str(MENAGERIE_DIR / "universal_robots_ur5e" / "ur5e.xml"))
    w3 = s.body("wrist_3_link")
    site = [x for x in s.sites if x.name == "attachment_site"][0]
    _plate_and_camera(w3, site.pos, site.quat, CAM_OFFSET, CAM_LOOK)
    _attach_hand(w3, site.pos, np.asarray(site.quat))
    _grasp_options(s)
    for k in list(s.keys):                # arm-only keyframes no longer match the joint count
        s.delete(k)
    s.modelname = "ur5e_leap"
    return s


def vx300s_leap() -> mujoco.MjSpec:
    s = mujoco.MjSpec.from_file(str(MENAGERIE_DIR / "trossen_vx300s" / "vx300s.xml"))
    for k in list(s.keys):
        s.delete(k)
    for e in list(s.equalities):
        s.delete(e)
    for a in list(s.actuators):
        if a.name == "gripper":
            s.delete(a)
    for b in ("left_finger_link", "right_finger_link", "gripper_prop_link"):
        s.delete(s.body(b))
    gl = s.body("gripper_link")
    for g in list(gl.geoms):             # gripper housing and bar: replaced by the plate
        s.delete(g)
    for st in list(gl.sites):
        s.delete(st)
    gl.add_geom(name="wrist_adapter", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.012, 0.03, 0.03], pos=[0.0, 0, 0],
                rgba=[0.15, 0.15, 0.17, 1], mass=0.0)
    for a in s.actuators:                 # Dynamixel stall torques instead of Menagerie's large limits
        name = a.target
        if name in VX_STALL:
            a.forcerange = [-VX_STALL[name], VX_STALL[name]]
    q_tool = np.array([0.7071068, 0.0, 0.7071068, 0.0])      # tool z = gripper_link +x
    _plate_and_camera(gl, [0.012, 0, 0], q_tool, CAM_OFFSET, CAM_LOOK)
    _attach_hand(gl, [0.012, 0, 0], q_tool)
    _grasp_options(s)
    for k in list(s.keys):                # arm-only keyframes no longer match the joint count
        s.delete(k)
    s.modelname = "vx300s_leap"
    return s


BUILDERS = {"ur5e_leap": ur5e_leap, "vx300s_leap": vx300s_leap}


if __name__ == "__main__":
    for n, build in BUILDERS.items():
        m = build().compile()
        hand = m.body("palm").id
        print(n, f"nq={m.nq} nu={m.nu} total {m.body_subtreemass[1]:.3f} kg, hand+camera+plate "
                 f"{m.body_subtreemass[hand] + CAM_MASS + PLATE_MASS:.3f} kg")
