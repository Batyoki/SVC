"""RL pick-and-place where force matters, to test whether a policy can use force sensed from motor current in place
of a wrist F/T sensor and tactile skin (the "expensive sensor setup").

One gymnasium env, three robots (vx300s: ViperX 300 s + parallel gripper; ur5e_leap / vx300s_leap: LEAP hand), and
observation sets that differ only in the force channel:

  blind    proprioception (q, q̇ as the servos report them) + a camera's noisy object pose and tray height estimate
  svc      blind + force features from motor current: software F/T wrench at the grasp point (momentum-observer
           residual through the arm Jacobian, tared in the carry pose) and grip force (gripper: jaw; hand: per
           finger, each finger's own 4 currents through its Jacobian), improved by svc/rl/svc_channel.py: payload
           compensation, pose-dependent bias fit, fast contact onset, grip calibration, confidence
  svc_basic the same without the svc_channel improvements (ablation)
  oracle   blind + the true wrench at the grasp point (an ideal wrist F/T sensor) and true jaw / finger contact
           forces (ideal tactile sensing)
  current  blind + raw motor torque k_t·i of every joint (the naive way to "give RL the current")

svc and oracle have identical layouts, so the same network sees either. The task makes force useful:
  * unknown mass (x0.6-1.6) and friction (0.5-1.0) of the object;
  * fragile objects: the object breaks (episode fails) if the grip force exceeds k x the grip of the gentlest
    scripted grasp that holds it (svc/rl/grip_ref.py, per robot and object), k ~ U(break_factor), unknown to the
    policy; a full squeeze breaks it most of the time;
  * the tray's height is uncertain (±3 cm; the camera reports it with 1.5 cm noise): releasing above the tray
    drops (and breaks) the object, pressing it into the tray is penalised; feeling the touchdown is the reliable way;
  * the policy moves the hand freely (Cartesian position, gripper yaw, grip rate): where and how to grasp is
    learned, not scripted. The grip action is a rate (closing/opening per step), so doing nothing keeps the grip.

Physics, servo current model, domain randomisation and ground truth are the pick-and-place pipeline's
(svc/sim/pick_place.py, svc/sim/current.py, svc/sim/domain_rand.py), so the svc features have the same realism
as the offline results. Control 20 Hz (end-effector targets -> damped-least-squares IK -> joint position servos
with gravity feed-forward); proprioception and the observer run at 200 Hz.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import gymnasium as gym
import mujoco
import numpy as np

from svc.estimator.svc_estimator import SVCEstimator
from svc.rl.rewards import reward_config
from svc.rl.svc_channel import N_EXTRA, SVCPlus, SVCPlusConfig
from svc.robots.spec import RobotIndex, load_robot_spec
from svc.sim.current import RealismConfig, ServoSensors
from svc.sim.domain_rand import DRConfig, apply_dr
from svc.sim.ground_truth import robot_contacts
from svc.sim.pick_place import (G, HAND_OBJECTS, OBJECTS, PHASES, ROBOT_DEFAULTS, _down_frame, _side_frame,
                                is_hand, pinch_wrench)
from svc.sim.scenes import Obstacle, build_scene
from svc.utils.config import estimator_config
from svc.utils.paths import BTP_ROOT

GRIPPER_OBJECTS = ("foam_cube", "tennis_ball", "wood_block", "soda_can", "steel_weight")
FINGERS = ("index", "middle", "ring", "thumb")
FINGER_TIP = {"index": "if_ds", "middle": "mf_ds", "ring": "rf_ds", "thumb": "th_ds"}
FINGER_PREFIX = {"index": "if", "middle": "mf", "ring": "rf", "thumb": "th"}
OBS_SETS = ("blind", "svc", "svc_basic", "oracle", "current")
PARK = np.array([3.0, 3.0])          # unused objects wait here, off the table
FINGER_LAM = 3e-4   # finger force regularisation: a straight finger cannot feel force along itself; λ caps that
                    # direction's noise gain at 1/(2√λ) ≈ 29 N per N m, at ~10% bias on the observable directions


@dataclass
class GraspEnvConfig:
    robot: str = "vx300s"
    obs: str = "svc"
    objects: tuple[str, ...] | None = None     # default: the robot's object set
    ctrl_hz: float = 20.0
    proprio_hz: float = 200.0
    timestep: float = 0.002
    horizon_s: float = 15.0          # the scripted pick-and-place needs ~10 s (200 control steps)
    mass_scale: tuple[float, float] = (0.6, 1.6)
    friction: tuple[float, float] = (0.5, 1.0)
    xy_jitter: float = 0.03
    tray_dz: float = 0.05            # tray top height uncertainty (uniform ±) [m]; with the camera's 3 cm error
                                     # (a thin, low-texture support) larger than drop_limit, so touchdown must be felt
                                     # (matrix v1, ±3 cm / 1.5 cm: blind placed as often as oracle)
    vision_noise: float = 0.005      # camera noise on the object position, per step [m]
    tray_vision_noise: float = 0.03  # camera noise on the tray height, once per episode [m]
    width_jitter: float = 0.0        # object width (grasped dimensions; not the sphere) x U(1 -+ this) per episode,
                                     # unseen (the camera reports the nominal size). Gripper: none (its servo sets
                                     # the same 2-4 N whatever the width)
    width_jitter_hand: float = 0.08  # hand: at the scripted closing, 0.92x width slips out (cylinders, can: 0-8 N)
                                     # and 1.08x grips up to 1.4x harder -- a fixed closing cannot fit every object
    occlude_r: float = 0.07          # the camera loses the object while the hand is this close to it (in-hand
                                     # occlusion) and reports its last view; 0: always visible. Seeing the held
                                     # object every step let blind policies see lift, slip and touchdown without any
                                     # force (matrix v1: blind placed as often as oracle)
    break_factor: tuple[float, float] = (1.5, 3.0)   # breaks above k x the gentle reference grip (grip_ref.py)
    break_factor_hand: tuple[float, float] = (2.0, 4.0)   # hand: carrying alone moves its grip 1.5x off the steady
                                                          # value (position-controlled fingers on a moving object)
    hand_break_floor: float = 15.0   # fallback without a reference: hand k x max(summed minimum, this) [N]
    demo_reset: float = 0.8          # share of episodes handed over part-way along the scripted pick-and-place
                                     # (random point up to the lowering): learning from scratch collapsed to "do
                                     # nothing". The rest are handed over right after the scripted tare (empty hand
                                     # in the carry pose, as in the offline pipeline): the policy then grasps itself.
                                     # Pilot 9 (2026-11-07) tried 0.5: no run learned anything in 2.6 h (0 placed on
                                     # all 4 robots/obs), while each 0.8 twin did (full task 0.2-0.3 placed).
                                     # The grasp is now learnt from the pre-grasp handovers (handover_pre_grasp).
    handover_pre_grasp: float = 0.5  # share of part-way handovers placed before the lift (approach / close), the
                                     # rest from the lift to the lowering (uniform over plan steps put ~80 % after
                                     # the grasp: the carry is the plan's longest part)
    plan_min_rate: float = 0.3       # residual hand: least plan progress per step (1 + a[3] >= this). 0 (until
                                     # 2026-11-08) let the policy stall the plan: pilot 9's UR5e held it before the
                                     # lift. Pilot 10 (0.3): UR5e handed-over eval 0.08 -> 0.21 placed, ViperX+LEAP
                                     # full task 0.46 -> 0.40 (one seed, within noise). Gripper: unused (no plan)
    grace_steps: int = 5             # after a handover, crushing is not checked for this many steps
    train_replay: bool = True        # False: real from-scratch training (2026-11-26) -- no scripted prefix and no
                                     # residual plan, the policy starts at the ready pose and must learn the reach,
                                     # grasp, tare and carry itself. The default keeps every earlier run unchanged.
    scratch_handover: float = 0.0    # from scratch only (train_replay=False), 2026-11-28 reverse curriculum: share of
                                     # training episodes that start from a scripted handover state (mid pick-and-place)
                                     # with the plan then removed, so the policy acts freely from there; annealed to 0
                                     # by train_ppo --anneal. Evaluation episodes (options["obj"]) always start at home.
    demo_bank: int = 48              # handover states kept per env; a demo reset restores one with probability
    demo_reuse: float = 0.75         # demo_reuse instead of replaying (a replay costs as much as an episode, and a
                                     # vectorised env waits for its slowest member)
    drop_limit: float = 0.02         # released this far above its resting height on the tray -> dropped (broken)
    press_limit: float = 2.0         # tray pushing back with more than this x the weight while held: penalised
    step_pos: float = 0.015          # max end-effector move per control step [m]
    step_yaw: float = 0.12           # [rad] (gripper only)
    step_grip: float = 0.08          # max change of the grip command (0 open .. 1 closed) per control step
    step_grip_hand: float = 0.02     # hand: finer -- its grip force is a cliff in the command (~+0.1 past the
                                     # object's closing takes it from a gentle hold to breaking), which 0.08 crossed
                                     # in 1-2 steps, so exploration kept crushing
    squeeze_cost: float = 0.5        # unused: superseded by rewards.RewardConfig.squeeze (same default)
    residual_gripper: bool = False   # gripper: the same residual control on the scripted plan as the hands (a[3] =
                                     # plan progress instead of yaw). Free Cartesian control (False) learned the full
                                     # task for seed 40 only: 0 of 15 block A v2 runs (seeds 0-2), 2026-11-08
    residual_hand: bool = True       # hand: act residually on the scripted arm path (pick_place.plan, planned for the
                                     # nominal tray height) -- action dyaw sets the progress along it (0..2 plan steps
                                     # per step), dx dy dz a bounded offset of the hand from it, grip the grip rate.
                                     # Free-space arm control learned nothing for the hands in four pilots (2-3M
                                     # steps: crushed or lost on carry, no approach), the gripper's did
    residual_max: float = 0.07       # [m] offset bound (covers the tray height uncertainty, tray_dz)
    step_offset: float = 0.004       # [m] max offset change per control step
    svc_plus: SVCPlusConfig = field(default_factory=SVCPlusConfig)
    reward: str = "shaped"           # reward variant (svc/rl/rewards.py); the weights there replace squeeze_cost
    dr: DRConfig = field(default_factory=DRConfig)
    realism: RealismConfig = field(default_factory=RealismConfig)


class GraspEnv(gym.Env):
    metadata = {"render_modes": []}
    OUTCOMES = ("placed", "crushed", "dropped", "lost", "timeout", "unstable")
    SUCCESS = "placed"

    def __init__(self, cfg: GraspEnvConfig | None = None, seed: int = 0, grip_ref: dict | None = None):
        self.cfg = cfg = cfg or GraspEnvConfig()
        assert cfg.obs in OBS_SETS, cfg.obs
        self.spec = load_robot_spec(cfg.robot)
        self.hand = is_hand(self.spec)
        self.objects = tuple(cfg.objects or (HAND_OBJECTS if self.hand else GRIPPER_OBJECTS))
        self.scene_cfg = {**dict(pick_xy=(0.36, -0.14), place_xy=(0.36, 0.16), stand_h=0.0),
                          **ROBOT_DEFAULTS.get(cfg.robot, {})}
        self.rng = np.random.default_rng(seed)
        if grip_ref is None:
            from svc.rl import grip_ref as gr
            grip_ref = gr.load(cfg.robot) if gr.path(cfg.robot).exists() else {}
        self.grip_ref = grip_ref
        self.bank: dict[bool, list[dict]] = {True: [], False: []}   # handover states: demo / right after tare
        self.residual = cfg.residual_hand if self.hand else cfg.residual_gripper
        self.rw = reward_config(cfg.reward)
        self.res_bound = np.full(3, cfg.residual_max)      # residual offset bound per axis [m]
        self.plan_q, self.plan_phase, self.plan_k, self.offset = None, None, 0.0, np.zeros(3)
        self._build()
        n = self.idx.n
        n_force = 6 + (4 if self.hand else 1)
        extra = {"blind": 0, "svc": n_force + N_EXTRA, "svc_basic": n_force, "oracle": n_force, "current": n}[cfg.obs]
        # q, qd, ee pos, ee yaw (cos, sin), grip cmd, object pos est, object - ee, object size, tray target, t,
        # object visible
        self.n_obs = 2 * n + 3 + 2 + 1 + 3 + 3 + 3 + 3 + 1 + 1 + extra
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (self.n_obs,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (5,), np.float32)   # dx dy dz dyaw grip

    # ------------------------------------------------------------------ scene
    def _build(self) -> None:
        c = self.scene_cfg
        h = c["stand_h"]
        obst = [Obstacle("box", [0.06, 0.06, 0.006], [*c["place_xy"], h + 0.006], rgba=[0.25, 0.55, 0.85, 1])]
        if h > 0:
            obst += [Obstacle("box", [0.045, 0.045, h / 2], [*p, h / 2], rgba=[0.55, 0.53, 0.5, 1])
                     for p in (c["pick_xy"], c["place_xy"])]
        obst += self._extra_obstacles()
        self.n_fixed = len(obst)
        for i, k in enumerate(self.objects):          # every object, parked; reset() brings one in
            o = OBJECTS[k]
            obst.append(Obstacle(o.shape, list(o.size), [PARK[0] + 0.3 * i, PARK[1], o.half_height], free=True,
                                 mass=o.mass, friction=o.friction, rgba=list(o.rgba)))
        _, self.model = build_scene(self.spec, obst, [], True, self.cfg.timestep)
        m = self.model
        self.data = mujoco.MjData(m)
        self.idx = RobotIndex(m, self.spec)
        self.site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "pinch")
        self.tray_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obstacle_0")
        self.tray_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obstacle_0_geom")
        self.obj_body = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"obstacle_{self.n_fixed + i}")
                         for i in range(len(self.objects))]
        self.obj_geom = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"obstacle_{self.n_fixed + i}_geom")
                         for i in range(len(self.objects))]
        self.obj_qadr = [m.jnt_qposadr[m.body_jntadr[b]] for b in self.obj_body]
        self.obj_dadr = [m.jnt_dofadr[m.body_jntadr[b]] for b in self.obj_body]
        self.nominal = {k: getattr(m, k).copy() for k in ("dof_damping", "dof_frictionloss", "dof_armature",
                                                          "body_mass", "body_inertia", "geom_friction", "body_pos",
                                                          "geom_size", "geom_rbound")}
        self.n_sub = int(round(1.0 / (self.cfg.proprio_hz * self.cfg.timestep)))       # physics steps per proprio
        self.n_prop = int(round(self.cfg.proprio_hz / self.cfg.ctrl_hz))               # proprio steps per action
        self.dt = self.n_sub * self.cfg.timestep
        self.kp = np.array([m.actuator_gainprm[a, 0] for a, _ in self.idx.actuators])
        self.act_ids = np.array([a for a, _ in self.idx.actuators])
        self.act_j = np.array([j for _, j in self.idx.actuators])
        self.tau_scale = np.ones(self.idx.n)           # raw-current channel: motor torque / actuator limit
        fr = np.abs(m.actuator_forcerange[self.act_ids, 1])
        self.tau_scale[self.act_j] = np.where(fr > 0, fr, 10.0)
        red = self.spec.reduced_joints
        self.arm = np.arange(6)
        if self.hand:
            from svc.robots.compose import hand_pose
            self.grip_cols = np.array([red.index(j) for j in hand_pose(red, 0.0)])
            self.grip_open = np.array(list(hand_pose(red, 0.0).values()))
            self.grip_closed = np.array(list(hand_pose(red, 1.0).values()))
            self.finger_cols = {f: [red.index(j) for j in red if j.startswith(FINGER_PREFIX[f] + "_")] for f in FINGERS}
        else:
            self.grip_cols = np.array([red.index("left_finger")])
            self.grip_open, self.grip_closed = np.array([0.057]), np.array([0.012])
        # estimator pieces: the observer (residual) of the offline SVC estimator, its nominal model
        ecfg = estimator_config(__import__("omegaconf").OmegaConf.load(BTP_ROOT / "configs" / "estimator" /
                                                                        f"{self.cfg.robot}.yaml"),
                                str(BTP_ROOT / "data" / "calib" / f"{self.cfg.robot}.yaml"))
        self.est = SVCEstimator(self.spec, ecfg, self.dt)
        self.dyn = self.est.dyn
        self.dyn_site = mujoco.mj_name2id(self.dyn.model, mujoco.mjtObj.mjOBJ_SITE, "pinch")
        self.dyn_tip = {f: mujoco.mj_name2id(self.dyn.model, mujoco.mjtObj.mjOBJ_BODY, FINGER_TIP[f])
                        for f in FINGERS} if self.hand else {}
        self.svcp = (SVCPlus(self.cfg.svc_plus, self.cfg.robot, self.hand, self.dt, 4 if self.hand else 1)
                     if self.cfg.obs == "svc" else None)

    def _restore(self) -> None:
        for k, v in self.nominal.items():
            getattr(self.model, k)[:] = v

    # ------------------------------------------------------------------ task hooks (subclasses: svc/rl/tasks.py)
    def _extra_obstacles(self) -> list:
        """Fixed scene items after the tray and stands, before the objects."""
        return []

    def _sample_mass(self, o, rng) -> float:
        return o.mass * rng.uniform(*self.cfg.mass_scale)

    def _handover_k(self, after_tare: int, lower: int, after_tare_only: bool, rng, lift: int | None = None) -> int:
        """Plan step to hand over at: right after the tare, or a random step before the lowering -- stratified, a
        handover_pre_grasp share before the lift (plan step `lift`) and the rest from the lift on."""
        if after_tare_only:
            return after_tare
        if lift is None or not (after_tare < lift < lower):
            return int(rng.integers(after_tare, lower))
        if rng.random() < self.cfg.handover_pre_grasp:
            return int(rng.integers(after_tare, lift))
        return int(rng.integers(lift, lower))

    def _goal_obs(self) -> np.ndarray:
        """What the camera tells about the goal: tray A's centre and its estimated height."""
        return np.array([*self.scene_cfg["place_xy"], self.tray_est])

    def _set_goal(self) -> None:
        """Where the object must end up: tray A (subclasses may pick another support)."""
        self.goal_xy = np.asarray(self.scene_cfg["place_xy"], float)
        self.goal_geom = self.tray_geom

    # ------------------------------------------------------------------ helpers
    def _frame(self, yaw: float) -> np.ndarray:
        """Grasp frame for the current yaw: gripper top-down rotated about the vertical; hand side grasp facing the
        reach direction of the pick spot (fixed; the policy chooses where, not how the palm faces)."""
        if self.hand:
            return self.R_side
        c, s = np.cos(yaw), np.sin(yaw)
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        return Rz @ _down_frame((1.0, 0.0))

    def _ik(self, q: np.ndarray, target: np.ndarray, R: np.ndarray, iters: int = 3, lam: float = 1e-3) -> np.ndarray:
        """A few damped-least-squares steps on the arm toward the target pose, warm-started at q (on a scratch copy
        of the robot model: the nominal one, so the controller knows only the nominal robot)."""
        m, d, idx = self.dyn.model, self.dyn.data, self.dyn.idx
        q = q.copy()
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        qd, qe = np.zeros(4), np.zeros(4)
        lo, hi = m.jnt_range[idx.jids[self.arm], 0], m.jnt_range[idx.jids[self.arm], 1]
        mujoco.mju_mat2Quat(qd, R.ravel())
        for _ in range(iters):
            idx.set_state(d, q)
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            ep = target - d.site_xpos[self.dyn_site]
            mujoco.mju_mat2Quat(qe, d.site_xmat[self.dyn_site])
            er = np.zeros(3)
            mujoco.mju_subQuat(er, qd, qe)
            er = d.site_xmat[self.dyn_site].reshape(3, 3) @ er
            mujoco.mj_jacSite(m, d, jp, jr, self.dyn_site)
            J = np.vstack([jp, 0.3 * jr])[:, idx.dofs[self.arm]]
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), np.concatenate([ep, 0.3 * er]))
            q[self.arm] = np.clip(q[self.arm] + np.clip(dq, -0.15, 0.15), lo, hi)
        return q

    def _ee(self, q: np.ndarray) -> np.ndarray:
        m, d, idx = self.dyn.model, self.dyn.data, self.dyn.idx
        idx.set_state(d, q)
        mujoco.mj_kinematics(m, d)
        return d.site_xpos[self.dyn_site].copy()

    def _ctrl(self, q_des: np.ndarray) -> None:
        self.dyn.update(q_des, np.zeros(self.idx.n))          # gravity feed-forward of the nominal (empty) robot
        self.data.ctrl[self.act_ids] = q_des[self.act_j] + self.dyn.bias[self.act_j] / self.kp

    # ------------------------------------------------------------------ force channels
    def _svc_forces(self, q: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Wrench at the grasp point from the arm residual, and grip force(s), from motor current only."""
        m, d, idx = self.dyn.model, self.dyn.data, self.dyn.idx
        idx.set_state(d, q)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, jr, self.dyn_site)
        J = np.vstack([jp, jr])[:, idx.dofs[self.arm]]
        self.Jw = np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), J)     # arm residual -> wrench at the grasp point
        W = self.Jw @ r[self.arm]
        if self.hand:
            grip = np.zeros(4)
            for i, f in enumerate(FINGERS):
                mujoco.mj_jacBody(m, d, jp, None, self.dyn_tip[f])
                Jf = jp[:, idx.dofs[self.finger_cols[f]]]
                grip[i] = np.linalg.norm(np.linalg.solve(Jf @ Jf.T + FINGER_LAM * np.eye(3), Jf @ r[self.finger_cols[f]]))
        else:
            grip = np.array([abs(r[self.grip_cols[0]]) / 2])
        return np.concatenate([W, grip])

    def _obj_forces(self) -> dict[str, float]:
        """Normal force of the object on each contact group of the robot [N] (from MuJoCo's contact list)."""
        m, d, f6 = self.model, self.data, np.zeros(6)
        gid, out = self.obj_geom[self.k_obj], {}
        for i in range(d.ncon):
            c = d.contact[i]
            if gid not in (c.geom1, c.geom2) or c.efc_address < 0:
                continue
            other = m.geom_bodyid[c.geom2 if c.geom1 == gid else c.geom1]
            g = self.idx.body_to_group.get(other)
            if g is None and other not in self.idx.robot_bodies:
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            out[g or "arm"] = out.get(g or "arm", 0.0) + f6[0]
        return out

    def _true_forces(self, contacts, objf: dict) -> np.ndarray:
        W = pinch_wrench(self.model, self.data, self.site, contacts)
        if self.hand:
            grip = np.array([objf.get(f, 0.0) for f in FINGERS])
        else:
            grip = np.array([0.5 * (objf.get("left_jaw", 0.0) + objf.get("right_jaw", 0.0))])
        return np.concatenate([W, grip])

    # ------------------------------------------------------------------ episode
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        cfg, rng, m = self.cfg, self.rng, self.model
        options = options or {}
        demo = options.get("demo", rng.random() < cfg.demo_reset)
        replay = options.get("replay", cfg.train_replay)
        free_ho = (not replay and "obj" not in options and cfg.scratch_handover > 0
                   and rng.random() < cfg.scratch_handover)
        demo = demo or free_ho
        self.case = "handover" if demo else "full"
        bank = self.bank[bool(demo)]
        prefix = replay or free_ho
        if prefix and "obj" not in options and len(bank) >= 8 and rng.random() < cfg.demo_reuse:
            self._restore_snapshot(bank[int(rng.integers(len(bank)))])
            if free_ho:
                self._drop_plan()
            return self._obs(), {}
        self._restore()
        self.dr = apply_dr(m, self.idx, cfg.dr, rng)
        self.k_obj = int(options["obj"]) if "obj" in options else int(rng.integers(len(self.objects)))
        o = OBJECTS[self.objects[self.k_obj]]
        self.obj = o
        b, gid = self.obj_body[self.k_obj], self.obj_geom[self.k_obj]
        self.mass = self._sample_mass(o, rng)
        m.body_mass[b] = self.mass
        m.body_inertia[b] = self.nominal["body_inertia"][b] * self.mass / self.nominal["body_mass"][b]
        self.mu = rng.uniform(*cfg.friction)
        m.geom_friction[gid, 0] = self.mu
        jit = cfg.width_jitter_hand if self.hand else cfg.width_jitter
        self.width = float(options.get("width", 1 + jit * rng.uniform(-1, 1)))
        if o.shape != "sphere":
            m.geom_size[gid, :2 if o.shape == "box" else 1] *= self.width
            m.geom_rbound[gid] *= max(self.width, 1.0)
        # tray height: uncertain; the camera reports it with noise once per episode
        h = self.scene_cfg["stand_h"]
        self.tray_top = h + 0.012 + rng.uniform(-cfg.tray_dz, cfg.tray_dz)
        m.body_pos[self.tray_body, 2] = self.tray_top - 0.006
        self.tray_est = self.tray_top + rng.normal(0, cfg.tray_vision_noise)
        self._set_goal()
        # fragility: minimum holding grip (per jaw; per hand ~ all fingers) and the break threshold
        f_min = self.mass * G / (2 * self.mu)
        k_break = rng.uniform(*(cfg.break_factor_hand if self.hand else cfg.break_factor))
        ref = self.grip_ref.get(self.objects[self.k_obj], {}).get("gentle", 0.0)
        if ref > 0.5:                      # grip force (hand: summed over fingers) of the gentlest working grasp
                                           # (none for objects the scripted grasp cannot hold: the steel weight)
            self.f_break = k_break * ref
        else:
            self.f_break = k_break * max(2 * f_min, cfg.hand_break_floor) if self.hand else max(1.5, k_break * f_min)

        d = self.data
        mujoco.mj_resetData(m, d)
        for i, (qa, da) in enumerate(zip(self.obj_qadr, self.obj_dadr)):
            oo = OBJECTS[self.objects[i]]
            d.qpos[qa:qa + 3] = [PARK[0] + 0.3 * i, PARK[1], oo.half_height]
            d.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
        xy = np.asarray(self.scene_cfg["pick_xy"]) + rng.uniform(-cfg.xy_jitter, cfg.xy_jitter, 2)
        yaw = rng.uniform(-0.5, 0.5) if o.shape == "box" else 0.0
        qa = self.obj_qadr[self.k_obj]
        d.qpos[qa:qa + 3] = [xy[0], xy[1], h + o.half_height + 1e-4]
        d.qpos[qa + 3:qa + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.z_rest_pick = h + o.half_height
        # start: hand open, 10-15 cm from the object (above it for the gripper, behind it for the hand)
        self.R_side = _side_frame(self.scene_cfg["pick_xy"])
        q = self.idx.home_q()
        q[self.grip_cols] = self.grip_open
        self.yaw = 0.0
        radial = np.array([*xy / np.linalg.norm(xy), 0.0])
        start = np.array([*xy, h + 0.17]) if not self.hand else np.array([*xy, h + 0.1]) - 0.15 * radial
        start = start + rng.uniform(-0.02, 0.02, 3)
        for _ in range(60):
            q = self._ik(q, start, self._frame(self.yaw), iters=5)
        self.q_des = q
        self.idx.set_state(d, q, np.zeros(self.idx.n))
        mujoco.mj_forward(m, d)
        self.target = self._ee(q)
        self.grip_cmd = 0.0
        self.sensors = ServoSensors(self.idx, self.dr["kt_true"], rng, self.dr["noise_scale"], realism=cfg.realism,
                                    dt=self.dt)
        self._ctrl(self.q_des)
        self.est.reset(self.idx.q(d), np.zeros(self.idx.n))
        self.t, self.tare, self.tare_n = 0, np.zeros(6), 0
        nf = 6 + (4 if self.hand else 1)
        self.f_svc_raw, self.f_true = np.zeros(nf), np.zeros(nf)
        self.f_svc = np.zeros(nf + (N_EXTRA if self.svcp is not None else 0))
        if self.svcp is not None:
            self.svcp.reset()
        self.lifted, self.released_on_tray, self.max_grip, self.grip_ema = False, False, 0.0, 0.0
        self.prev_phi = None
        self.grace = 0
        self.taring = False
        self.cam_last = self._obj_state()[0] + rng.normal(0, cfg.vision_noise, 3)
        self._settle(10)                       # 0.5 s: servos settle, observer and tare start
        self.n_bad = d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
        if not prefix:                         # from scratch: no plan left over from an earlier episode
            self._drop_plan()
        if prefix:                             # every episode: the scripted plan up to (at least) its tare
            self._demo_prefix(xy, after_tare_only=not demo)
            if "obj" not in options:
                snap = self._snapshot()
                if len(bank) < cfg.demo_bank:
                    bank.append(snap)
                else:
                    bank[int(rng.integers(cfg.demo_bank))] = snap
        if free_ho:                            # reverse curriculum: scripted start state, then the policy alone
            self._drop_plan()
        return self._obs(), {}

    def _drop_plan(self) -> None:
        self.plan_q, self.plan_phase, self.plan_k, self.offset = None, None, 0.0, np.zeros(3)

    def set_cfg(self, key: str, value) -> None:
        """Change one config field in a running env (train_ppo --anneal)."""
        setattr(self.cfg, key, value)

    # episode state besides MjData: restored together with the model parameters the episode was sampled with
    _STATE = ("k_obj", "obj", "mass", "mu", "tray_top", "tray_est", "f_break", "dr", "z_rest_pick", "R_side", "yaw",
              "q_des", "target", "grip_cmd", "t", "tare", "tare_n", "f_svc", "f_svc_raw", "svcp", "f_true", "lifted",
              "released_on_tray", "max_grip", "grip_ema", "prev_phi", "grace", "meas", "plan_q", "plan_phase", "plan_k", "offset",
              "cam_last", "width", "goal_xy", "goal_geom")

    def _snapshot(self) -> dict:
        est = self.est
        return dict(model={k: getattr(self.model, k).copy() for k in self.nominal}, data=copy.copy(self.data),
                    env={k: copy.deepcopy(getattr(self, k)) for k in self._STATE},
                    sensors=copy.deepcopy(self.sensors, {id(self.idx): self.idx, id(self.rng): self.rng}),
                    est={k: copy.deepcopy(getattr(est, k)) for k in ("observer", "raw_observer", "friction", "sigma")})

    def _restore_snapshot(self, s: dict) -> None:
        for k, v in s["model"].items():
            getattr(self.model, k)[:] = v
        mujoco.mj_copyData(self.data, self.model, s["data"])
        for k, v in s["env"].items():
            setattr(self, k, copy.deepcopy(v))
        self.sensors = copy.deepcopy(s["sensors"], {id(self.idx): self.idx, id(self.rng): self.rng})
        self.sensors.rng = self.rng
        for k, v in s["est"].items():
            setattr(self.est, k, copy.deepcopy(v))
        self.n_bad = self.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number

    def _demo_prefix(self, obj_xy, after_tare_only: bool = False) -> None:
        """Replay the scripted pick-and-place (svc/sim/pick_place.plan) from its start through its tare (the software
        F/T is tared there, on the empty hand in the carry pose: the arm's gravity-model error depends on the pose, so
        a tare elsewhere leaves a bias of 10-20 N on the UR5e) and on to a random point before the object is lowered
        (after_tare_only: hand over right after the tare), then hand over: the policy starts from approach, grasp,
        lift or carry states.
        The replay grasps gently (the grip_ref reference grasp), so its grip sits below every break threshold."""
        from svc.rl.grip_ref import scripted_kw
        from svc.sim.pick_place import config_for, plan
        m, d, rng = self.model, self.data, self.rng
        cfg = config_for(self.cfg.robot, self.objects[self.k_obj], t_free=0.1, t_weigh=1.0,   # 1 s dithered tare
                         **scripted_kw(self, gentle=True))
        qpos, qvel = d.qpos.copy(), d.qvel.copy()
        q_des, phase, _ = plan(cfg, m, d, self.idx, obj_xy, 1.0 / self.cfg.ctrl_hz)
        d.qpos[:], d.qvel[:] = qpos, qvel
        stop = int(np.flatnonzero(phase == PHASES.index("lower"))[0])
        tare_k = np.flatnonzero(phase == PHASES.index("tare"))
        lift_k = np.flatnonzero(phase == PHASES.index("lift"))
        k_end = self._handover_k(tare_k[-1] + 1, stop, after_tare_only, rng,
                                 lift=int(lift_k[0]) if len(lift_k) else None)
        self.idx.set_state(d, q_des[0], np.zeros(self.idx.n))       # the plan starts at the ready pose
        mujoco.mj_forward(m, d)
        self.est.reset(self.idx.q(d), np.zeros(self.idx.n))
        if self.svcp is not None:
            self.svcp.reset()
        t_keep = self.t
        for k in range(k_end):
            self.taring = phase[k] == PHASES.index("tare")
            if self.taring and phase[k - 1] != phase[k]:
                self.tare, self.tare_n = np.zeros(6), 0
            self.step(None, q_des=q_des[k], check=False)
        self.taring = False
        self.t = t_keep
        # hand over: the policy's targets start where the replay left off
        self.target = self.data.site_xpos[self.site].copy()
        R = self.data.site_xmat[self.site].reshape(3, 3)
        if self.hand:
            self.R_side = R.copy()
        else:
            self.yaw = float(np.arctan2(-R[0, 1], R[1, 1]))
        if self.residual:
            self.plan_q, self.plan_phase = q_des.copy(), phase.copy()
            self.plan_k, self.offset = float(k_end - 1), np.zeros(3)
        dg = self.grip_closed - self.grip_open
        self.grip_cmd = float(np.clip((q_des[k_end - 1][self.grip_cols] - self.grip_open) @ dg / (dg @ dg), 0, 1))
        pos, _ = self._obj_state()
        self.lifted = pos[2] > self.z_rest_pick + 0.02
        self.max_grip, self.grip_ema, self.prev_phi = 0.0, 0.0, None
        self.grace = self.cfg.grace_steps
        self.n_bad = d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number

    def _settle(self, n_ctrl: int) -> None:
        for _ in range(n_ctrl):
            self._physics()

    def _physics(self) -> None:
        """One control period: n_prop proprio steps, each n_sub physics steps; the observer runs every proprio step."""
        m, d = self.model, self.data
        for _ in range(self.n_prop):
            for _ in range(self.n_sub):
                mujoco.mj_step(m, d)
            q, qd, i, _ = self.sensors.read(m, d)
            self.meas = (q, qd, i)
            if self.cfg.obs in ("svc", "svc_basic"):
                taring = self.t < 10 or self.taring
                sp = self.svcp
                free = taring or (sp is not None and not sp.gripped_ever and sp.p_contact < 0.2)
                r = self.est.residual(q, qd, i, free=free).copy()
                if sp is not None:                        # 2. pose-dependent bias, fitted on contact-free steps
                    if free:
                        sp.fit_bias(q, r[self.arm])
                    r[self.arm] -= sp.bias(q)
                f = self._svc_forces(q, r)
                if taring:                      # tare the software F/T on the empty hand
                    self.tare = (self.tare * self.tare_n + f[:6]) / (self.tare_n + 1)
                    self.tare_n += 1
                f[:6] -= self.tare
                if sp is not None:
                    r_fast = self.est.observer.r[self.arm] - sp.bias(q)
                    sp.update(f[:6], self.Jw @ r_fast - self.tare, f[6:], self.dyn.data.site_xpos[self.dyn_site][2],
                              r[self.arm], self.est.sigma[self.arm], self.Jw, free)
                self.f_svc_raw = f
        if self.svcp is not None:
            self.f_svc = self.svcp.out(self.f_svc_raw)
        elif self.cfg.obs == "svc_basic":
            self.f_svc = self.f_svc_raw
        self.t += 1

    def _obj_state(self):
        qa = self.obj_qadr[self.k_obj]
        return self.data.qpos[qa:qa + 3].copy(), self.data.qpos[qa + 3:qa + 7].copy()

    def _obs(self) -> np.ndarray:
        q, qd, i = self.meas
        pos, quat = self._obj_state()
        occluded = np.linalg.norm(pos - self.data.site_xpos[self.site]) < self.cfg.occlude_r
        if occluded:
            pos_est = self.cam_last
        else:
            pos_est = self.cam_last = pos + self.rng.normal(0, self.cfg.vision_noise, 3)
        ee = self._ee(q)
        size = np.array(self.obj.size + [0.0] * (3 - len(self.obj.size)))
        tray = self._goal_obs()
        yaw = ([1.0, self.plan_k / (len(self.plan_q) - 1)] if self.residual and self.plan_q is not None else
               [np.cos(self.yaw), np.sin(self.yaw)])                 # residual hand: progress along the plan
        parts = [q, 0.2 * qd, ee, yaw, [self.grip_cmd], pos_est,
                 10 * (pos_est - ee), 10 * size, tray, [self.t / (self.cfg.horizon_s * self.cfg.ctrl_hz)],
                 [0.0 if occluded else 1.0]]
        if self.cfg.obs in ("svc", "svc_basic", "oracle"):
            f = self.f_true if self.cfg.obs == "oracle" else self.f_svc
            ng = 4 if self.hand else 1
            parts.append(np.concatenate([f[:3] / 5.0, f[3:6] / 0.5, f[6:6 + ng] / 5.0]))
            if self.cfg.obs == "svc":                  # m̂ [kg], onset [N], P(contact), σ_F [N]
                parts.append(f[6 + ng:] * np.array([2.0, 0.2, 1.0, 0.2]))
        elif self.cfg.obs == "current":
            parts.append(i * np.asarray(self.spec.current.kt) / self.tau_scale)
        return np.concatenate([np.ravel(p) for p in parts]).astype(np.float32)

    def step(self, action, q_des: np.ndarray | None = None, check: bool = True):
        """q_des: joint targets to use instead of the action (replays of the scripted plan: demo resets, tests);
        check=False skips rewards and outcomes (inside a reset)."""
        cfg = self.cfg
        if q_des is not None:
            self.q_des = np.asarray(q_des, float)
            self._ctrl(self.q_des)
            self._physics()
            if not check:
                return None
            contacts = robot_contacts(self.model, self.data, self.idx)
            objf = self._obj_forces()
            self.f_true = self._true_forces(contacts, objf)
            return self._reward_done(objf)
        a = np.clip(np.asarray(action, float), -1, 1)
        rate = cfg.step_grip_hand if self.hand else cfg.step_grip
        self.grip_cmd = float(np.clip(self.grip_cmd + rate * a[4], 0.0, 1.0))
        if self.residual and self.plan_q is not None:
            q = self._residual_q(a)
        else:
            self.target = self.target + cfg.step_pos * a[:3]
            lo = np.array([0.1, -0.45, self.scene_cfg["stand_h"] + 0.0])
            self.target = np.clip(self.target, lo, [0.8, 0.45, 0.6])
            if not self.hand:
                self.yaw = float(np.clip(self.yaw + cfg.step_yaw * a[3], -1.6, 1.6))
            q = self._ik(self.q_des, self.target, self._frame(self.yaw))
        q[self.grip_cols] = self.grip_open + self.grip_cmd * (self.grip_closed - self.grip_open)
        self.q_des = q
        self._ctrl(q)
        self._physics()
        contacts = robot_contacts(self.model, self.data, self.idx)
        objf = self._obj_forces()
        self.f_true = self._true_forces(contacts, objf)
        return self._reward_done(objf)

    def _residual_q(self, a: np.ndarray) -> np.ndarray:
        """Arm targets of the residual hand policy: the scripted plan's arm pose at the policy's progress along it,
        shifted by the policy's bounded offset (IK on the nominal model, keeping the plan's hand orientation)."""
        cfg = self.cfg
        n = len(self.plan_q)
        self.plan_k = float(np.clip(self.plan_k + max(cfg.plan_min_rate, 1.0 + a[3]), 0, n - 1))
        self.offset = np.clip(self.offset + cfg.step_offset * a[:3], -self.res_bound, self.res_bound)
        k0 = int(self.plan_k)
        k1, w = min(k0 + 1, n - 1), self.plan_k - k0
        qk = (1 - w) * self.plan_q[k0] + w * self.plan_q[k1]
        q = self.q_des.copy()
        q[self.arm] = qk[self.arm]
        if np.abs(self.offset).max() > 1e-4:
            m, d = self.dyn.model, self.dyn.data
            ee = self._ee(qk)
            R = d.site_xmat[self.dyn_site].reshape(3, 3).copy()
            q = self._ik(q, ee + self.offset, R, iters=2)
        self.target = self._ee(q)
        return q

    def _reward_done(self, objf: dict):
        cfg = self.cfg
        pos, _ = self._obj_state()
        ee = self.data.site_xpos[self.site].copy()
        groups = {g for g, f in objf.items() if f > 0.05}
        touching = bool(groups)
        grasped = (({"left_jaw", "right_jaw"} <= groups) if not self.hand else
                   (len(groups & set(FINGERS)) >= 2 and ("thumb" in groups or "palm" in groups)))
        grip_now = float(self.f_true[6:].sum()) if self.hand else float(self.f_true[6])
        # ~0.5 s: a sustained squeeze breaks it, not a contact impulse (closing onto it, knocking the stand)
        self.grip_ema = 0.9 * self.grip_ema + 0.1 * grip_now
        grip_force = self.grip_ema
        self.max_grip = max(self.max_grip, grip_force)
        lift = pos[2] - self.z_rest_pick
        tray_xy = self.goal_xy
        d_tray = np.linalg.norm(pos[:2] - tray_xy)
        rest_tray = self.tray_top + self.obj.half_height
        tray_force = self._tray_force()
        rw = self.rw
        r, done, info = -rw.time_cost, False, {}                 # small time cost
        if self.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > self.n_bad:
            # MuJoCo hit NaN and reset its state (rare, ~1 in 300 episodes): end the episode, no reward, no outcome
            info.update(outcome="unstable", max_grip=self.max_grip, f_break=self.f_break, mass=self.mass,
                        obj=self.objects[self.k_obj])
            return self._obs(), 0.0, False, True, info
        # potential-based shaping (r += γΦ' - Φ): progress approach -> grasp -> lift -> over the tray -> low over it.
        # Bounded in total, so hovering cannot earn more than finishing (+10).
        d_obj = np.linalg.norm(ee - pos)
        phi = 1.0 - np.tanh(5 * d_obj)
        if self.lifted and d_tray < 0.05 and abs(pos[2] - rest_tray) < 0.015:
            # resting on the tray: full potential, held or not, plus backing away -- opening a side grasp and
            # retreating must not read as losing the object (the hand is "released" only once nothing touches it)
            phi = 5.5 + 0.5 * (0.0 if grasped else np.tanh(10 * d_obj))
        elif grasped:
            phi = 1.5 + 1.0 * np.clip(lift / 0.05, 0, 1)
            if lift > 0.02:
                self.lifted = True
                phi += 2.0 * (1 - np.tanh(4 * d_tray)) + 1.0 * (1 - np.tanh(10 * max(pos[2] - rest_tray, 0.0)))
        if self.prev_phi is not None:
            r += rw.shaping * (rw.gamma * phi - self.prev_phi)
        self.prev_phi = phi
        if rw.dense_dist:                     # classic dense reward: distance to the current sub-goal
            r -= rw.dense_dist * (np.hypot(d_tray, pos[2] - rest_tray) if (grasped and self.lifted) else d_obj)
        # pressing the object into the tray while still holding it
        if grasped and tray_force > cfg.press_limit * self.mass * G:
            r -= rw.press * min(tray_force / (self.mass * G) - cfg.press_limit, 10)
        if rw.impact and tray_force > 3 * self.mass * G:
            r -= rw.impact * min(tray_force / (self.mass * G) - 3, 20)
        r -= rw.squeeze * float(np.clip(grip_force / self.f_break - 0.7, 0.0, 2.0))
        # outcomes
        broken = grip_force > self.f_break and self.grace == 0
        self.grace = max(0, self.grace - 1)
        released = self.lifted and not touching
        on_tray = d_tray < 0.05 and abs(pos[2] - rest_tray) < 0.015
        if broken:
            r, done, info["outcome"] = r - rw.crush, True, "crushed"
        elif released and d_tray < 0.06:
            # dropped from too high breaks it; released at the tray surface succeeds
            drop = pos[2] - rest_tray
            if drop > cfg.drop_limit:
                r, done, info["outcome"] = r - rw.drop, True, "dropped"
            elif on_tray:
                r, done, info["outcome"] = r + rw.place, True, "placed"
        elif pos[2] < self.z_rest_pick - 0.03 or (released and d_tray >= 0.06):
            r, done, info["outcome"] = r - rw.lost, True, "lost"   # knocked off the stand, or dropped en route
        if done and rw.fail_rest_time and info.get("outcome") != "placed":
            r -= rw.time_cost * max(0, cfg.horizon_s * cfg.ctrl_hz - self.t)
        truncated = (not done) and self.t >= cfg.horizon_s * cfg.ctrl_hz
        if truncated:
            info["outcome"] = "timeout"
            if not self.lifted:
                # never lifted: waiting at the start pose (or closing on nothing and touring) must cost as much as
                # losing the object, or standing still is the safest policy (block A, 2026-11-07)
                r -= rw.miss
        if done or truncated:
            info.update(max_grip=self.max_grip, f_break=self.f_break, mass=self.mass, obj=self.objects[self.k_obj],
                        case=getattr(self, "case", "full"))
        return self._obs(), float(r), done, truncated, info

    def _tray_force(self) -> float:
        m, d = self.model, self.data
        f6 = np.zeros(6)
        gid = self.obj_geom[self.k_obj]
        tot = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if {c.geom1, c.geom2} == {gid, self.goal_geom}:
                mujoco.mj_contactForce(m, d, i, f6)
                tot += f6[0]
        return tot


def make_env(robot: str, obs: str, seed: int, **kw):
    def _f():
        return GraspEnv(GraspEnvConfig(robot=robot, obs=obs, **kw), seed=seed)
    return _f
