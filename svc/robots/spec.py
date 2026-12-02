"""Per-embodiment description: which joints are sensed, how they couple, which links can be touched.

Only this file's YAML (configs/robot/*.yaml) and the MJCF change between a gripper and a hand.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
from omegaconf import OmegaConf

from svc.utils.paths import CONFIG_DIR, resolve_mjcf


@dataclass
class CurrentSpec:
    kt: list[float]            # effective torque constant per reduced joint [N m/A] (or N/A for prismatic)
    lsb: float | list[float] = 2.69e-3       # current reporting resolution [A] (Dynamixel X-series: 2.69 mA)
    noise_std: float | list[float] = 5e-3    # white noise on reported current [A] (per joint for mixed robots)


@dataclass
class EncoderSpec:
    q_lsb: float = 2 * np.pi / 4096    # position resolution [rad]
    qd_lsb: float = 0.229 * 2 * np.pi / 60  # velocity resolution [rad/s] (0.229 rpm)
    qd_noise_std: float = 0.01


@dataclass
class RobotSpec:
    name: str
    mjcf: str
    root_body: str
    joints: list[str]                                  # every sensed or coupled joint, full coordinates
    groups: dict[str, list[str]]                        # contact group (jaw, finger, palm) -> bodies
    couplings: dict[str, dict] = field(default_factory=dict)  # slave -> {master, ratio}
    home: dict[str, float] = field(default_factory=dict)
    sample_ranges: dict[str, list[float]] = field(default_factory=dict)
    current: CurrentSpec | None = None
    encoder: EncoderSpec = field(default_factory=EncoderSpec)
    surface_points: int = 1500                         # per group

    @property
    def reduced_joints(self) -> list[str]:
        return [j for j in self.joints if j not in self.couplings]

    @property
    def mjcf_path(self) -> Path:
        return resolve_mjcf(self.mjcf)

    def coupling_matrix(self) -> np.ndarray:
        """A with q_full = A q_reduced. Linear couplings (mimic joints) vanish from the reduced dynamics."""
        red = self.reduced_joints
        A = np.zeros((len(self.joints), len(red)))
        for i, j in enumerate(self.joints):
            if j in self.couplings:
                c = self.couplings[j]
                A[i, red.index(c["master"])] = c["ratio"]
            else:
                A[i, red.index(j)] = 1.0
        return A


def load_robot_spec(name) -> RobotSpec:
    """By name (configs/robot/<name>.yaml), by path, or from an already-loaded (Hydra) config node."""
    if isinstance(name, str):
        path = Path(name) if name.endswith(".yaml") else CONFIG_DIR / "robot" / f"{name}.yaml"
        cfg = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    else:
        cfg = OmegaConf.to_container(name, resolve=True) if OmegaConf.is_config(name) else dict(name)
    cfg["current"] = CurrentSpec(**cfg["current"])
    cfg["encoder"] = EncoderSpec(**cfg.get("encoder", {}))
    return RobotSpec(**cfg)


def load_mjspec(spec: RobotSpec) -> mujoco.MjSpec:
    """The robot's MjSpec: a Menagerie MJCF, or `compose:<name>` for an arm + hand built in svc/robots/compose.py."""
    if spec.mjcf.startswith("compose:"):
        from svc.robots.compose import BUILDERS
        return BUILDERS[spec.mjcf.split(":", 1)[1]]()
    return mujoco.MjSpec.from_file(str(spec.mjcf_path))


def load_robot_model(spec: RobotSpec) -> mujoco.MjModel:
    """Robot-only model (no scene): what the estimator is allowed to know."""
    if spec.mjcf.startswith("compose:"):
        return load_mjspec(spec).compile()
    return mujoco.MjModel.from_xml_path(str(spec.mjcf_path))


class RobotIndex:
    """Maps a RobotSpec onto the indices of one compiled model (robot-only or a full scene)."""

    def __init__(self, model: mujoco.MjModel, spec: RobotSpec, prefix: str = ""):
        self.model, self.spec, self.prefix = model, spec, prefix
        jid = [self._id(mujoco.mjtObj.mjOBJ_JOINT, j) for j in spec.joints]
        self.jids = np.array(jid)
        self.dofs = model.jnt_dofadr[self.jids]
        self.qadr = model.jnt_qposadr[self.jids]
        self.A = spec.coupling_matrix()
        self.red_rows = np.array([spec.joints.index(j) for j in spec.reduced_joints])
        self.n = len(spec.reduced_joints)

        self.root = self._id(mujoco.mjtObj.mjOBJ_BODY, spec.root_body)
        self.robot_bodies = {b for b in range(model.nbody) if self._in_subtree(b, self.root)}
        self.group_bodies = {g: [self._id(mujoco.mjtObj.mjOBJ_BODY, b) for b in bodies]
                             for g, bodies in spec.groups.items()}
        self.body_to_group = {b: g for g, bs in self.group_bodies.items() for b in bs}

        # position actuators driving sensed joints: (actuator id, reduced index)
        self.actuators = []
        for a in range(model.nu):
            if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
                j = model.actuator_trnid[a, 0]
                if j in jid:
                    full = jid.index(j)
                    red_name = spec.joints[full]
                    if red_name in spec.reduced_joints:
                        self.actuators.append((a, spec.reduced_joints.index(red_name)))

    def _id(self, kind, name: str) -> int:
        i = mujoco.mj_name2id(self.model, kind, self.prefix + name)
        if i < 0:
            raise KeyError(f"{kind.name} '{self.prefix + name}' not in model")
        return i

    def _in_subtree(self, b: int, root: int) -> bool:
        while b > 0:
            if b == root:
                return True
            b = self.model.body_parentid[b]
        return root == 0

    def q(self, data) -> np.ndarray:
        return data.qpos[self.qadr][self.red_rows].copy()

    def qd(self, data) -> np.ndarray:
        return data.qvel[self.dofs][self.red_rows].copy()

    def set_state(self, data, q: np.ndarray, qd: np.ndarray | None = None) -> None:
        data.qpos[self.qadr] = self.A @ q
        if qd is not None:
            data.qvel[self.dofs] = self.A @ qd

    def reduce(self, tau_full_dofs: np.ndarray) -> np.ndarray:
        """Generalized force on the robot's dofs (nv-vector) -> reduced coordinates."""
        return self.A.T @ tau_full_dofs[self.dofs]

    def home_q(self) -> np.ndarray:
        return np.array([self.spec.home.get(j, 0.0) for j in self.spec.reduced_joints])

    def joint_ranges(self) -> np.ndarray:
        rng = self.model.jnt_range[self.jids][self.red_rows].copy()
        limited = self.model.jnt_limited[self.jids][self.red_rows].astype(bool)
        rng[~limited] = [-np.pi, np.pi]
        return rng
