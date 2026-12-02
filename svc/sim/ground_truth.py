"""Ground-truth contacts on the robot from MuJoCo, and the external joint torque they cause."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from svc.robots.spec import RobotIndex


@dataclass
class ContactGT:
    group: str | None    # contact group, or None for other robot links (arm, base)
    body: int
    pos: np.ndarray      # world
    normal: np.ndarray   # world, out of the robot surface
    force: np.ndarray    # world, applied to the robot [N]
    torque: np.ndarray   # world, torsional/rolling part [N m]


def robot_contacts(model: mujoco.MjModel, data: mujoco.MjData, idx: RobotIndex) -> list[ContactGT]:
    """Contacts between robot bodies and anything else. Robot self-contacts are skipped."""
    out, f6 = [], np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        if c.efc_address < 0:          # excluded or inactive (margin only)
            continue
        b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
        r1, r2 = b1 in idx.robot_bodies, b2 in idx.robot_bodies
        if r1 == r2:
            continue
        mujoco.mj_contactForce(model, data, i, f6)
        frame = c.frame.reshape(3, 3)          # rows: normal (geom1 -> geom2), tangent1, tangent2
        f_on_1 = -frame.T @ f6[:3]             # mj_contactForce is the force of geom1 on geom2
        t_on_1 = -frame.T @ f6[3:]
        body, sign = (b1, 1.0) if r1 else (b2, -1.0)
        normal = frame[0] if r1 else -frame[0]  # out of the robot
        out.append(ContactGT(idx.body_to_group.get(body), body, c.pos.copy(), normal,
                             sign * f_on_1, sign * t_on_1))
    return out


def external_torque(model, data, idx: RobotIndex, contacts: list[ContactGT], groups_only: bool = False) -> np.ndarray:
    """τ_ext = Σ Jp(x)ᵀ f + Jrᵀ t in reduced coordinates."""
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    tau = np.zeros(model.nv)
    for c in contacts:
        if groups_only and c.group is None:
            continue
        mujoco.mj_jac(model, data, jacp, jacr, c.pos, c.body)
        tau += jacp.T @ c.force + jacr.T @ c.torque
    return idx.reduce(tau)


def aggregate_by_group(contacts: list[ContactGT], groups: list[str], data, idx: RobotIndex) -> dict:
    """Per group: active, force-weighted centroid (world and owning-body frame), total force, normal."""
    out = {}
    for g in groups:
        cs = [c for c in contacts if c.group == g]
        if not cs:
            out[g] = dict(active=False, pos=np.zeros(3), pos_body=np.zeros(3), body=-1,
                          force=np.zeros(3), normal=np.zeros(3), n=0)
            continue
        w = np.array([np.linalg.norm(c.force) for c in cs]) + 1e-9
        pos = (w[:, None] * np.array([c.pos for c in cs])).sum(0) / w.sum()
        nrm = (w[:, None] * np.array([c.normal for c in cs])).sum(0)
        body = cs[int(w.argmax())].body
        R, o = data.xmat[body].reshape(3, 3), data.xpos[body]
        out[g] = dict(active=True, pos=pos, pos_body=R.T @ (pos - o), body=body,
                      force=np.sum([c.force for c in cs], 0), normal=nrm / (np.linalg.norm(nrm) + 1e-12), n=len(cs))
    return out
