"""Dense, area-uniform point samples of the collision surface of each contact group.

Particles live on these samples, so "perturb and re-project to the mesh" is a hop on the kNN graph.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import trimesh
from scipy.sparse import csgraph, csr_matrix
from scipy.spatial import cKDTree

from svc.robots.spec import RobotIndex

_G = mujoco.mjtGeom


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, dtype=float))
    return m.reshape(3, 3)


def geom_trimesh(model: mujoco.MjModel, gid: int) -> trimesh.Trimesh:
    """Collision shape of one geom, in the geom frame."""
    t, s = model.geom_type[gid], model.geom_size[gid]
    if t == _G.mjGEOM_BOX:
        return trimesh.creation.box(extents=2 * s)
    if t == _G.mjGEOM_SPHERE:
        return trimesh.creation.icosphere(subdivisions=3, radius=s[0])
    if t == _G.mjGEOM_CAPSULE:
        return trimesh.creation.capsule(height=2 * s[1], radius=s[0], count=[24, 24])
    if t == _G.mjGEOM_CYLINDER:
        return trimesh.creation.cylinder(radius=s[0], height=2 * s[1], sections=32)
    if t == _G.mjGEOM_ELLIPSOID:
        m = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        m.apply_scale(s)
        return m
    if t == _G.mjGEOM_MESH:
        mid = model.geom_dataid[gid]
        va, vn = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
        fa, fn = model.mesh_faceadr[mid], model.mesh_facenum[mid]
        mesh = trimesh.Trimesh(model.mesh_vert[va:va + vn].copy(), model.mesh_face[fa:fa + fn].copy(), process=True)
        # MuJoCo collides with the convex hull of a mesh, so that is the surface contacts can land on
        return mesh.convex_hull
    raise ValueError(f"unsupported geom type {t}")


def _collision_geoms(model: mujoco.MjModel, body: int) -> list[int]:
    return [g for g in range(model.ngeom)
            if model.geom_bodyid[g] == body and (model.geom_contype[g] or model.geom_conaffinity[g])]


@dataclass
class SurfaceSet:
    """Surface samples of one contact group, each attached to one body of that group."""

    group: str
    body_names: list[str]
    body_local: np.ndarray      # (N,) index into body_names
    points: np.ndarray          # (N,3) in the owning body's frame
    normals: np.ndarray         # (N,3) outward unit normals, body frame
    neighbors: np.ndarray       # (N,k) kNN graph over the group's surface (in the home configuration)
    edge_len: np.ndarray        # (N,k)
    anchors: np.ndarray         # (K,) farthest-point subset, for learned likelihood heads
    anchor_of: np.ndarray       # (N,) nearest anchor of each sample

    @property
    def n(self) -> int:
        return len(self.points)

    def body_ids(self, idx: RobotIndex) -> np.ndarray:
        ids = np.array([mujoco.mj_name2id(idx.model, mujoco.mjtObj.mjOBJ_BODY, idx.prefix + b)
                        for b in self.body_names])
        return ids[self.body_local]

    def to_world(self, data, idx: RobotIndex, sel: np.ndarray | None = None):
        """World positions and normals of samples `sel` given current body poses in `data`."""
        sel = np.arange(self.n) if sel is None else sel
        bids = self.body_ids(idx)[sel]
        R = data.xmat[bids].reshape(-1, 3, 3)
        p = np.einsum("nij,nj->ni", R, self.points[sel]) + data.xpos[bids]
        nrm = np.einsum("nij,nj->ni", R, self.normals[sel])
        return p, nrm

    def geodesic(self, src: np.ndarray) -> np.ndarray:
        """Graph-geodesic distances [m] from samples `src` to all samples (rows)."""
        n, k = self.neighbors.shape
        rows = np.repeat(np.arange(n), k)
        g = csr_matrix((self.edge_len.ravel(), (rows, self.neighbors.ravel())), shape=(n, n))
        return csgraph.dijkstra(g, directed=False, indices=np.atleast_1d(src))


def build_surface(model: mujoco.MjModel, data: mujoco.MjData, idx: RobotIndex, group: str,
                  n_points: int, seed: int = 0, k: int = 8, n_anchors: int = 64) -> SurfaceSet:
    """Sample the group's collision surface. `data` must hold a forward-kinematics result (home pose)."""
    rng = np.random.default_rng(seed)
    meshes, owners = [], []
    for li, b in enumerate(idx.group_bodies[group]):
        for g in _collision_geoms(model, b):
            m = geom_trimesh(model, g)
            m.apply_transform(_pose(model.geom_pos[g], model.geom_quat[g]))  # geom -> body frame
            meshes.append(m)
            owners.append(li)
    if not meshes:
        raise ValueError(f"group {group} has no collision geoms")

    areas = np.array([m.area for m in meshes])
    counts = np.maximum(1, np.round(3 * n_points * areas / areas.sum()).astype(int))  # oversample, then thin
    pts, nrm, own = [], [], []
    for m, li, c in zip(meshes, owners, counts):
        p, f = trimesh.sample.sample_surface(m, c, seed=int(rng.integers(1 << 31)))
        pts.append(p)
        nrm.append(m.face_normals[f])
        own.append(np.full(len(p), li))
    pts, nrm, own = np.concatenate(pts), np.concatenate(nrm), np.concatenate(own)

    # drop samples buried inside another collision shape of the same body (overlapping primitives)
    keep = np.ones(len(pts), bool)
    for m, li in zip(meshes, owners):
        mask = own == li  # a sample lies on its own mesh (not strictly inside), so only overlap is removed
        keep[np.flatnonzero(mask)[_inside_convex(m, pts[mask], margin=5e-4)]] = False
    pts, nrm, own = pts[keep], nrm[keep], own[keep]
    if len(pts) > n_points:
        sel = rng.choice(len(pts), n_points, replace=False)
        pts, nrm, own = pts[sel], nrm[sel], own[sel]

    # kNN graph in world frame at the current pose, so neighbours can cross body boundaries (finger joints)
    bids = np.array(idx.group_bodies[group])[own]
    R = data.xmat[bids].reshape(-1, 3, 3)
    pw = np.einsum("nij,nj->ni", R, pts) + data.xpos[bids]
    tree = cKDTree(pw)
    d, nb = tree.query(pw, k=k + 1)
    anchors = _farthest_points(pw, min(n_anchors, len(pw)), rng)
    _, anchor_of = cKDTree(pw[anchors]).query(pw)
    body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)[len(idx.prefix):]
                  for b in idx.group_bodies[group]]
    return SurfaceSet(group, body_names, own, pts, nrm, nb[:, 1:], d[:, 1:], anchors, anchor_of)


def build_surfaces(model, data, idx: RobotIndex, n_points: int | None = None, seed: int = 0) -> dict[str, SurfaceSet]:
    n_points = n_points or idx.spec.surface_points
    return {g: build_surface(model, data, idx, g, n_points, seed + i) for i, g in enumerate(idx.group_bodies)}


def _pose(pos, quat) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = quat_to_mat(quat)
    T[:3, 3] = pos
    return T


def _inside_convex(mesh: trimesh.Trimesh, p: np.ndarray, margin: float) -> np.ndarray:
    """Strictly-inside test against a convex shape: True if deeper than `margin` behind every face."""
    hull = mesh if mesh.is_convex else mesh.convex_hull
    n = hull.face_normals
    o = hull.vertices[hull.faces[:, 0]]
    s = np.einsum("pfk,fk->pf", p[:, None, :] - o[None], n)
    return np.all(s < -margin, axis=1)


def _farthest_points(p: np.ndarray, k: int, rng) -> np.ndarray:
    idx = [int(rng.integers(len(p)))]
    d = np.linalg.norm(p - p[idx[0]], axis=1)
    for _ in range(k - 1):
        idx.append(int(d.argmax()))
        d = np.minimum(d, np.linalg.norm(p - p[idx[-1]], axis=1))
    return np.array(idx)
