"""One frame of world-space, one-way contacts for the preview solver."""

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _correct(x, prev, ids, normals, depth, friction):
    """Cancel penetration and limit tangential slip by mu * normal correction."""
    points = x[ids]
    if friction > 0:
        slip = points - prev[ids]
        slip -= normals * _dot(slip, normals)[:, None]
        length = np.maximum(np.sqrt(_dot(slip, slip)), 1e-12)
        points -= slip * np.minimum(friction * depth / length, 1.0)[:, None]
    x[ids] = points + normals * depth[:, None]


def _world_vertices(mesh, matrix):
    local = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get("co", local.ravel())
    return local @ matrix[:3, :3].T + matrix[:3, 3]


class Contact:
    def __init__(self, settings, depsgraph):
        self.margin = max(0.0, settings.margin)
        self.floor = settings.floor_z + self.margin if settings.floor_enabled else None
        self.center = self.mesh = self._tree = None
        self.radius = 0.0
        if settings.collider is None:
            return
        ob = settings.collider.evaluated_get(depsgraph)
        matrix = np.array(ob.matrix_world, dtype=np.float64)
        if settings.collision_mode == "SPHERE" and ob.type == "EMPTY":
            self.center = matrix[:3, 3]
            self.radius = ob.empty_display_size * np.linalg.norm(matrix[:3, :3], axis=0).max() + self.margin
            return
        if ob.type != "MESH" or not ob.data.vertices:
            raise ValueError("碰撞体需要有顶点的网格；球形模式也支持空物体")
        if settings.collision_mode == "SPHERE":
            points = _world_vertices(ob.data, matrix)
            self.center = (points.min(axis=0) + points.max(axis=0)) * 0.5
            delta = points - self.center
            self.radius = np.sqrt(_dot(delta, delta).max()) + self.margin
        else:
            if not ob.data.polygons:
                raise ValueError("网格碰撞体需要有面")
            self.mesh = ob.data
            self._matrix = matrix
            corners = np.asarray(ob.bound_box) @ matrix[:3, :3].T + matrix[:3, 3]
            self._lo = corners.min(axis=0) - self.margin
            self._hi = corners.max(axis=0) + self.margin

    def project(self, x, prev, free, friction):
        if self.center is not None and self.radius > 1e-10:
            self._sphere(x, prev, free, friction)
        elif self.mesh is not None:
            self._surface(x, prev, free, friction)
        if self.floor is not None:
            ids = np.flatnonzero(free & (x[:, 2] < self.floor))
            if ids.size:
                normals = np.broadcast_to((0., 0., 1.), (len(ids), 3))
                _correct(x, prev, ids, normals, self.floor - x[ids, 2], friction)

    def _sphere(self, x, prev, free, friction):
        rel = x - self.center
        d2 = _dot(rel, rel)
        ids = np.flatnonzero(free & (d2 < self.radius**2))
        if not ids.size:
            return
        normals = rel[ids]
        distance = np.sqrt(d2[ids])
        # At the centre, leave via the point's entry side, or up if stationary.
        zero = distance < 1e-10
        if zero.any():
            back = prev[ids[zero]] - self.center
            length = np.sqrt(_dot(back, back))
            back[length < 1e-10] = (0., 0., 1.)
            normals[zero] = back / np.maximum(np.sqrt(_dot(back, back)), 1e-10)[:, None]
        normals[~zero] /= distance[~zero, None]
        _correct(x, prev, ids, normals, self.radius - distance, friction)

    def _surface(self, x, prev, free, friction):
        ids = np.flatnonzero(free & np.all((x >= self._lo) & (x <= self._hi), axis=1))
        if not ids.size:
            return
        # Build lazily, once per evaluated frame, never across dependency graph updates.
        if self._tree is None:
            coords = _world_vertices(self.mesh, self._matrix)
            tris = np.empty((len(self.mesh.loop_triangles), 3), dtype=np.int32)
            self.mesh.loop_triangles.foreach_get("vertices", tris.ravel())
            if np.linalg.det(self._matrix[:3, :3]) < 0:
                tris = tris[:, ::-1]
            self._tree = BVHTree.FromPolygons(coords, tris, all_triangles=True)
        nearest = self._tree.find_nearest
        hit_ids, normals, depths = [], [], []
        for i in ids:
            p = Vector(x[i])
            hit, normal, _, dist = nearest(p)
            if hit is None or normal.length_squared < 1e-12:
                continue
            # Closed mesh, outward winding. Use the radial direction at sharp edges.
            delta = p - hit
            side = -1.0 if delta.dot(normal) < 0 else 1.0
            depth = self.margin - side * dist
            if depth > 0:
                hit_ids.append(i)
                normals.append(delta.normalized() * side if dist > 1e-7 else normal)
                depths.append(depth)
        if hit_ids:
            _correct(x, prev, hit_ids, np.asarray(normals), np.asarray(depths), friction)


def make_contact(settings, depsgraph):
    return Contact(settings, depsgraph)
