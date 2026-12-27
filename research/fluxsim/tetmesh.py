"""Closed-surface voxel proxy and fixed, sparse FEM transfer operators.

BVH queries run only at topology creation. The volume is the union of cells
whose centers are inside; detailed render geometry remains on the surface.
"""

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree


# Binary corner IDs: a + 4*x + 2*y + z. Every cube has the same body
# diagonal, so even on interfaces between cubes the face diagonals match.
_CORNERS = np.indices((2, 2, 2), dtype=np.int32).reshape(3, 8).T
_SPLIT = np.array(((0, 4, 6, 7), (0, 6, 2, 7), (0, 2, 3, 7),
                   (0, 3, 1, 7), (0, 1, 5, 7), (0, 5, 4, 7)), np.int32)


def _validate(x, tri, resolution):
    if not (4 <= resolution <= 36):
        raise ValueError("FEM 分辨率请设为 4 至 36")
    if (x.ndim != 2 or x.shape[1] != 3 or len(x) < 4 or not np.isfinite(x).all()
            or tri.ndim != 2 or tri.shape[1] != 3 or len(tri) < 4
            or tri.dtype.kind not in "iu" or tri.min() < 0 or tri.max() >= len(x)):
        raise ValueError("体积 FEM 需要有效的封闭三角网格")
    if len(x) > 250000 or len(tri) > 550000:
        raise ValueError("FEM 输入过大，请先降低模型细分级别")
    if len(np.unique(tri)) != len(x):
        raise ValueError("FEM 网格含孤立顶点，请先清理网格")
    a = tri.astype(np.int64)
    b = np.roll(a, 1, axis=1)
    pairs = np.minimum(a, b) * len(x) + np.maximum(a, b)
    if np.any(a == b) or np.any(np.unique(pairs, return_counts=True)[1] != 2):
        raise ValueError("体积 FEM 需要封闭流形，请修补开口并合并重叠边")
    span = np.ptp(x, axis=0)
    if span.min() <= 1e-6 * span.max():
        raise ValueError("FEM 网格厚度过小，请使用实体模型")
    areas = np.cross(x[a[:, 1]] - x[a[:, 0]], x[a[:, 2]] - x[a[:, 0]])
    if np.any(np.einsum("ij,ij->i", areas, areas) <= span.max()**4 * 1e-26):
        raise ValueError("FEM 网格中存在零面积三角面，请先清理网格")


def _voxelize(tree, shape):
    """Odd-even filling of scanlines; normals may point either way."""
    occupied = np.zeros(shape, dtype=bool)
    axis = Vector((1., 0., 0.))
    # Perturb both coordinates away from symmetry planes, vertices and seams.
    samples = np.arange(shape[0]) + .500071
    for y, z in np.ndindex(*shape[1:]):
        for jitter in (1., -2., 4.):
            start = Vector((-1., y + .5 + .000137*jitter, z + .5 - .000211*jitter))
            cuts = []
            for _ in range(1024):
                pt = tree.ray_cast(start, axis)[0]
                if pt is None:
                    break
                cuts.append(pt.x)
                start.x = pt.x + 2e-5
            else:
                raise ValueError("FEM 射线交点过多，请检查网格重叠")
            if len(cuts) % 2 == 0:
                occupied[:, y, z] = np.searchsorted(cuts, samples) % 2
                break
        else:
            raise ValueError("FEM 体积边界异常，请检查重叠面或调整分辨率")
    if not occupied.any():
        raise ValueError("FEM 未找到实体内部，请提高分辨率或检查模型厚度")
    return occupied


def _barycentric(x, tri, points):
    """Compute barycentric coordinates at the precomputed ray hits."""
    a, b, c = x[tri].transpose(1, 0, 2)
    ab, ac, ap = b - a, c - a, points - a
    normal = np.cross(ab, ac)
    area = np.einsum("ij,ij->i", normal, normal)
    u = np.einsum("ij,ij->i", np.cross(ap, ac), normal) / area
    v = np.einsum("ij,ij->i", np.cross(ab, ap), normal) / area
    weights = np.column_stack((1. - u - v, u, v)).clip(0., 1.)
    return weights / weights.sum(axis=1, keepdims=True)


def _bindings(tree, x, tri, nodes, cells, corners):
    """Embed each volume node on a chord of its incident solid.

    A line through an interior cell center and its corner has two surface hits.
    The linear combination of these (barycentrically embedded) endpoints
    reproduces affine poses, unlike nearest-surface skin weights. Boundary
    corners may be just outside and need limited *geometric* extrapolation;
    material properties instead use a convex combination.
    """
    n = len(nodes)
    # Find one incident solid voxel per corner. Vary the offset slightly so
    # the chord does not run precisely along edges of triangulated quads.
    incident = np.zeros(n, np.int32)
    np.maximum.at(incident, corners.ravel(), np.repeat(np.arange(len(cells)), 8))
    faces = np.empty((2, n), np.int32)
    hits = np.empty((2, n, 3))
    t = np.zeros((n, 1))
    for i, q in enumerate(nodes):
        pos = Vector(q)
        point, _, face, dist = tree.find_nearest(pos)
        if point is None:
            raise ValueError("FEM 未找到最近表面，请清理网格")
        if dist < 1.e-5:
            hits[:, i], faces[:, i] = point, face
            continue
        center = Vector(cells[incident[i]])
        for jitter in ((.500071, .500137, .499789), (.472, .543, .528), (.58, .44, .49)):
            start = center + Vector(jitter)
            ray = pos - start
            length = ray.length
            ray.normalize()
            p, _, a, da = tree.ray_cast(start, ray)
            r, _, b, db = tree.ray_cast(start, -ray)
            if p is not None and r is not None and da + db > 1.e-4:
                f = (da - length) / (da + db)
                if f < -.05:
                    # A grazing chord can be very short. Try the chord normal
                    # to the nearest face to limit boundary extrapolation.
                    inward = (point - pos).normalized()
                    hit, _, far_face, _ = tree.ray_cast(point + inward * 1.e-4, inward)
                    if hit is not None and (hit - point).length > dist / -f:
                        p, a, r, b = point, face, hit, far_face
                        f = -dist / (hit - point).length
                    if f < -1.:
                        continue
                hits[0, i], hits[1, i] = p, r
                faces[0, i], faces[1, i] = a, b
                t[i] = f
                break
        else:
            raise ValueError("FEM 局部厚度不足，请提高分辨率或简化薄层")
    ends = tri[faces]
    bary = _barycentric(x, ends.reshape(-1, 3), hits.reshape(-1, 3)).reshape(2, n, 3)
    ids = np.column_stack((ends[0], ends[1])).astype(np.int32)

    def weights(f):
        return np.column_stack((bary[0] * (1.-f), bary[1] * f)).astype(np.float32)

    return ids, weights(t), weights(t.clip(0., 1.))


def _embed(x, cells, corners, shape):
    """Piecewise-linear tetrahedral shape functions for each surface vertex."""
    lookup = np.full(shape, -1, np.int32)
    lookup[tuple(cells.T)] = np.arange(len(cells))
    grid = np.minimum(np.floor(x).astype(np.int32), shape - 1)
    host = lookup[tuple(grid.T)]
    missing = host < 0
    if missing.any():
        # A curved surface may run through a cell whose center lies outside.
        # Pick the nearest solid-cell center to the actual surface vertex.
        tree = KDTree(len(cells))
        for i, coord in enumerate(cells):
            tree.insert(coord, i)
        tree.balance()
        host[missing] = np.fromiter((tree.find(p)[1] for p in x[missing] - .5),
                                    dtype=np.int32, count=int(missing.sum()))
    # Ordered fractional coordinates select the tetrahedron incident to
    # (0,0,0) and (1,1,1). Allow one full cell of extrapolation to cover
    # sharp tips, but still bound the response of under-resolved features.
    frac = np.clip(x - cells[host], -1., 2.)
    order = np.argsort(-frac, axis=1)
    a, b, c = np.take_along_axis(frac, order, axis=1).T
    steps = np.array([4, 2, 1])[order]
    ids = np.column_stack((corners[host, 0], corners[host, steps[:, 0]],
                           corners[host, 7 - steps[:, 2]], corners[host, 7]))
    weights = np.column_stack((1.-a, a-b, b-c, c))
    return ids.astype(np.int32), weights.astype(np.float32)


class TetMesh:
    def __init__(self, rest, triangles, resolution):
        try:
            self._create(np.asarray(rest, np.float64), np.asarray(triangles), resolution)
        except MemoryError as exc:
            raise ValueError("FEM 建网内存不足，请降低分辨率或简化模型") from exc

    def _create(self, x, tri, resolution):
        _validate(x, tri, resolution)
        origin, span = x.min(axis=0), np.ptp(x, axis=0)
        shape = np.maximum(1, np.rint(resolution * span / span.max()).astype(np.int32))
        pitch = span / shape
        x = (x - origin) / pitch
        tree = BVHTree.FromPolygons(x, tri, all_triangles=True)
        cells = np.argwhere(_voxelize(tree, shape)).astype(np.int32)
        coords = cells[:, None] + _CORNERS
        linear = np.ravel_multi_index(tuple(coords.transpose(2, 0, 1)), shape + 1)
        unique, inverse = np.unique(linear, return_inverse=True)
        nodes = np.column_stack(np.unravel_index(unique, shape + 1))
        corners = inverse.reshape(-1, 8).astype(np.int32)
        self.rest = np.ascontiguousarray(nodes * pitch + origin, dtype=np.float32)
        self.tets = np.ascontiguousarray(corners[:, _SPLIT].reshape(-1, 4), dtype=np.int32)
        self.boundary = np.bincount(corners.ravel(), minlength=len(nodes)) < 8
        self._src, self._position, self._scalar = _bindings(tree, x, tri, nodes, cells, corners)
        self._node, self._weights = _embed(x, cells, corners, shape)
        # Affine extrapolation is correct for the moving rest pose, but the two
        # independent embeddings are not an adjoint pair for dynamic feedback.
        # Use a single nonnegative boundary stencil B for corrections and its
        # mass-normalized transpose for the reverse transfer.
        w = np.maximum(self._weights, 0.) * self.boundary[self._node]
        self._blend = w / np.maximum(w.sum(axis=1, keepdims=True), 1.e-8)
        self._support = np.bincount(self._node.ravel(), self._blend.ravel(), minlength=len(nodes))
        self._gather = np.asarray(self._blend / np.maximum(self._support[self._node], 1.e-8),
                                  dtype=np.float32)

    def boundary_motion(self, displacement):
        """Average surface offsets on supported boundary nodes, not absolute poses."""
        return np.column_stack([
            np.bincount(self._node.ravel(), (self._gather * axis[:, None]).ravel(),
                        minlength=len(self.rest)) for axis in displacement.T
        ]).astype(np.float32)

    def boundary_correction(self, correction):
        return np.einsum("ij,ijk->ik", self._blend, correction[self._node])

    def sample(self, surface_values):
        """Map animated positions or scalar weights to the proxy nodes."""
        a = np.asarray(surface_values, dtype=np.float32)
        n = len(self._node)
        if a.shape == (n,):
            return np.einsum("ij,ij->i", self._scalar, a[self._src])
        if a.shape == (n, 3):
            return np.einsum("ij,ijk->ik", self._position, a[self._src])
        raise ValueError("FEM 输入大小与源网格不匹配")

    def scatter(self, delta_nodes):
        """Interpolate FEM nodal corrections to the surface."""
        a = np.asarray(delta_nodes, dtype=np.float32)
        if a.shape != self.rest.shape:
            raise ValueError("FEM 位移大小与体网格不匹配")
        return np.einsum("ij,ijk->ik", self._weights, a[self._node])
