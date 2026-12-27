"""Deterministic, non-overlapping distance constraints for evaluated meshes."""

import numpy as np


def _faces(indices, width, n):
    faces = np.asarray(indices, dtype=np.int64).reshape(-1, width)
    if faces.size and (faces.min() < 0 or faces.max() >= n):
        raise ValueError("网格顶点索引越界，请重新开始模拟")
    # Ignore degenerate faces and self-edges rather than creating zero spans.
    ordered = np.sort(faces, axis=1)
    return faces[np.all(ordered[:, 1:] != ordered[:, :-1], axis=1)]


def _keys(a, b, n):
    # Encode an undirected pair as one 64-bit key. No dense V x V table.
    return np.minimum(a, b) * n + np.maximum(a, b)


def _incidence(faces, structural, n):
    """Group face sides by edge, aligning the far corners by endpoint ID."""
    a = faces.ravel()
    b = np.roll(faces, -1, axis=1).ravel()
    left = np.roll(faces, 1, axis=1).ravel()
    keys = _keys(a, b, n)
    order = keys.argsort(kind="stable")
    keys = keys[order]
    first = keys.searchsorted(structural)
    count = keys.searchsorted(structural, side="right") - first
    if faces.shape[1] == 3:
        return first, count, keys, left[order]
    right = np.roll(faces, -2, axis=1).ravel()
    return first, count, np.where(a < b, left, right)[order], np.where(a < b, right, left)[order]


def build_constraints(vertex_count, edges, triangles, quads):
    """Return sorted (stretch, shear, bend) arrays, each shaped (N, 2).

    'triangles' includes Blender's triangulation of quads and n-gons.
    'quads' contains original four-corner faces in loop order. Bends are
    two-hop distances across shared edges, not dihedral-angle constraints.
    """
    n = int(vertex_count)
    e = _faces(edges, 2, n)
    t = _faces(triangles, 3, n)
    q = _faces(quads, 4, n)
    stretch = np.unique(_keys(e[:, 0], e[:, 1], n))
    ti, nt, sides, opposite = _incidence(t, stretch, n)
    qi, nq, left, right = _incidence(q, stretch, n)

    # Include both diagonals for quads to avoid bias from viewport tessellation.
    diagonals = _keys(q[:, :2], q[:, 2:], n).ravel()
    shear = np.setdiff1d(np.unique(np.concatenate((sides, diagonals))),
                         stretch, assume_unique=True)

    # Only pair faces across manifold edges. An interior quad edge gives
    # one collinear span per endpoint on a regular rectangular grid.
    tri = ti[(nt == 2) & (nq == 0)]
    quad = qi[(nq == 2) & (nt <= 2)]
    bends = [_keys(opposite[tri], opposite[tri + 1], n),
             _keys(left[quad], left[quad + 1], n),
             _keys(right[quad], right[quad + 1], n)]

    # At a triangle/quad transition, ignore the tessellated half of the
    # quad and connect the actual triangle apex to both far quad corners.
    mixed = (nt == 2) & (nq == 1)
    i, j = ti[mixed], qi[mixed]
    apex = opposite[i]
    apex = np.where((apex == left[j]) | (apex == right[j]), opposite[i + 1], apex)
    bends.extend((_keys(apex, left[j], n), _keys(apex, right[j], n)))
    bend = np.setdiff1d(np.unique(np.concatenate(bends)),
                        np.concatenate((stretch, shear)), assume_unique=True)

    def unpack(keys):
        pairs = np.column_stack(np.divmod(keys, max(1, n))).astype(np.intp, copy=False)
        return pairs[pairs[:, 0] != pairs[:, 1]]

    return unpack(stretch), unpack(shear), unpack(bend)
