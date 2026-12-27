"""Persistent spatial hash and two-way surface solver on C++ CPU / CUDA."""
import numpy as np
from .compute import Runtime


class SurfaceContacts:
    """Couple swept surface points and triangles; exclude each point's one-ring."""

    def __init__(self, triangles, adjacency, device='cpu'):
        if len(triangles) != len(adjacency):
            raise ValueError("碰撞网格组数不匹配")
        self._faces = [np.asarray(a, np.int32).reshape(-1, 3) for a in triangles]
        self._edges = [np.asarray(a, np.int32).reshape(-1, 2) for a in adjacency]
        self._rt = Runtime(device)
        self._sizes = None

    def _allocate(self, sizes, previous):
        rt = self._rt
        n = sum(sizes)
        starts = np.cumsum([0, *sizes[:-1]], dtype=np.int32)
        for count, faces, edges in zip(sizes, self._faces, self._edges):
            for a in (faces, edges):
                if a.size and (a.min() < 0 or a.max() >= count):
                    raise ValueError("碰撞顶点索引越界")
        faces = np.concatenate([f + offset for f, offset in zip(self._faces, starts)])
        edges = np.concatenate([e + offset for e, offset in zip(self._edges, starts)])
        # Include triangulation diagonals, even when the mesh has no explicit edges.
        sides = np.concatenate([faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)]])
        links = np.concatenate([edges, sides, edges[:, ::-1], sides[:, ::-1]])
        codes = np.unique(links[:, 0].astype(np.int64) * n + links[:, 1])
        src, dst = np.divmod(codes, n)
        offsets = np.zeros(n + 1, np.int32)
        np.cumsum(np.bincount(src, minlength=n), out=offsets[1:])
        owners = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
        self._mesh = (rt.array(faces), rt.array(owners), rt.array(offsets),
                      rt.array(dst.astype(np.int32)))
        # Use a robust typical edge length. Outlier faces are covered by a
        # separate bounded traversal instead of changing the entire grid.
        samples = sides[::max(1, len(sides) // 4096)]
        coords = np.concatenate(previous)
        lengths = np.linalg.norm(coords[samples[:, 0]] - coords[samples[:, 1]], axis=1)
        self._edge_size = float(np.median(lengths))
        self._slices = [slice(int(i), int(i) + length) for i, length in zip(starts, sizes)]
        self._n, self._m = n, len(faces)
        self._host = (np.empty((n, 3), np.float32), np.empty((n, 3), np.float32),
                      np.empty(n, np.float32), np.empty((len(sizes), 4), np.float32))
        self._buffers = tuple(rt.empty(a.shape) for a in self._host)
        # One linked list per hash bucket, plus an overflow chain for extreme
        # motion. Each particle owns exactly one entry, regardless of speed.
        buckets = 1 << (2*n - 1).bit_length()
        self._mask = buckets - 1
        self._grid = (rt.empty(buckets + 1, np.int32), rt.empty(n, np.int32),
                      rt.empty((n, 4), np.int32), rt.empty(7, np.int32))
        self._delta = rt.empty((n, 3), np.uint64)
        self._count = rt.empty(n, np.int32)
        self._sizes = sizes

    def project(self, xs, previous, weights, self_flags, mutual_flags, radii, frictions, iterations):
        """Apply each Jacobi pass in place, including reaction on the opposing facet."""
        groups = (xs, previous, weights, self_flags, mutual_flags, radii, frictions)
        if any(len(group) != len(self._faces) for group in groups):
            raise ValueError("碰撞参数与网格组数不一致")
        if iterations <= 0 or not any(f.size for f in self._faces):
            return
        if not any(self_flags) and sum(bool(f) for f in mutual_flags) < 2:
            return
        sizes = tuple(map(len, xs))
        if self._sizes and sizes != self._sizes:
            raise ValueError("碰撞拓扑已变，请重新启动预览")
        for i, n in enumerate(sizes):
            if (xs[i].shape != (n, 3) or previous[i].shape != (n, 3)
                    or weights[i].shape != (n,)):
                raise ValueError("碰撞数据尺寸不匹配")
        if self._sizes is None:
            self._allocate(sizes, previous)
        pos, old, inv, params = self._host
        for i, span in enumerate(self._slices):
            pos[span], old[span], inv[span] = xs[i], previous[i], weights[i]
            params[i] = (radii[i], frictions[i], self_flags[i], mutual_flags[i])
        for buffer, source in zip(self._buffers, self._host):
            buffer.upload(source)
        max_radius = float(max(radii))
        spacing = max(1.e-6, self._edge_size, 2. * max_radius)
        x, prior = self._buffers[:2]
        launch = self._rt.launch
        for _ in range(iterations):
            self._grid[0].zero()
            self._grid[-1].zero()
            self._delta.zero()
            self._count.zero()
            launch('ct_insert', self._n, x, prior, spacing, self._mask, *self._grid)
            launch('ct_query', self._m, self._n, *self._buffers, *self._mesh,
                   spacing, max_radius, self._mask, *self._grid, self._delta, self._count)
            launch('ct_apply', self._n, x, self._delta, self._count)
        x.read(pos)
        for out, span in zip(xs, self._slices):
            out[:] = pos[span]
