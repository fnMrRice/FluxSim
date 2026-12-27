"""Two-sided surface self contact and inter-body coupling (Warp CPU / CUDA).

Swept point/triangle bounds, one-ring exclusion, closest-feature distances and
a signed crossing check. Corrections are read from a frozen iteration and
reduced atomically before being applied, so contact pairs may share vertices.
"""
import numpy as np
import warp as wp


@wp.func
def _inside(w: wp.vec3):
    return w[0] >= -1.e-6 and w[1] >= -1.e-6 and w[2] >= -1.e-6


@wp.func
def _snap(w: wp.vec3):
    # A roundoff-sized edge weight must not add one full Jacobi contact
    # to a neighboring vertex. Fused GPU math otherwise differs at seams.
    snapped = w
    for k in range(3):
        if w[k] < 1.e-6:
            snapped[k] = 0.0
    return snapped / (snapped[0] + snapped[1] + snapped[2])


@wp.func
def _plane_weights(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    # Orthogonal projection in the triangle plane. Negative means outside.
    u = b - a
    v = c - a
    n = wp.cross(u, v)
    denom = wp.dot(n, n)
    if denom < 1.0e-24:
        return wp.vec3(-1.0)
    beta = wp.dot(wp.cross(p - a, v), n) / denom
    gamma = wp.dot(wp.cross(u, p - a), n) / denom
    return wp.vec3(1.0 - beta - gamma, beta, gamma)


@wp.func
def _edge_factor(p: wp.vec3, a: wp.vec3, b: wp.vec3):
    edge = b - a
    return wp.clamp(wp.dot(p - a, edge) / wp.max(wp.dot(edge, edge), 1.e-20), 0.0, 1.0)


@wp.func
def _closest(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    w = _plane_weights(p, a, b, c)
    if _inside(w):
        return w
    ab = _edge_factor(p, a, b)
    bc = _edge_factor(p, b, c)
    ca = _edge_factor(p, c, a)
    dab = wp.length_sq(p - wp.lerp(a, b, ab))
    dbc = wp.length_sq(p - wp.lerp(b, c, bc))
    dca = wp.length_sq(p - wp.lerp(c, a, ca))
    if dab <= dbc and dab <= dca:
        return wp.vec3(1.0 - ab, ab, 0.0)
    if dbc <= dca:
        return wp.vec3(0.0, 1.0 - bc, bc)
    return wp.vec3(ca, 0.0, 1.0 - ca)


@wp.func
def _near(i: int, tri: wp.vec3i, starts: wp.array[int], neighbors: wp.array[int]):
    if i == tri[0] or i == tri[1] or i == tri[2]:
        return True
    for k in range(starts[i], starts[i + 1]):
        j = neighbors[k]
        if j == tri[0] or j == tri[1] or j == tri[2]:
            return True
    return False


@wp.kernel(enable_backward=False)
def _bounds(x: wp.array[wp.vec3], old: wp.array[wp.vec3], faces: wp.array[wp.vec3i],
            owner: wp.array[int], params: wp.array[wp.vec4], lo: wp.array[wp.vec3],
            hi: wp.array[wp.vec3]):
    f = wp.tid()
    tri = faces[f]
    r = wp.vec3(params[owner[tri[0]]][0])
    mn = wp.min(x[tri[0]], old[tri[0]])
    mx = wp.max(x[tri[0]], old[tri[0]])
    for t in range(1, 3):
        j = tri[t]
        mn = wp.min(mn, wp.min(x[j], old[j]))
        mx = wp.max(mx, wp.max(x[j], old[j]))
    lo[f] = mn - r
    hi[f] = mx + r


@wp.func
def _accumulate(delta: wp.array[wp.vec3], count: wp.array[int],
                idx: int, mass_grad: float, correction: wp.vec3):
    if mass_grad != 0.0:
        wp.atomic_add(delta, idx, mass_grad * correction)
        wp.atomic_add(count, idx, 1)


@wp.func
def _contact(i: int, tri: wp.vec3i, x: wp.array[wp.vec3], old: wp.array[wp.vec3],
             inv: wp.array[float], distance: float, friction: float,
             delta: wp.array[wp.vec3], count: wp.array[int]):
    a = tri[0]
    b = tri[1]
    c = tri[2]
    p = x[i]
    cross = wp.cross(x[b] - x[a], x[c] - x[a])
    if wp.length_sq(cross) < 1.0e-24:
        return
    n = wp.normalize(cross)
    n_old = wp.normalize(wp.cross(old[b] - old[a], old[c] - old[a]))
    before = wp.dot(old[i] - old[a], n_old)
    now = wp.dot(p - x[a], n)
    w = _snap(_closest(p, x[a], x[b], x[c]))
    diff = (p - x[a]) * w[0] + (p - x[b]) * w[1] + (p - x[c]) * w[2]
    gap = wp.length(diff)
    if gap > 1.e-7:
        n = diff / gap
    elif wp.abs(before) <= 1.e-7:
        # Exactly coincident overlays carry no previous side information.
        # Break reciprocal ties by vertex order and a canonical orientation.
        axis = int(0)
        if wp.abs(n[1]) > wp.abs(n[axis]):
            axis = 1
        if wp.abs(n[2]) > wp.abs(n[axis]):
            axis = 2
        if (i > a) != (n[axis] > 0.0):
            n = -n
    elif before < 0.0:
        n = -n

    # For linearly translating faces, the signed-distance zero is exact.
    # Interpolating for rotating/deforming faces is approximate, not full CCD.
    if before * now < 0.0:
        t = before / (before - now)
        hit = _plane_weights(wp.lerp(old[i], p, t), wp.lerp(old[a], x[a], t),
                             wp.lerp(old[b], x[b], t), wp.lerp(old[c], x[c], t))
        if _inside(hit):
            w = _snap(hit)
            n = wp.normalize(cross)
            if before < 0.0:
                n = -n
            gap = -wp.abs(now)
    if gap >= distance:
        return

    # Gradients 1, -w0, -w1, -w2 along n. A pinned query vertex still
    # displaces the opposing triangle. Avoid excessive impulses when the
    # only movable vertex has near-zero barycentric weight.
    wi = inv[i]
    wa = inv[a] * w[0]
    wb = inv[b] * w[1]
    wc = inv[c] * w[2]
    denom = wi + wa * w[0] + wb * w[1] + wc * w[2]
    denom = wp.max(denom, wp.max(wa, wp.max(wb, wc)) * 0.5)
    if denom <= 0.0:
        return
    depth = distance - gap
    move = p - old[i] - (w[0] * (x[a] - old[a]) + w[1] * (x[b] - old[b])
                         + w[2] * (x[c] - old[c]))
    slip = move - n * wp.dot(move, n)
    tangent = wp.min(1.0, friction * depth / wp.max(wp.length(slip), 1.e-12))
    correction = (n * depth - tangent * slip) / denom
    _accumulate(delta, count, i, wi, correction)
    _accumulate(delta, count, a, -wa, correction)
    _accumulate(delta, count, b, -wb, correction)
    _accumulate(delta, count, c, -wc, correction)


@wp.kernel(enable_backward=False)
def _query(tree: wp.uint64, x: wp.array[wp.vec3], old: wp.array[wp.vec3],
           inv: wp.array[float], faces: wp.array[wp.vec3i], owner: wp.array[int],
           starts: wp.array[int], neighbors: wp.array[int], params: wp.array[wp.vec4],
           delta: wp.array[wp.vec3], count: wp.array[int]):
    i = wp.tid()
    body = owner[i]
    s = params[body]
    if s[2] == 0.0 and s[3] == 0.0:
        return
    r = wp.vec3(s[0])
    query = wp.bvh_query_aabb(tree, wp.min(x[i], old[i]) - r, wp.max(x[i], old[i]) + r)
    f = int(0)
    while wp.bvh_query_next(query, f):
        tri = faces[f]
        other = owner[tri[0]]
        o = params[other]
        if body == other:
            if s[2] == 0.0 or _near(i, tri, starts, neighbors):
                continue
        elif s[3] == 0.0 or o[3] == 0.0:
            continue
        _contact(i, tri, x, old, inv, s[0] + o[0], (s[1] + o[1]) * 0.5, delta, count)


@wp.kernel(enable_backward=False)
def _apply(x: wp.array[wp.vec3], delta: wp.array[wp.vec3], count: wp.array[int]):
    i = wp.tid()
    if count[i] > 0:
        x[i] = x[i] + delta[i] / float(count[i])


class SurfaceContacts:
    """One persistent, refittable BVH for the participating surfaces."""

    def __init__(self, triangles, adjacency, device='cpu'):
        if len(triangles) != len(adjacency):
            raise ValueError("碰撞网格组数不匹配")
        self._faces = [np.ascontiguousarray(a, np.int32).reshape(-1, 3) for a in triangles]
        self._edges = [np.ascontiguousarray(a, np.int32).reshape(-1, 2) for a in adjacency]
        self._device = wp.get_device(device)
        self._stream = wp.Stream(self._device) if self._device.is_cuda else None
        self._sizes = None
        self._bvh = None
        self._graph = None
        self._graph_steps = 0

    def _allocate(self, sizes):
        n = sum(sizes)
        starts = np.cumsum([0, *sizes[:-1]], dtype=np.int32)
        for count, faces, edges in zip(sizes, self._faces, self._edges):
            for a in (faces, edges):
                if a.size and (a.min() < 0 or a.max() >= count):
                    raise ValueError("碰撞顶点索引越界")
        faces = np.concatenate([f + offset for f, offset in zip(self._faces, starts)])
        edges = np.concatenate([e + offset for e, offset in zip(self._edges, starts)])
        # CSR one-ring includes triangulation diagonals. No dense adjacency matrix.
        links = np.concatenate([edges, faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)]])
        links = np.concatenate([links, links[:, ::-1]])
        codes = np.unique(links[:, 0].astype(np.int64) * n + links[:, 1])
        src, dst = np.divmod(codes, n)
        offsets = np.zeros(n + 1, np.int32)
        np.cumsum(np.bincount(src, minlength=n), out=offsets[1:])
        owners = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
        dev = self._device
        self._graph_data = (wp.array(faces, dtype=wp.vec3i, device=dev),
                            wp.array(owners, dtype=wp.int32, device=dev),
                            wp.array(offsets, dtype=wp.int32, device=dev),
                            wp.array(dst.astype(np.int32), dtype=wp.int32, device=dev))
        specs = ((n, wp.vec3), (n, wp.vec3), (n, wp.float32), (len(sizes), wp.vec4))
        self._host = [wp.empty(length, dtype=dtype, device='cpu', pinned=dev.is_cuda)
                      for length, dtype in specs]
        self._views = [a.numpy() for a in self._host]
        self._data = ([wp.empty(length, dtype=dtype, device=dev) for length, dtype in specs]
                      if dev.is_cuda else self._host)
        self._lo = wp.empty(len(faces), dtype=wp.vec3, device=dev)
        self._hi = wp.empty_like(self._lo)
        self._delta = wp.empty(n, dtype=wp.vec3, device=dev)
        self._count = wp.empty(n, dtype=wp.int32, device=dev)
        self._slices = [slice(int(i), int(i) + length) for i, length in zip(starts, sizes)]
        self._sizes = sizes

    def _sweep(self, iterations):
        x, old, inv, params = self._data
        faces, owner, starts, neighbors = self._graph_data
        dev = self._device
        if dev.is_cuda:
            for dst, src in zip(self._data, self._host):
                wp.copy(dst, src)
        for _ in range(iterations):
            wp.launch(_bounds, dim=len(faces), device=dev,
                      inputs=[x, old, faces, owner, params, self._lo, self._hi])
            if self._bvh is None:
                self._bvh = wp.Bvh(self._lo, self._hi)
            else:
                self._bvh.refit()
            self._delta.zero_()
            self._count.zero_()
            wp.launch(_query, dim=len(x), device=dev,
                      inputs=[self._bvh.id, x, old, inv, faces, owner, starts, neighbors,
                              params, self._delta, self._count])
            wp.launch(_apply, dim=len(x), device=dev, inputs=[x, self._delta, self._count])
        if dev.is_cuda:
            wp.copy(self._host[0], x)

    def _solve(self, iterations):
        # The first pass builds the tree from valid, nonempty bounds. Later
        # calls only refit the tree and can replay entirely on the device.
        if self._bvh is None:
            self._sweep(iterations)
        else:
            if self._graph is None or self._graph_steps != iterations:
                with wp.ScopedCapture(device=self._device, stream=self._stream,
                                      force_module_load=False) as capture:
                    self._sweep(iterations)
                self._graph = capture.graph
                self._graph_steps = iterations
            wp.capture_launch(self._graph, stream=self._stream)
        if self._device.is_cuda:
            wp.synchronize_stream(self._stream)

    def project(self, xs, previous, weights, self_flags, mutual_flags, radii, frictions, iterations):
        """Update surface positions in-place; all inputs ordered as in the constructor."""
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
        with wp.ScopedStream(self._stream):
            if self._sizes is None:
                self._allocate(sizes)
            x, old, inv, params = self._views
            for i, span in enumerate(self._slices):
                if (xs[i].shape != x[span].shape or previous[i].shape != old[span].shape or
                        weights[i].shape != inv[span].shape):
                    raise ValueError("碰撞数据尺寸不匹配")
                x[span] = xs[i]
                old[span] = previous[i]
                inv[span] = weights[i]
                params[i] = (radii[i], frictions[i], self_flags[i], mutual_flags[i])
            self._solve(iterations)
            for pos, span in zip(xs, self._slices):
                pos[:] = x[span]
