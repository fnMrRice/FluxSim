"""One connected skin patch: animated world samples -> local XPBD -> world deltas (SI)."""
import ctypes as ct
from itertools import permutations, product
from pathlib import Path

import numpy as np

_DLL = None


def release():
    # On Windows a loaded DLL prevents an in-place extension upgrade.
    global _DLL
    if _DLL is not None:
        import _ctypes
        _ctypes.FreeLibrary(_DLL._handle)
        _DLL = None


def _kernel():
    global _DLL
    if _DLL is not None:
        return _DLL.tissue_xpbd
    folder = Path(__file__).resolve().parent
    dll = folder / "tissue_xpbd.dll"
    if (not dll.is_file() and (folder.parent / "native/tissue_xpbd.cpp").is_file()
            and (folder.parent / "tools/package.py").is_file()):
        dll = folder.parent / "build" / dll.name
    try:
        lib = ct.CDLL(str(dll))
        fn = lib.tissue_xpbd
    except (AttributeError, OSError) as exc:
        raise RuntimeError("请检查插件中的 tissue_xpbd.dll") from exc
    flags = ('C_CONTIGUOUS', 'ALIGNED')
    real = np.ctypeslib.ndpointer(np.float64, flags=flags)
    index = np.ctypeslib.ndpointer(np.int32, flags=flags)
    fn.argtypes = ([ct.c_int]*5 + [ct.c_double]*3 +
                   [real, index, real, real, index, real, real, real, real, real])
    fn.restype = ct.c_int
    _DLL = lib
    return fn


def _step_kernel(contact):
    batch = _kernel()
    try:
        fn = _DLL.tissue_xpbd_contact_step if contact else _DLL.tissue_xpbd_step
    except AttributeError as exc:
        raise RuntimeError("请更新插件中的 tissue_xpbd.dll") from exc
    if fn.argtypes is None:
        fn.argtypes = [*batch.argtypes, batch.argtypes[-1]]
        fn.restype = ct.c_int
    return fn


def _controlled_kernel():
    base = _step_kernel(False)
    fn = _DLL.tissue_xpbd_controls_step
    if fn.argtypes is None:
        real = base.argtypes[-1]
        fn.argtypes = [*base.argtypes, ct.c_int, ct.c_int, real, real, real, real, real]
        fn.restype = ct.c_int
    return fn


def _grid_controls(width, pixel, values, count):
    """Fit mass, animated-goal and edge weights to the same grid as the FEM patch."""
    grid = np.indices((width, width))[::-1].reshape(2, -1).T
    total = np.zeros((len(grid), 1))
    fitted = np.zeros((len(grid), 3))
    for start in range(0, len(pixel), 2048):
        blk = slice(start, start+2048)
        diff = grid[:, None] - pixel[blk]
        w = np.exp(-.5*np.einsum('ijk,ijk->ij', diff, diff))
        total += w.sum(axis=1, keepdims=True)
        fitted += w @ values[blk]
    fields = np.zeros((count, 6))
    fields[:, :3] = np.tile(fitted/total, (count//len(grid), 1))
    fields[:, 1:3] = np.clip(fields[:, 1:3], 0., 1.)
    return fields


def _array(data, shape, label):
    a = np.asarray(data, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"请检查{label}，需要 {shape} 的有限数值")
    return a


def _rotation(local, current, minimum):
    u, s, vt = np.linalg.svd(local.T @ current)
    if s[1] <= minimum:
        raise ValueError("选区在当前帧退化")
    if np.linalg.det(u @ vt) < 0.:
        u[:, -1] *= -1.
    return u @ vt


def _frames(points, ids, normals):
    """Pick two principal tangents on the first frame; follow by proper rigid fits."""
    centers = np.empty((len(points), 3))
    axes = np.empty((len(points), 3, 3))
    ref = points[0, ids].astype(np.float64)
    centers[0] = ref.mean(axis=0)
    ref -= centers[0]
    lengths = np.linalg.norm(normals, axis=1)
    if lengths.min() < 1.e-8 or not np.isfinite(lengths).all():
        raise ValueError("请修复选区内的无效法线")
    unit = normals / lengths[:, None]
    z = unit.mean(axis=0)
    if np.linalg.norm(z) < .45 or (unit @ z < 0.).mean() > .05:
        raise ValueError("请选择朝向一致的局部表面，检查法线方向")
    z /= np.linalg.norm(z)
    plane = ref - np.outer(ref @ z, z)
    eig, vectors = np.linalg.eigh(plane.T @ plane)
    if eig[1] <= .0025*eig[2]:
        raise ValueError("请扩大选区宽度，避开线状区域")
    x = vectors[:, -1]
    axes[0] = (x, np.cross(z, x), z)
    local = ref @ axes[0].T
    for f in range(1, len(points)):
        current = points[f, ids].astype(np.float64)
        centers[f] = current.mean(axis=0)
        current -= centers[f]
        axes[f] = _rotation(local, current, 1.e-6*eig[1])
    return local, centers, axes


def _patch(local, depth, n, layers, rigidity):
    # One cell of padding keeps every quadratic stencil inside the grid.
    xy = local[:, :2]
    span = np.ptp(xy, axis=0)
    if span.min() < .002 or span.max() > 2. or np.ptp(local[:, 2]) > 2.:
        raise ValueError("请检查场景单位，选区长宽应在 2 mm 至 2 m 之间")
    face = n*n
    step = span/(n-3)
    origin = xy.min(axis=0)-step
    pixel = (xy-origin)/step
    line = np.arange(n)
    grid = np.stack(np.meshgrid(line, line), axis=-1).reshape(face, 2)
    # Fit a curved sheet in grid units, limiting scratch space on dense meshes.
    h = np.zeros(face)
    count = np.zeros(face)
    field = np.zeros(face)
    for start in range(0, len(local), 2048):
        block = slice(start, start+2048)
        diff = grid[:, None]-pixel[block]
        w = np.exp(-.5*np.einsum('ijk,ijk->ij', diff, diff))
        h += w @ local[block, 2]
        if rigidity is not None:
            field += w @ rigidity[block]
        count += w.sum(axis=1)
    top = np.column_stack((origin+grid*step, h/count))
    # The same height profile on every layer preserves positive thickness.
    rest = np.tile(top, (layers+1, 1))
    rest[:, 2] -= np.repeat(np.linspace(0., depth, layers+1), face)
    ids = np.arange(len(rest), dtype=np.int32).reshape(layers+1, n, n)
    fixed = np.zeros_like(ids)
    fixed[-1] = fixed[:, (0, -1), :] = fixed[:, :, (0, -1)] = 1
    offsets = np.array([[0, a, a+b, a+b+c]
                        for a, b, c in permutations((1, n, face))], dtype=np.int32)
    base = ids[:-1, :-1, :-1].reshape(-1, 1, 1)
    tets = (base+offsets).reshape(-1, 4)
    scale = 1. if rigidity is None else (field/count)[tets % face].mean(axis=1)
    return rest, tets, fixed.ravel(), pixel, step, scale


def _embed(delta, ids, weights, pixel, motion, n):
    """Transfer only surface displacement, with a separable quadratic B-spline."""
    nearest = np.floor(pixel+.5).astype(np.intp)
    d = pixel-nearest
    w = (.5*(.5-d)**2, .75-d*d, .5*(.5+d)**2)
    base = nearest[:, 1]*n + nearest[:, 0]
    # Batch vertices rather than materializing a frames × vertices × 9 stencil.
    batch = max(1, 131072//len(delta))
    for start in range(0, len(ids), batch):
        b = slice(start, start+batch)
        buf = np.zeros((len(delta), len(ids[b]), 3))
        for i, j in product(range(3), repeat=2):
            idx = base[b]+(i-1)+n*(j-1)
            buf += motion[:, idx]*(w[i][b, 0]*w[j][b, 1])[None, :, None]
        delta[:, ids[b]] = buf*weights[ids[b], None]


def _settings(fps, mu, bulk, drag, depth, gravity, substeps, iterations, density,
              resolution, layers, inertia, surface, foundation, radius=.025):
    if not (1. <= fps <= 1000. and 0. < mu <= 1.e9 and 0. < bulk <= 1.e10
            and 0. <= drag <= 10000. and .0001 <= depth <= 1. and .0001 <= radius <= 2.):
        raise ValueError("请检查帧率、材料、厚度与牵引半径")
    if not (0. < density <= 1.e5 and 0. <= inertia <= 100. and
            0. < surface <= 100. and 0. < foundation <= 100.):
        raise ValueError("请检查密度、惯性与分层刚度")
    if not all(isinstance(v, (int, np.integer)) and 1 <= v <= 256
               for v in (substeps, iterations, resolution, layers)):
        raise ValueError("网格与解算次数应为 1 至 256 的整数")
    n, layers = int(resolution), int(layers)
    if n not in range(7, 18, 2) or not 2 <= layers <= 5:
        raise ValueError("分辨率应为 7 至 17 的奇数，深度层数应为 2 至 5")
    gravity = _array(gravity, (3,), "重力")
    if np.linalg.norm(gravity) > 1.e4:
        raise ValueError("请检查重力")
    return n, layers, gravity


def _region(count, weights, normals, rigidity):
    weights = _array(weights, (count,), "顶点权重")
    normals = _array(normals, (count, 3), "法线")
    ids = np.flatnonzero(weights > 0.)
    if len(ids) < 3 or weights.min() < 0. or weights.max() > 1.:
        raise ValueError("顶点权重应在 0 至 1 之间，至少选中三个顶点")
    if rigidity is not None:
        rigidity = _array(rigidity, (count,), "局部刚度")[ids]
        if rigidity.min() < .1 or rigidity.max() > 4.:
            raise ValueError("局部刚度倍率应在 0.1 至 4 之间")
    return ids, weights, normals[ids], rigidity


def _material(tets, layers, mu, bulk, surface, foundation, scale):
    profile = np.ones(layers)
    profile[0], profile[-1] = surface, foundation
    shear = np.repeat(profile*mu, len(tets)//layers)
    volume = np.full(len(tets), bulk, dtype=np.float64)
    shear *= scale
    volume *= scale
    return shear, volume


def _grip_area(top, spacing, anchor, radius):
    dist = np.linalg.norm(top-anchor, axis=1)
    return spacing.prod()*np.exp(-.5*(dist/radius)**2)


def solve_patch(points, weights, normals, *, fps, mu, bulk, drag, depth, gravity,
                substeps, iterations, handle=None, radius=.025, grip=0.,
                density=1000., resolution=11, layers=3, inertia=1.,
                surface=1.95, foundation=1.55, rigidity=None):
    """Return world-space offsets and per-frame (min J, max J, volume ratio)."""
    points = np.asarray(points)
    if points.ndim != 3 or points.shape[2] != 3 or points.dtype.kind not in 'fiu':
        raise ValueError("请提供逐帧的三维顶点坐标")
    frames, count, _ = points.shape
    if not (2 <= frames <= 4096 and 3 <= count <= 100000 and frames*count <= 6000000):
        raise ValueError("请检查帧范围与选区大小，最多 600 万个顶点采样")
    if not (points.min() >= -1.e7 and points.max() <= 1.e7):
        raise ValueError("请检查坐标与场景单位")
    n, layers, gravity = _settings(fps, mu, bulk, drag, depth, gravity, substeps,
                                   iterations, density, resolution, layers, inertia,
                                   surface, foundation, radius)
    face = n*n
    if frames*face*(layers+1) > 4000000:
        raise ValueError("请减少帧数或降低代理分辨率")
    ids, weights, normals, rigidity = _region(count, weights, normals, rigidity)
    grip = np.asarray(grip, dtype=np.float64)
    if grip.ndim == 0:
        grip = np.full(frames, grip)
    grip = _array(grip, (frames,), "牵引强度")
    if grip.min() < 0. or grip.max() > 1.e10:
        raise ValueError("请检查牵引强度")
    if handle is not None:
        handle = _array(handle, (frames, 3), "牵引位置")
        if np.abs(handle).max() > 1.e7:
            raise ValueError("请检查牵引位置与场景单位")

    local, centers, axes = _frames(points, ids, normals)
    rest, tets, fixed, pixel, step, scale = _patch(local, depth, n, layers, rigidity)
    shear, volume = _material(tets, layers, mu, bulk, surface, foundation, scale)
    acceleration = np.zeros_like(centers)
    if frames > 2:
        acceleration[1:-1] = np.diff(centers, n=2, axis=0)*fps**2
        acceleration[0], acceleration[-1] = acceleration[1], acceleration[-2]
    accel = np.einsum('fij,fj->fi', axes, gravity-inertia*acceleration)
    if np.abs(accel).max() > 1.e5:
        raise ValueError("请检查动画中的位置跳变")
    targets = np.broadcast_to(rest, (frames, *rest.shape)).copy()
    stiffness = np.zeros((frames, len(rest)))
    if handle is not None and grip.max() > 0.:
        # A grip follows *relative* motion, never the absolute gap to the sensor.
        anchor = np.einsum('fij,fj->fi', axes, handle-centers)
        travel = anchor-anchor[0]
        if np.abs(travel[grip > 0.]).max() > 2.:
            raise ValueError("请缩短牵引距离，或在移动前释放")
        area = _grip_area(rest[:face], step, anchor[0], radius)
        stiffness[:, :face] = grip[:, None]*area
        targets[:, :face] += travel[:, None]

    out = np.empty_like(targets)
    stats = np.empty((frames, 3))
    status = _kernel()(len(rest), len(tets), frames, substeps, iterations,
                       1./fps, density, drag, rest, tets, shear, volume, fixed,
                       np.ascontiguousarray(accel), targets, stiffness, out, stats)
    if status < 0:
        raise ValueError(f"请检查选区与材料，内核返回 {status}")
    if status:
        raise RuntimeError(f"第 {status} 个采样帧解算失败，请增加子步或降低牵引")
    motion = (out[:, :face]-rest[:face]) @ axes
    del out, targets, stiffness
    delta = np.zeros(points.shape, dtype=np.float64)
    _embed(delta, ids, weights, pixel, motion, n)
    return delta, stats


def _hits(queries, lower, upper, collider, triangles, center, axes, trace=None):
    """Lowest local Z per ray. No winding, watertightness or inside test required."""
    result = np.full(len(queries), np.inf)
    if collider is None and triangles is None:
        return result
    vertices = np.asarray(collider, dtype=np.float64)
    tri = np.asarray(triangles)
    if not vertices.size or not tri.size:
        return result
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) > 500000 or
            tri.ndim != 2 or tri.shape[1] != 3 or len(tri) > 1000000 or
            tri.dtype.kind not in 'iu' or tri.min() < 0 or tri.max() >= len(vertices) or
            not np.abs(vertices).max() <= 1.e7):
        raise ValueError("请检查碰撞网格的坐标、三角面与顶点索引")
    local = (vertices-center) @ axes.T
    lo, hi = queries.min(axis=0), queries.max(axis=0)
    lo[2], hi[2] = lower.min(), upper.max()
    if (local.max(axis=0) < lo).any() or (local.min(axis=0) > hi).any():
        return result
    # Reject distant faces before forming any ray × triangle matrix.
    x, y = queries[:, 0, None], queries[:, 1, None]
    batch = max(1, 65536//len(queries))
    for start in range(0, len(tri), 8192):
        index = tri[start:start+8192]
        faces = local[index]
        mask = ((faces.max(axis=1) >= lo) & (faces.min(axis=1) <= hi)).all(axis=1)
        faces, index = faces[mask], index[mask]
        for j in range(0, len(faces), batch):
            a, b, c = faces[j:j+batch].transpose(1, 0, 2)
            bx, by, bz = (b-a).T
            cx, cy, cz = (c-a).T
            det = bx*cy-by*cx
            ok = np.abs(det) > 1.e-14
            dx, dy = x-a[:, 0], y-a[:, 1]
            inv = np.divide(1., det, where=ok, out=np.zeros_like(det))
            u, v = (dx*cy-dy*cx)*inv, (dy*bx-dx*by)*inv
            z = a[:, 2]+u*bz+v*cz
            hit = ok & (u >= -1.e-8) & (v >= -1.e-8) & (u+v <= 1.00000001)
            hit &= (z >= lower[:, None]) & (z <= upper[:, None])
            nearest = np.min(z, axis=1, where=hit, initial=np.inf)
            if trace is not None:
                rows = np.flatnonzero(nearest < result)
                if len(rows):
                    cols = np.argmin(np.where(hit[rows], z[rows], np.inf), axis=1)
                    trace[0][rows] = index[j+cols]
                    a1, a2 = u[rows, cols], v[rows, cols]
                    trace[1][rows] = np.column_stack((1.-a1-a2, a1, a2))
            np.minimum(result, nearest, out=result)
    return result


class LivePatch:
    """Persistent local dynamics with either a mesh obstacle or a moving grip."""

    def __init__(self, points, weights, normals, *, fps, mu, bulk, drag, depth,
                 gravity, substeps, iterations, density=1000., resolution=9,
                 layers=3, inertia=1., surface=1.95, foundation=1.55, rigidity=None,
                 handle=None, radius=.025, grip=0., controls=None):
        points = np.asarray(points, dtype=np.float64)
        if (points.ndim != 2 or points.shape[1] != 3 or not 3 <= len(points) <= 100000
                or not np.abs(points).max() <= 1.e7):
            raise ValueError("请检查实时选区的顶点坐标与数量")
        n, layers, gravity = _settings(fps, mu, bulk, drag, depth, gravity, substeps,
                                       iterations, density, resolution, layers, inertia,
                                       surface, foundation, radius)
        if not 0. <= grip <= 1.e10:
            raise ValueError("请检查牵引强度")
        ids, weights, normals, rigidity = _region(len(points), weights, normals, rigidity)
        local, centers, axes = _frames(points[None], ids, normals)
        rest, tets, fixed, pixel, step, scale = _patch(local, depth, n, layers, rigidity)
        self._tets, self._fixed, self._scale = tets, fixed, scale
        self._ids, self._weights, self._pixel = ids, weights.copy(), pixel
        self._n, self._rest, self._depth = n, rest, depth
        self._configure(controls, fps, mu, bulk, drag, gravity, substeps, iterations,
                        density, layers, inertia, surface, foundation)
        self._local, self._center, self._movement = local, centers[0], None
        self._minimum = 1.e-6*np.sum(local[:, 1]**2)
        self._accel = np.tile(axes[0] @ gravity, (2, 1))
        self._targets = np.tile(rest, (2, 1, 1))
        self._stiffness = np.zeros((2, len(rest)))
        self._out = np.empty_like(self._targets)
        self._state = np.zeros_like(self._targets)
        self.stats = np.ones((2, 3))
        self.grasped = False
        self._bound = self._previous_surface = None
        self._motion = np.zeros_like(rest)
        self._grab = np.zeros((len(rest), 4))
        self._axes = axes[0]
        self._initial_axes, self._initial_center = axes[0], centers[0]
        self.steps = substeps
        self.error_mm = 0.
        if controls is not None:
            self._plastic = np.zeros((n*n, 6))
        self.contacts = 0
        self._anchor = None
        if handle is not None:
            self._anchor = self._handle(handle, centers[0], axes[0])
            self._area = _grip_area(rest[:n*n], step, self._anchor, radius)
            self._stiffness[0, :n*n] = self._area*grip
        else:
            # Pure gravity playback never needs surface-to-probe interpolation.
            self._pending_probes = (np.flatnonzero(fixed[:n*n] == 0), step)

    def _configure(self, controls, fps, mu, bulk, drag, gravity, substeps, iterations,
                   density, layers, inertia, surface, foundation):
        tets = self._tets
        shear, volume = _material(tets, layers, mu, bulk, surface, foundation, self._scale)
        self._args = (len(self._rest), len(tets), 2, substeps, iterations, 1./fps, density,
                      drag, self._rest, tets, shear, volume, self._fixed)
        self._fps, self._inertia, self._gravity = fps, inertia, gravity.copy()
        self._controls = controls
        if controls is not None:
            self._options = np.ascontiguousarray(_array(controls['options'], (24,), "解算参数"))
            samples = _array(controls['weights'], (len(self._weights), 3), "控制权重")
            self._fields = _grid_controls(self._n, self._pixel, samples[self._ids], len(self._rest))

    def retune(self, controls, **params):
        """Refresh coefficients without losing velocity, anchors or grasp history."""
        _settings(**params)
        del params['resolution'], params['depth']
        self._configure(controls, **params)
        if self._bound is not None:
            corners, bary, pos, mask, initial, offset, _, _ = self._bound
            self._bound = (corners, bary, pos, mask, initial, offset, *self._grasp_profile(initial))

    @staticmethod
    def _handle(handle, center, axes):
        pos = _array(handle, (3,), "牵引位置")
        if np.abs(pos).max() > 1.e7:
            raise ValueError("请检查牵引位置与场景单位")
        return axes @ (pos-center)

    def _grip(self, handle, center, axes, grip):
        if handle is None and grip > 0.:
            raise ValueError("请指定当前帧的牵引位置")
        travel = 0. if handle is None else self._handle(handle, center, axes)-self._anchor
        if grip > 0. and np.abs(travel).max() > 2.:
            raise ValueError("请缩短牵引距离，或在移动前释放")
        face = self._n**2
        self._targets[1, :face] = self._rest[:face]+travel
        self._stiffness[1, :face] = self._area*grip

    def _probes(self, nodes, spacing):
        # In addition to node hits, sample proxy edge and face interiors.
        taps = [(0., 0.)]
        if self._controls is None or self._controls['edge_hits']:
            taps.extend(((.3, 0.), (-.3, 0.), (0., .3), (0., -.3)))
        if self._controls and self._controls['face_hits']:
            taps.extend(product((-.35, .35), repeat=2))
        taps = np.array(taps)
        xy = (self._rest[nodes, None, :2] + taps*spacing).reshape(-1, 2)
        count = min(len(self._local), 8)
        index = np.empty((len(xy), count), np.intp)
        dist = np.empty_like(index, dtype=np.float64)
        for row, p in enumerate(xy):
            delta = (self._local[:, :2]-p)/spacing
            d2 = np.einsum('ij,ij->i', delta, delta)
            index[row] = np.argpartition(d2, count-1)[:count]
            dist[row] = d2[index[row]]
        self._covered = dist.min(axis=1) <= 1.25
        w = 1./(dist+.001)
        self._interp = w / w.sum(axis=1, keepdims=True)
        self._sample = index
        self._nodes, self._area = nodes, spacing.prod()/len(taps)
        # Use the original surface, not the smoother proxy, for contact height.
        self._offset = xy - self._sample_surface(self._local)[:, :2]
        self._node = np.repeat(nodes, len(taps))

    def _sample_surface(self, local):
        return np.einsum('ik,ikj->ij', self._interp, local[self._sample])

    def _grasp_profile(self, samples):
        radius = self._controls['grasp_radius']
        d = self._rest[self._nodes, None, :2]-samples[None, :, :2]
        w = np.exp(-.5*np.einsum('ijk,ijk->ij', d, d)/radius**2)
        falloff = w.max(axis=1)
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1.e-15)
        area = self._area*(len(self._node)//len(self._nodes))
        return w, area*self._controls['grasp_stiffness']*falloff

    def _track(self, mesh, base, active, trace, grasp):
        # Re-evaluate the SAME material points on deforming colliders. Object
        # origins do not move for PC2 animation. Compare in the patch frame.
        previous = self._previous_surface
        if previous is None or previous[0].shape != mesh.shape:
            previous = self._bound = None
        nodes = self._node[active]
        corners, bary = (a[active] for a in trace)
        if previous is not None and len(nodes) and self._options[17]:
            travel = np.einsum('ij,ijk->ik', bary, mesh[corners]-previous[0][corners])
            travel -= base[active]-previous[1][active]
            np.add.at(self._motion, nodes, travel)
            self._motion /= np.maximum(1, np.bincount(nodes, minlength=len(self._motion)))[:, None]
        self._previous_surface = mesh, base
        if not grasp:
            self._bound = None
            return
        if self._bound is None and len(nodes):
            # Only compressed samples may bind. Distribute their motion across
            # nearby surface nodes rather than pulling one vertex into a spike.
            pos = np.einsum('ij,ijk->ik', bary, mesh[corners])
            free = self._nodes
            initial = base[active]
            w, k = self._grasp_profile(initial)
            self._bound = corners, bary, pos, active.copy(), initial, self._state[0, free].copy(), w, k
        if self._bound is not None:
            corners, bary, pos, mask, initial, offset, w, k = self._bound
            now = np.einsum('ij,ijk->ik', bary, mesh[corners])
            travel = (now-pos) - (base[mask]-initial)
            # A discontinuous mesh jump is a new contact, not an elastic pull.
            if np.linalg.norm(travel, axis=1).max() > 2.*self._depth:
                self._bound = None
                return
            self._grab[self._nodes, :3] = offset + w @ travel
            self._grab[self._nodes, 3] = grasp*k
            self.grasped = True

    def _contact(self, local, center, axes, collider, triangles, margin, pressure, grasp):
        self._stiffness.fill(0.)
        self._motion.fill(0.)
        self._grab.fill(0.)
        self.grasped = False
        if pressure == 0. or (collider is None and triangles is None):
            self._bound = self._previous_surface = None
            return 0
        if self._pending_probes is not None:
            self._probes(*self._pending_probes)
            self._pending_probes = None
        base = self._sample_surface(local)
        base[:, :2] += self._offset
        probes = base + self._state[0, self._node]
        lower = base[:, 2]-np.clip(self._depth*1.2, .025, .12)
        upper = probes[:, 2]+margin
        trace = None
        if self._controls is not None and (self._options[17] or grasp):
            trace = np.empty(probes.shape, dtype=np.intp), np.empty_like(probes)
        hit = _hits(probes, lower, upper, collider, triangles, center, axes, trace)
        active = self._covered & (hit < upper)
        if trace is not None:
            self._track((np.asarray(collider)-center) @ axes.T, base, active, trace, grasp)
        else:
            self._previous_surface = self._bound = None
        # Bound compression relative to undeformed thickness, not last frame.
        target = np.maximum(hit-margin-base[:, 2], -.4*self._depth)
        nodes = self._nodes
        count = active.reshape(len(nodes), -1).sum(axis=1)
        total = np.where(active, target, 0.).reshape(len(nodes), -1).sum(axis=1)
        self._targets[:, nodes, 2] = self._rest[nodes, 2]+total/np.maximum(count, 1)
        self._stiffness[:, nodes] = pressure*self._area*count
        return int(np.count_nonzero(count))

    def _external(self, force, center, axes, time):
        if force is None:
            self._fields[:, 3:] = 0.
            return
        n = self._n
        face = n*n
        p = self._rest[:face] + self._state[0, :face]
        world = p @ axes + center
        v = (p @ (axes-self._axes) + (center-self._center))*self._fps
        v += self._state[1, :face] @ axes
        dy, dx = np.gradient(world.reshape(n, n, 3), axis=(0, 1))
        normal = np.cross(dx, dy).reshape(-1, 3)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1.e-12)
        a = _array(force(world, v, normal, time), (face, 3), "外力")
        self._fields[:face, 3:] = a @ axes.T

    def _controlled_step(self, contact, hits):
        # Trials must start with identical state, including plastic rest lengths.
        fn = _controlled_kernel()
        cfg = self._controls
        auto = cfg['auto']
        steps = cfg['minimum'] if auto else self._args[3]
        limit = cfg['maximum'] if auto else steps
        threshold = cfg['tolerance'] * (1.+cfg['fuzzy']*.1 if hits else 1.)
        self.error_mm = 0.
        previous = None
        while True:
            state = self._state.copy() if auto else self._state
            plastic = self._plastic.copy() if auto else self._plastic
            status = fn(*self._args[:3], steps, *self._args[4:], self._accel,
                        self._targets, self._stiffness, self._out, self.stats,
                        state, int(contact), self._n, self._options, self._fields, plastic,
                        self._motion, self._grab)
            if status < 0:
                return status
            self.steps = steps
            if previous is not None and not status:
                self.error_mm = 1000.*np.linalg.norm(state[0]-previous, axis=1).max()
                if self.error_mm <= threshold:
                    break
            if steps >= limit:
                if status:
                    return status
                break
            previous = None if status else state[0]
            steps = min(steps*2, limit)
        self._state, self._plastic = state, plastic
        return 0

    def estimate(self):
        """Best rigid transform of the proxy surface relative to frame one (SI)."""
        top = self._rest[:self._n**2]
        start = top @ self._initial_axes + self._initial_center
        end = (top + self._state[0, :len(top)]) @ self._axes + self._center
        a, b = start.mean(axis=0), end.mean(axis=0)
        rotation = _rotation(start-a, end-b, 1.e-15)
        return np.column_stack((rotation.T, b-a @ rotation))

    def step(self, points, collider=None, triangles=None, *, margin=.002, pressure=3000000.,
             handle=None, grip=0., force=None, time=0., grasp=0.):
        """Advance one sample and return only the world-space displacement."""
        if not (0. <= margin <= .5 and 0. <= pressure <= 1.e10):
            raise ValueError("请检查碰撞间距与接触刚度")
        if not 0. <= grip <= 1.e10:
            raise ValueError("请检查牵引强度")
        contact = collider is not None or triangles is not None
        if contact and (self._anchor is not None or handle is not None):
            raise ValueError("碰撞与牵引请选择其一")
        if handle is not None and self._anchor is None:
            raise ValueError("请从首帧设置牵引位置")
        points = _array(points, (len(self._weights), 3), "实时顶点坐标")
        current = points[self._ids]
        center = current.mean(axis=0)
        current -= center
        axes = _rotation(self._local, current, self._minimum)
        movement = center-self._center
        acceleration = self._gravity.copy()
        if self._movement is not None:
            acceleration -= self._inertia*self._fps**2*(movement-self._movement)
        if np.abs(acceleration).max() > 1.e5:
            raise ValueError("请检查动画中的位置跳变")
        self._accel[1] = axes @ acceleration
        if self._anchor is not None:
            self._grip(handle, center, axes, grip)
            contacts = 0
        else:
            contacts = self._contact(current @ axes.T, center, axes, collider, triangles,
                                     margin, pressure, grasp)
        if self._controls is not None:
            self._external(force, center, axes, time)
            status = self._controlled_step(contact, contacts)
        else:
            status = _step_kernel(contact)(*self._args, self._accel, self._targets,
                                           self._stiffness, self._out, self.stats, self._state)
        if status:
            raise RuntimeError(f"实时解算失败 ({status})，请增加子步或降低刚度")
        if self._anchor is not None:
            # Commit the endpoint only after XPBD accepts this frame.
            self._targets[0] = self._targets[1]
            self._stiffness[0] = self._stiffness[1]
        self.contacts = contacts
        self._center, self._movement, self._axes = center, movement, axes
        self._accel[0] = self._accel[1]
        motion = self._state[0, :self._n**2] @ axes
        delta = np.zeros((1, *points.shape))
        _embed(delta, self._ids, self._weights, self._pixel, motion[None], self._n)
        return delta[0]
