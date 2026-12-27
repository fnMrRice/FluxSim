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


def _array(data, shape, label):
    a = np.asarray(data, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"请检查{label}，需要 {shape} 的有限数值")
    return a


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
        u, s, vt = np.linalg.svd(local.T @ current)
        if s[1] <= 1.e-6*eig[1]:
            raise ValueError(f"选区在第 {f+1} 个采样帧退化")
        if np.linalg.det(u @ vt) < 0.:
            u[:, -1] *= -1.
        axes[f] = u @ vt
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
    face = n*n
    if frames*face*(layers+1) > 4000000:
        raise ValueError("请减少帧数或降低代理分辨率")
    gravity = _array(gravity, (3,), "重力")
    weights = _array(weights, (count,), "顶点权重")
    normals = _array(normals, (count, 3), "法线")
    ids = np.flatnonzero(weights > 0.)
    if len(ids) < 3 or weights.min() < 0. or weights.max() > 1.:
        raise ValueError("顶点权重应在 0 至 1 之间，至少选中三个顶点")
    if rigidity is not None:
        rigidity = _array(rigidity, (count,), "局部刚度")[ids]
        if rigidity.min() < .1 or rigidity.max() > 4.:
            raise ValueError("局部刚度倍率应在 0.1 至 4 之间")
    grip = np.asarray(grip, dtype=np.float64)
    if grip.ndim == 0:
        grip = np.full(frames, grip)
    grip = _array(grip, (frames,), "牵引强度")
    if grip.min() < 0. or grip.max() > 1.e10 or np.linalg.norm(gravity) > 1.e4:
        raise ValueError("请检查重力与牵引强度")
    if handle is not None:
        handle = _array(handle, (frames, 3), "牵引位置")
        if np.abs(handle).max() > 1.e7:
            raise ValueError("请检查牵引位置与场景单位")

    local, centers, axes = _frames(points, ids, normals[ids])
    rest, tets, fixed, pixel, step, scale = _patch(local, depth, n, layers, rigidity)
    profile = np.ones(layers)
    profile[0], profile[-1] = surface, foundation
    shear = np.repeat(profile*mu, len(tets)//layers)
    volume = np.full(len(tets), bulk, dtype=np.float64)
    shear *= scale
    volume *= scale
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
        dist = np.linalg.norm(rest[:face]-anchor[0], axis=1)
        area = step.prod()*np.exp(-.5*(dist/radius)**2)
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
