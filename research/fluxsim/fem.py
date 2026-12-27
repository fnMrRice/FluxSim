"""Linear tetrahedron kinematics with nonlinear finite strain elasticity.

Per-element energy V * (mu * ||dev(Green strain)||² + K/2 * (det(F)-1)²).
Linearization at the reference pose gives isotropic elasticity with the
specified Young modulus and Poisson ratio. Coordinates are in metres.
"""
import math

import numpy as np
import warp as wp


@wp.func
def _edges(x: wp.array(dtype=wp.vec3), e: wp.vec4i):
    p = x[e[0]]
    return wp.matrix_from_cols(x[e[1]] - p, x[e[2]] - p, x[e[3]] - p)


@wp.kernel(enable_backward=False)
def _prepare(goal: wp.array(dtype=wp.vec3), ids: wp.array(dtype=wp.vec4i),
             rest: wp.array(dtype=wp.mat33), data: wp.array(dtype=wp.vec3),
             ref: wp.array(dtype=wp.mat33), inv: wp.array(dtype=wp.mat33),
             lam: wp.array(dtype=wp.vec2)):
    t = wp.tid()
    dm = _edges(goal, ids[t])
    # A collapsed or inside-out animation target is not a material reference.
    ratio = wp.determinant(dm) / data[t][0]
    if ratio < 0.01 or not wp.isfinite(ratio):
        dm = rest[t]
    ref[t] = dm
    inv[t] = wp.inverse(dm)
    lam[t] = wp.vec2(0.0)


@wp.func
def _gram(a: wp.vec3, b: wp.vec3, w: float):
    return wp.vec3(w * wp.dot(a, a), w * wp.dot(a, b), w * wp.dot(b, b))


@wp.kernel(enable_backward=False)
def _assemble(x: wp.array(dtype=wp.vec3),
              ids: wp.array(dtype=wp.vec4i), data: wp.array(dtype=wp.vec3),
              inv_mass: wp.array(dtype=wp.vec2),
              ref: wp.array(dtype=wp.mat33), inv: wp.array(dtype=wp.mat33),
              params: wp.array(dtype=wp.vec2),
              lam: wp.array(dtype=wp.vec2), delta: wp.array(dtype=wp.vec3)):
    t = wp.tid()
    e = ids[t]
    i = wp.identity(n=3, dtype=float)
    # Writing F as I + grad(displacement) avoids roundoff forces in the rest pose.
    f = i + (_edges(x, e) - ref[t]) * inv[t]
    green = (wp.transpose(f) * f - i) * 0.5
    dev = green - i * (wp.trace(green) / 3.0)
    shear = wp.sqrt(wp.ddot(dev, dev))
    j = wp.determinant(f)
    # Gradients wrt x1, x2 and x3 are rows; x0 follows by translation invariance.
    gs = inv[t] * wp.transpose(f * dev) / wp.max(shear, 1.0e-7)
    ft = wp.transpose(f)
    # Cross products, not inverse(F), keep the volume gradient defined at J=0.
    cof = wp.matrix_from_cols(wp.cross(ft[1], ft[2]), wp.cross(ft[2], ft[0]),
                              wp.cross(ft[0], ft[1]))
    if wp.ddot(cof, cof) < 1.0e-8:
        # Rank <= 1: only the pose provides a usable normal to re-open the cell.
        cof = i
    gv = inv[t] * wp.transpose(cof)
    s0 = -(gs[0] + gs[1] + gs[2])
    v0 = -(gv[0] + gv[1] + gv[2])
    w0 = inv_mass[e[0]]
    w1 = inv_mass[e[1]]
    w2 = inv_mass[e[2]]
    w3 = inv_mass[e[3]]
    # Block Jacobi: the incident-cell count in w.y bounds simultaneous updates
    # at shared vertices. w.x is the actual mass metric used for the scatter.
    g = (_gram(s0, v0, w0[1]) + _gram(gs[0], gv[0], w1[1]) +
         _gram(gs[1], gv[1], w2[1]) + _gram(gs[2], gv[2], w3[1]))
    if g[0] + g[2] == 0.0:
        return
    # alpha_s = 1/(2 mu h² V); alpha_v = 1/(K h² V). Density is factored out
    # of the inverse masses and into both compliances.
    alpha = params[0] * data[t][1]
    old = lam[t]
    rs = -shear - alpha[0] * old[0]
    rv = 1.0 - j - alpha[1] * old[1]
    a = g[0] + alpha[0]
    b = g[1]
    c = g[2] + alpha[1]
    det = wp.max(a * c - b * b, 1.0e-6 * a * c)
    dl = wp.vec2(c * rs - b * rv, a * rv - b * rs) / det
    # Repair elements that crossed through zero volume. Apply a unilateral
    # signed-volume floor independently of the elastic (compliant) response.
    repair = float(0.0)
    if j < 0.05 and g[2] > 0.0:
        repair = wp.max(0.0, (0.05 - j - g[1] * dl[0] - g[2] * dl[1]) / g[2])
    dv = dl[1] + repair
    u0 = s0 * dl[0] + v0 * dv
    u1 = gs[0] * dl[0] + gv[0] * dv
    u2 = gs[1] * dl[0] + gv[1] * dv
    u3 = gs[2] * dl[0] + gv[2] * dv
    # Trust region for near-singular gradients. Scale the whole block, not
    # individual vertices, to conserve momentum in the absence of fixed nodes.
    peak = wp.max(wp.max(wp.length(u0) * w0[1], wp.length(u1) * w1[1]),
                  wp.max(wp.length(u2) * w2[1], wp.length(u3) * w3[1]))
    step = wp.min(1.0, data[t][2] / wp.max(peak, 1.0e-12))
    lam[t] = old + dl * step
    wp.atomic_add(delta, e[0], u0 * (w0[0] * step))
    wp.atomic_add(delta, e[1], u1 * (w1[0] * step))
    wp.atomic_add(delta, e[2], u2 * (w2[0] * step))
    wp.atomic_add(delta, e[3], u3 * (w3[0] * step))


@wp.kernel(enable_backward=False)
def _apply(x: wp.array(dtype=wp.vec3), delta: wp.array(dtype=wp.vec3)):
    v = wp.tid()
    x[v] = x[v] + delta[v]
    delta[v] = wp.vec3(0.0)


class FEM:
    """Reusable tetrahedral FEM projection on Warp CPU or CUDA.

    The initial configuration defines lumped masses and quadrature volumes;
    the current pose defines the instantaneous stress-free shape.
    """
    def __init__(self, rest, tets, mobility, hardness, device):
        p = np.asarray(rest, dtype=np.float64)
        idx = np.asarray(tets)
        w = np.asarray(mobility, dtype=np.float64)
        scale = np.asarray(hardness, dtype=np.float64)
        n, m = len(p), len(idx)
        if (p.shape != (n, 3) or idx.shape != (m, 4) or not m
                or idx.dtype.kind not in 'iu' or idx.min() < 0 or idx.max() >= n
                or w.shape != (n,) or scale.shape != (n,)
                or not np.isfinite(p).all() or not np.isfinite(w).all()
                or not np.isfinite(scale).all() or scale.min() <= 0
                or w.min() < 0 or w.max() > 1):
            raise ValueError("请检查 FEM 四面体、顶点权重和局部刚度")
        idx = np.ascontiguousarray(idx, dtype=np.int32)
        edges = p[idx[:, 1:]] - p[idx[:, :1]]
        dm = edges.transpose(0, 2, 1)
        det = np.linalg.det(dm)
        size = np.linalg.norm(edges, axis=2).max(axis=1)
        if np.any(np.abs(det) <= np.maximum(size**3 * 1.e-9, 1.e-24)):
            raise ValueError("存在零体积或近共面四面体，请重新划分体积网格")
        volume = np.abs(det) / 6.
        mass = np.bincount(idx.ravel(), weights=np.repeat(volume * .25, 4), minlength=n)
        count = np.bincount(idx.ravel(), minlength=n)
        im = np.divide(w, mass, out=np.zeros(n), where=mass > 0.)
        inv_mass = np.column_stack((im, im * count))
        data = np.column_stack((det, 1. / (volume * scale[idx].mean(axis=1)), .35 * size))
        wp.init()
        self._device = d = wp.get_device(device)
        self.name = 'FEM · CUDA' if d.is_cuda else 'FEM · CPU'
        self._stream = wp.Stream(d) if d.is_cuda else None
        self._graph = None
        self._iterations = 0
        self._shape = (n, 3)
        specs = ((n, wp.vec3), (n, wp.vec3), (1, wp.vec2))
        self._host = tuple(wp.empty(k, dtype=t, device='cpu', pinned=d.is_cuda) for k, t in specs)
        self._views = tuple(a.numpy() for a in self._host)
        with wp.ScopedStream(self._stream):
            self._buffers = (tuple(wp.empty(k, dtype=t, device=d) for k, t in specs)
                             if d.is_cuda else self._host)
            x, target, params = self._buffers
            self._ids = wp.array(idx, dtype=wp.vec4i, device=d)
            self._data = wp.array(np.ascontiguousarray(data, np.float32), dtype=wp.vec3, device=d)
            self._rest = wp.array(np.ascontiguousarray(dm, np.float32), dtype=wp.mat33, device=d)
            self._mass = wp.array(np.ascontiguousarray(inv_mass, np.float32), dtype=wp.vec2, device=d)
            self._ref = wp.empty(m, dtype=wp.mat33, device=d)
            self._inv = wp.empty(m, dtype=wp.mat33, device=d)
            self._lam = wp.empty(m, dtype=wp.vec2, device=d)
            self._delta = wp.zeros(n, dtype=wp.vec3, device=d)
            init_args = [target, self._ids, self._rest, self._data, self._ref, self._inv, self._lam]
            args = [x, self._ids, self._data, self._mass, self._ref, self._inv, params,
                    self._lam, self._delta]
            self._init = wp.launch(_prepare, dim=m, inputs=init_args, device=d, record_cmd=True)
            self._solve = wp.launch(_assemble, dim=m, inputs=args, device=d, record_cmd=True)
            self._update = wp.launch(_apply, dim=n, inputs=[x, self._delta], device=d, record_cmd=True)

    def _capture(self, iterations):
        with wp.ScopedCapture(device=self._device, stream=self._stream,
                              force_module_load=False) as cap:
            if self._device.is_cuda:
                for buf, host in zip(self._buffers, self._host):
                    wp.copy(buf, host)
            self._init.launch()
            for _ in range(iterations):
                self._solve.launch()
                self._update.launch()
            if self._device.is_cuda:
                wp.copy(self._host[0], self._buffers[0])
        self._graph = cap.graph
        self._iterations = iterations

    def project(self, x, goal, h, young, poisson, density, iterations):
        """Project one substep in-place. h: s, young: Pa, density: kg/m³."""
        if iterations <= 0 or young == 0.:
            return
        if (x.shape != self._shape or goal.shape != self._shape or x.dtype != np.float32
                or not x.flags.writeable or not np.isfinite(x).all()
                or not np.isfinite(goal).all()):
            raise ValueError("请检查 FEM 目标和当前位置")
        if (not all(map(math.isfinite, (h, young, poisson, density)))
                or min(h, young, density) <= 0. or not 0. <= poisson < .5):
            raise ValueError("请使用正的时间步长、弹性模量与密度，泊松比取 0 到 0.49")
        a = density / (h * h * young)
        points, targets, material = self._views
        np.copyto(points, x)
        np.copyto(targets, goal)
        material[0] = (a * (1. + poisson), a * 3. * (1. - 2. * poisson))
        with wp.ScopedStream(self._stream, sync_enter=False, sync_exit=False):
            if self._iterations != iterations:
                self._capture(iterations)
            wp.capture_launch(self._graph, stream=self._stream)
            if self._device.is_cuda:
                wp.synchronize_stream(self._stream)
        if not np.isfinite(points).all():
            raise ValueError("FEM 解算发散，请检查四面体质量并增加子步")
        np.copyto(x, points)
