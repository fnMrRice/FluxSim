"""Tetrahedral finite-strain elasticity. Native kernels are in native/volume.h."""
import math
import numpy as np
from .compute import Runtime


class FEM:
    """Lumped masses and integration volumes use the initial configuration.
    The instantaneous stress-free shape follows the animated target.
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
        # Each element stores its three edge vectors consecutively (column major).
        edges = p[idx[:, 1:]] - p[idx[:, :1]]
        det = np.linalg.det(edges)
        size = np.linalg.norm(edges, axis=2).max(axis=1)
        if np.any(np.abs(det) <= np.maximum(size**3 * 1.e-9, 1.e-24)):
            raise ValueError("存在零体积或近共面四面体，请重新划分体积网格")
        volume = np.abs(det) / 6.
        mass = np.bincount(idx.ravel(), weights=np.repeat(volume * .25, 4), minlength=n)
        count = np.bincount(idx.ravel(), minlength=n)
        im = np.divide(w, mass, out=np.zeros(n), where=mass > 0.)
        inv_mass = np.column_stack((im, im * count))
        data = np.column_stack((det, 1. / (volume * scale[idx].mean(axis=1)), .35 * size))

        self._rt = rt = Runtime(device)
        self.name = 'FEM · CPU' if device == 'cpu' else 'FEM · CUDA'
        self._n, self._m = n, m
        self._ids = rt.array(idx)
        self._data = rt.array(np.ascontiguousarray(data, np.float32))
        self._rest = rt.array(np.ascontiguousarray(edges, np.float32))
        self._mass = rt.array(np.ascontiguousarray(inv_mass, np.float32))
        self._ref = rt.empty((m, 3, 3))
        self._inv_t = rt.empty((m, 3, 3))
        self._lam = rt.empty((m, 2))
        self._x = rt.empty((n, 3))
        self._goal = rt.empty((n, 3))
        self._delta = rt.empty((n, 3), np.uint64)
        self._out = np.empty((n, 3), dtype=np.float32)

    def project(self, x, goal, h, young, poisson, density, iterations):
        """One substep. h: s, young: Pa, density: kg/m³, coordinates: m."""
        if iterations <= 0 or young == 0.:
            return
        if (x.shape != self._out.shape or goal.shape != self._out.shape
                or x.dtype != np.float32 or not x.flags.writeable
                or not np.isfinite(x).all() or not np.isfinite(goal).all()):
            raise ValueError("请检查 FEM 目标和当前位置")
        if (not all(map(math.isfinite, (h, young, poisson, density)))
                or min(h, young, density) <= 0. or not 0. <= poisson < .5):
            raise ValueError("请使用正的时间步长、弹性模量与密度，泊松比取 0 到 0.49")
        # Divide out density in the mass terms and put it into the compliances
        # for 2*mu=E/(1+nu) and K=E/(3*(1-2*nu)). Element weights include V.
        a = density / (h * h * young)
        shear = float(a * (1. + poisson))
        bulk = float(a * 3. * (1. - 2. * poisson))
        self._x.upload(np.ascontiguousarray(x))
        self._goal.upload(np.ascontiguousarray(goal, dtype=np.float32))
        self._delta.zero()
        launch = self._rt.launch
        launch('fem_init', self._m, self._goal, self._ids, self._rest,
               self._data, self._ref, self._inv_t, self._lam)
        for _ in range(iterations):
            launch('fem_assemble', self._m, self._x, self._ids, self._data,
                   self._mass, self._ref, self._inv_t, shear, bulk, self._lam, self._delta)
            launch('fem_apply', self._n, self._x, self._delta)
        self._x.read(self._out)
        if not np.isfinite(self._out).all():
            raise ValueError("FEM 解算发散，请检查四面体质量并增加子步")
        np.copyto(x, self._out)
