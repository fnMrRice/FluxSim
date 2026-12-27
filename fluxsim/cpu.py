"""Win64 native kernel, also supplies the conflict-free GPU dispatch order."""
import ctypes as C
from pathlib import Path
import numpy as np

_DLL = None
P = C.c_void_p
I = C.c_int


def dll():
    global _DLL
    if _DLL is None:
        lib = C.CDLL(str(Path(__file__).resolve().parent / 'bin' / 'flux_cpu.dll'))
        lib.flux_project.argtypes = [I, I, I, P, P, P, P, P, P]
        lib.flux_project.restype = I
        lib.flux_colors.argtypes = [I, I, P, P]
        lib.flux_colors.restype = I
        _DLL = lib
    return _DLL


def release():
    global _DLL
    if _DLL is not None:
        import _ctypes
        _ctypes.FreeLibrary(_DLL._handle)
        _DLL = None


def ordering(n, pairs):
    if not len(pairs):
        return np.empty(0, np.intp), np.zeros(1, np.int32)
    if pairs.dtype != np.int32 or pairs.shape != (len(pairs), 2) or not pairs.flags.c_contiguous:
        raise ValueError("约束索引格式错误")
    c = np.empty(len(pairs), np.int32)
    count = dll().flux_colors(n, len(c), pairs.ctypes.data, c.ctypes.data)
    if count <= 0:
        raise ValueError(f"网格约束分组失败 ({count})")
    offsets = np.empty(count+1, np.int32)
    offsets[0] = 0
    np.cumsum(np.bincount(c), out=offsets[1:])
    return c.argsort(kind='stable'), offsets


class Backend:
    name = "CPU · C++"

    def __init__(self, pairs, offsets, mobility):
        self.pairs, self.w = pairs, mobility
        self.lam = np.empty(len(pairs), np.float32)

    def solve(self, x, rest, coeff, iterations):
        n, m = len(self.w), len(self.pairs)
        if not m:
            return
        specs = ((self.pairs, np.int32, (m, 2)), (self.w, np.float32, (n,)),
                 (x, np.float32, (n, 3)), (rest, np.float32, (m,)),
                 (coeff, np.float32, (m, 2)), (self.lam, np.float32, (m,)))
        if not x.flags.writeable or any(a.dtype != dt or a.shape != shape or
                                        not a.flags.c_contiguous for a, dt, shape in specs):
            raise ValueError("物理缓冲区尺寸或类型错误")
        result = dll().flux_project(n, m, iterations, *(a.ctypes.data for a, _, _ in specs))
        if result != 0:
            raise RuntimeError(f"CPU 解算错误 ({result})")
