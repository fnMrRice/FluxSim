"""Minimal CPU / CUDA Driver dispatcher for precompiled FluxSim kernels.

No CUDA toolkit, compiler or Warp import is required on the target machine.
The shared Blender primary context is borrowed; never reset or destroy it.
"""
import ctypes as C
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from . import cpu

P, I, U, S = C.c_void_p, C.c_int, C.c_uint, C.c_size_t
_DRIVER = None
_UNAVAILABLE = ''


class Driver:
    def __init__(self):
        # Load the installed Windows display driver, not a DLL on PATH.
        self.api = C.WinDLL('nvcuda.dll', winmode=0x800)
        self.ctx, self.module, self.stream = P(), P(), P()
        self.functions = {}
        self.call('cuInit', 0)
        dev = I()
        self.call('cuDeviceGet', C.byref(dev), 0)
        self.dev = dev
        self.call('cuDevicePrimaryCtxRetain', C.byref(self.ctx), dev)
        try:
            with self.active():
                code = (Path(__file__).parent / 'bin' / 'flux.ptx').read_bytes()
                self.call('cuModuleLoadData', C.byref(self.module), C.c_char_p(code))
                self.call('cuStreamCreate', C.byref(self.stream), 0)
        except Exception:
            self.close()
            raise

    def call(self, name, *args):
        rc = getattr(self.api, name)(*args)
        if rc:
            error = C.c_char_p()
            self.api.cuGetErrorString(rc, C.byref(error))
            detail = error.value.decode('ascii', 'replace') if error.value else str(rc)
            raise RuntimeError(f"CUDA {name}: {detail}")

    @contextmanager
    def active(self):
        if not self.ctx.value:
            raise RuntimeError("CUDA 上下文已关闭")
        self.call('cuCtxPushCurrent_v2', self.ctx)
        try:
            yield
        finally:
            self.call('cuCtxPopCurrent_v2', C.byref(P()))

    def kernel(self, name):
        if name not in self.functions:
            f = P()
            self.call('cuModuleGetFunction', C.byref(f), self.module, name.encode('ascii'))
            self.functions[name] = f
        return self.functions[name]

    def close(self):
        if self.ctx.value:
            with self.active():
                if self.stream.value:
                    self.api.cuStreamDestroy_v2(self.stream)
                if self.module.value:
                    self.api.cuModuleUnload(self.module)
            self.api.cuDevicePrimaryCtxRelease_v2(self.dev)
            self.ctx = P()


def driver():
    global _DRIVER, _UNAVAILABLE
    if _DRIVER is None:
        if _UNAVAILABLE:
            raise RuntimeError(_UNAVAILABLE)
        try:
            _DRIVER = Driver()
        except (RuntimeError, OSError, AttributeError) as exc:
            _UNAVAILABLE = f"原生 CUDA 加载失败，请检查显卡驱动或切换 CPU：{exc}"
            raise RuntimeError(_UNAVAILABLE) from exc
    return _DRIVER


def available():
    try:
        driver()
        return True
    except RuntimeError:
        return False


def release():
    global _DRIVER, _UNAVAILABLE
    if _DRIVER:
        _DRIVER.close()
    _DRIVER = None
    _UNAVAILABLE = ''


class Buffer:
    def __init__(self, gpu, shape, dtype):
        self.gpu = gpu
        self.shape = (int(shape),) if np.isscalar(shape) else tuple(shape)
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.dtype(np.int32),np.dtype(np.float32),np.dtype(np.uint32), np.dtype(np.uint64)):
            raise TypeError('Unexpected kernel buffer format')
        self.size = int(np.prod(self.shape)) * self.dtype.itemsize
        if gpu:
            self.ptr = P()
            with gpu.active():
                gpu.call('cuMemAlloc_v2', C.byref(self.ptr), S(max(4, self.size)))
        else:
            self.value = np.empty(self.shape, self.dtype)
            self.ptr = P(self.value.ctypes.data)

    def upload(self, a):
        src = np.ascontiguousarray(a, self.dtype)
        if src.shape != self.shape:
            raise ValueError("输入缓冲区尺寸不匹配")
        if self.gpu:
            with self.gpu.active():
                if self.size:
                    self.gpu.call('cuMemcpyHtoD_v2', self.ptr, P(src.ctypes.data), S(self.size))
        else:
            np.copyto(self.value, src)

    def zero(self):
        if self.gpu:
            with self.gpu.active():
                self.gpu.call('cuMemsetD8Async', self.ptr, 0, S(self.size), self.gpu.stream)
        else:
            self.value.fill(0)

    def read(self, out):
        if out.shape != self.shape or out.dtype != self.dtype or not out.flags.c_contiguous or not out.flags.writeable:
            raise ValueError("输出缓冲区需要连续、可写且形状一致")
        if self.gpu:
            with self.gpu.active():
                self.gpu.call('cuStreamSynchronize', self.gpu.stream)
                self.gpu.call('cuMemcpyDtoH_v2', P(out.ctypes.data), self.ptr, S(self.size))
        else:
            np.copyto(out, self.value)

    def __del__(self):
        d = self.gpu
        if d and d.ctx.value and getattr(self,'ptr',None):
            with d.active():
                d.api.cuMemFree_v2(self.ptr)


def scalar(a):
    if isinstance(a, Buffer):
        return a.ptr
    if isinstance(a, (int, np.integer)):
        return I(a)
    return C.c_float(a)


class Runtime:
    def __init__(self, device):
        if device not in ('cpu','cuda:0'):
            raise ValueError('Unknown native backend')
        self.gpu = driver() if device == 'cuda:0' else None

    def empty(self, shape, dtype=np.float32):
        return Buffer(self.gpu, shape, dtype)

    def array(self, a):
        buf = self.empty(a.shape, a.dtype)
        buf.upload(a)
        return buf

    def launch(self, name, n, *args):
        if n <= 0:
            return
        values = [I(n), *map(scalar,args)]
        d = self.gpu
        if not d:
            func = getattr(cpu.dll(), name)
            func.restype = None
            func(*values)
        else:
            params = (P * len(values))(*(C.addressof(v) for v in values))
            with d.active():
                d.call('cuLaunchKernel', d.kernel(name), int((n+127)//128), 1, 1,
                       128, 1, 1, 0, d.stream, params, None)


class CudaEdges:
    """Record multi-color sweeps once; replay the captured DAG per substep."""
    name = "CUDA · 原生"
    def __init__(self, pairs, offsets, mobility):
        self.rt = Runtime('cuda:0')
        self.spans = [(int(a),int(b-a)) for a,b in zip(offsets,offsets[1:]) if b>a]
        self.x = self.rt.empty((len(mobility),3))
        self.pairs, self.w = self.rt.array(pairs), self.rt.array(mobility)
        self.lam = self.rt.empty(len(pairs))
        self.rest = self.rt.empty(len(pairs))
        self.coeff = self.rt.empty((len(pairs),2))
        self.iterations, self.graph = 0, P()

    def _capture(self, d, iterations):
        graph, result = P(), P()
        d.kernel('project_color')
        d.call('cuStreamBeginCapture_v2', d.stream, 1)
        try:
            self.lam.zero()
            for _ in range(iterations):
                for start, n in self.spans:
                    self.rt.launch('project_color', n, start, self.x, self.pairs,
                                   self.w, self.rest, self.coeff, self.lam)
        finally:
            d.call('cuStreamEndCapture', d.stream, C.byref(graph))
        try:
            d.call('cuGraphInstantiateWithFlags', C.byref(result), graph, C.c_ulonglong(0))
        finally:
            d.call('cuGraphDestroy', graph)
        if self.graph.value:
            d.call('cuGraphExecDestroy', self.graph)
        self.graph = result
        self.iterations = iterations

    def solve(self, x, rest, coeff, iterations):
        if not self.spans:
            return
        self.x.upload(x)
        self.rest.upload(rest)
        self.coeff.upload(coeff)
        d = self.rt.gpu
        with d.active():
            if self.iterations != iterations:
                self._capture(d, iterations)
            d.call('cuGraphLaunch', self.graph, d.stream)
        self.x.read(x)

    def __del__(self):
        if getattr(self,'graph',None) and self.rt.gpu.ctx.value:
            d = self.rt.gpu
            with d.active():
                d.api.cuGraphExecDestroy(self.graph)
