"""Optional NVIDIA Warp distance projection. Import only for Warp backends."""

import numpy as np
import warp as wp


@wp.kernel(enable_backward=False)
def _project_color(
    x: wp.array(dtype=wp.vec3),
    pairs: wp.array(dtype=wp.vec2i),
    mobility: wp.array(dtype=wp.float32),
    rest: wp.array(dtype=wp.float32),
    coeff: wp.array(dtype=wp.vec2),
    lam: wp.array(dtype=wp.float32),
    start: int,
):
    e = wp.tid() + start
    gain = coeff[e][0]
    if gain != 0.0:
        i = pairs[e][0]
        j = pairs[e][1]
        d = x[i] - x[j]
        length = wp.length(d)
        if length >= 1.0e-8:
            dl = -(length - rest[e] + coeff[e][1] * lam[e]) * gain
            lam[e] = lam[e] + dl
            delta = d * (dl / length)
            # The coloring guarantees a single writer per endpoint in a launch.
            x[i] = x[i] + delta * mobility[i]
            x[j] = x[j] - delta * mobility[j]


class Backend:
    """Fixed topology; each solve can replace all dynamic inputs and iteration count."""

    def __init__(self, pairs, offsets, mobility, device="cuda:0"):
        wp.init()
        self._device = wp.get_device(device)
        gpu = self._device.is_cuda
        self.name = f"Warp CUDA · {self._device.name}" if gpu else "Warp CPU"
        m = len(pairs)
        n = len(mobility)
        if (pairs.shape != (m, 2) or mobility.shape != (n,) or offsets.ndim != 1
                or not len(offsets) or offsets[0] != 0 or offsets[-1] != m
                or np.any(offsets[1:] < offsets[:-1])
                or (m and (pairs.min() < 0 or pairs.max() >= n))):
            raise ValueError("Warp 约束索引或颜色分组有误")
        self._segments = [(int(a), int(b - a)) for a, b in zip(offsets, offsets[1:]) if b > a]
        if not m:
            return

        # Keep the addresses in a captured CUDA graph stable. Host arrays are
        # pinned for asynchronous copies; CPU kernels run on these arrays directly.
        specs = ((n, wp.vec3), (m, wp.float32), (m, wp.vec2))
        self._host = tuple(wp.empty(size, dtype=t, device="cpu", pinned=gpu)
                           for size, t in specs)
        self._views = tuple(buf.numpy() for buf in self._host)
        self._stream = wp.Stream(self._device) if gpu else None
        self._graph = None
        self._graph_iterations = 0
        with wp.ScopedStream(self._stream):
            self._allocate(pairs, mobility, specs)

    def _allocate(self, pairs, mobility, specs):
        device = self._device
        self._pairs = wp.array(pairs, dtype=wp.vec2i, device=device)
        self._mobility = wp.array(mobility, dtype=wp.float32, device=device)
        self._lam = wp.empty(len(pairs), dtype=wp.float32, device=device)
        if device.is_cuda:
            self._buffers = tuple(wp.empty(size, dtype=t, device=device) for size, t in specs)
        else:
            self._buffers = self._host
        x, rest, coeff = self._buffers
        args = [x, self._pairs, self._mobility, rest, coeff, self._lam]
        self._commands = [
            wp.launch(_project_color, dim=count, inputs=args + [start],
                      device=device, record_cmd=True)
            for start, count in self._segments
        ]

    def _capture(self, iterations):
        # Warp 1.20 replays CPU graphs in C++ and CUDA graphs on the device.
        with wp.ScopedCapture(device=self._device, stream=self._stream,
                              force_module_load=False) as capture:
            if self._device.is_cuda:
                for buf, host in zip(self._buffers, self._host):
                    wp.copy(buf, host)
            self._lam.zero_()
            for _ in range(iterations):
                for command in self._commands:
                    command.launch()
            if self._device.is_cuda:
                wp.copy(self._host[0], self._buffers[0])
        self._graph = capture.graph
        self._graph_iterations = iterations

    def solve(self, x, rest, coeff, iterations):
        """Project one substep, writing positions back to the caller's NumPy array."""
        if not self._segments or iterations <= 0:
            return
        for view, value in zip(self._views, (x, rest, coeff)):
            if (view.shape != value.shape or value.dtype != np.float32
                    or not value.flags.c_contiguous):
                raise ValueError("Warp 需要与初始网格匹配的连续 float32 数组")
            np.copyto(view, value)
        with wp.ScopedStream(self._stream, sync_enter=False, sync_exit=False):
            if self._graph is None or iterations != self._graph_iterations:
                self._capture(iterations)
            wp.capture_launch(self._graph, stream=self._stream)
            if self._device.is_cuda:
                wp.synchronize_stream(self._stream)
        np.copyto(x, self._views[0])
