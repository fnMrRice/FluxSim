"""Colored Gauss–Seidel distance projection on WebGPU (one readback per solve)."""

import numpy as np


_WGSL = """
// Blender uses packed xyz triples, not the 16-byte array stride of vec3<f32>.
@group(0) @binding(0) var<storage, read_write> xyz: array<f32>;
@group(0) @binding(1) var<storage, read> pairs: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> mobility: array<f32>;
@group(0) @binding(3) var<storage, read> rest_length: array<f32>;
@group(0) @binding(4) var<storage, read> coeff: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> lagrange: array<f32>;
@group(1) @binding(0) var<uniform> span: vec2<u32>;

fn load_point(i: u32) -> vec3<f32> {
    let p = 3u * i;
    return vec3<f32>(xyz[p], xyz[p + 1u], xyz[p + 2u]);
}

fn store_point(i: u32, pos: vec3<f32>) {
    let p = 3u * i;
    xyz[p] = pos.x;
    xyz[p + 1u] = pos.y;
    xyz[p + 2u] = pos.z;
}

// The host dispatches disjoint edges of a single color at a time. All
// dependencies across colors are ordered by distinct dispatches in the pass.
@compute @workgroup_size(64)
fn project(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e = span.x + gid.x;
    if (e >= span.y) { return; }
    let k = coeff[e];
    if (k.x == 0.0) { return; }
    let edge = pairs[e];
    let a = load_point(edge.x);
    let b = load_point(edge.y);
    let diff = a - b;
    let len = length(diff);
    if (len < 1e-8) { return; }
    let dl = -(len - rest_length[e] + k.y * lagrange[e]) * k.x;
    lagrange[e] += dl;
    let v = diff * (dl / len);
    store_point(edge.x, a + mobility[edge.x] * v);
    store_point(edge.y, b - mobility[edge.y] * v);
}
"""


class Backend:
    def __init__(self, pairs, offsets, mobility):
        self.name = "WebGPU · 无约束"
        self._n, self._m = len(mobility), len(pairs)
        if not self._m:
            return
        if (pairs.shape != (self._m, 2) or pairs.min() < 0 or pairs.max() >= self._n
                or len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != self._m
                or np.any(offsets[1:] < offsets[:-1])):
            raise ValueError("WebGPU 约束索引或分组无效")

        # Import only when selected: the CPU solver needs no external packages.
        import wgpu
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        if adapter is None or str(adapter.info.get("adapter_type")).lower() == "cpu":
            raise RuntimeError("未找到支持 WebGPU 的硬件显卡")
        self.name = "WebGPU · " + (adapter.info.get("device") or "GPU")
        device = self._device = adapter.request_device_sync()
        self._pipeline = device.create_compute_pipeline(
            layout="auto", compute={"module": device.create_shader_module(code=_WGSL),
                                    "entry_point": "project"})
        usage = wgpu.BufferUsage
        dynamic = usage.STORAGE | usage.COPY_DST
        self._x = device.create_buffer(size=12 * self._n, usage=dynamic | usage.COPY_SRC)
        self._rest = device.create_buffer(size=4 * self._m, usage=dynamic)
        self._coeff = device.create_buffer(size=8 * self._m, usage=dynamic)
        self._lam = device.create_buffer(size=4 * self._m, usage=dynamic)
        self._readback = device.create_buffer(
            size=self._x.size, usage=usage.MAP_READ | usage.COPY_DST)
        self._read = wgpu.MapMode.READ
        self._pairs = device.create_buffer_with_data(
            data=np.ascontiguousarray(pairs, np.int32), usage=usage.STORAGE)
        self._mobility = device.create_buffer_with_data(
            data=np.ascontiguousarray(mobility, np.float32), usage=usage.STORAGE)
        buffers = self._x, self._pairs, self._mobility, self._rest, self._coeff, self._lam
        self._data = device.create_bind_group(
            layout=self._pipeline.get_bind_group_layout(0),
            entries=[{"binding": i, "resource": {"buffer": buf}}
                     for i, buf in enumerate(buffers)])

        # Each color has a persistent binding into one aligned uniform buffer.
        stride = max(8, device.limits["min-uniform-buffer-offset-alignment"])
        spans = np.zeros((len(offsets) - 1, stride // 4), dtype=np.uint32)
        spans[:, 0], spans[:, 1] = offsets[:-1], offsets[1:]
        self._spans = device.create_buffer_with_data(data=spans, usage=usage.UNIFORM)
        layout = self._pipeline.get_bind_group_layout(1)
        self._dispatches = []
        for i, count in enumerate(np.diff(offsets)):
            if count:
                resource = {"buffer": self._spans, "offset": i * stride, "size": 8}
                group = device.create_bind_group(
                    layout=layout, entries=[{"binding": 0, "resource": resource}])
                self._dispatches.append((group, (int(count) + 63) // 64))

    def solve(self, x, rest, coeff, iterations):
        if not self._m or iterations <= 0:
            return
        for array, shape in ((x, (self._n, 3)), (rest, (self._m,)), (coeff, (self._m, 2))):
            if array.dtype != np.float32 or array.shape != shape or not array.flags.c_contiguous:
                raise ValueError("WebGPU 需要连续的 float32 位置、原长和约束系数")
        queue = self._device.queue
        queue.write_buffer(self._x, 0, x)
        queue.write_buffer(self._rest, 0, rest)
        queue.write_buffer(self._coeff, 0, coeff)
        encoder = self._device.create_command_encoder()
        encoder.clear_buffer(self._lam)
        compute = encoder.begin_compute_pass()
        compute.set_pipeline(self._pipeline)
        compute.set_bind_group(0, self._data)
        for _ in range(iterations):
            for group, count in self._dispatches:
                compute.set_bind_group(1, group)
                compute.dispatch_workgroups(count)
        compute.end()
        buf = self._readback
        encoder.copy_buffer_to_buffer(self._x, 0, buf, 0, buf.size)
        queue.submit([encoder.finish()])
        buf.map_sync(self._read)
        try:
            memoryview(x).cast("B")[:] = buf.read_mapped(copy=False)
        finally:
            buf.unmap()
