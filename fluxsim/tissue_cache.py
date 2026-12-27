"""Shared XPBD + FEM sampling for memory playback and external PC2 caches."""
from math import gcd
from pathlib import Path
import struct
import shutil
from uuid import uuid4

import bpy
import numpy as np
from .dynamics import Simulation

HEADER = struct.Struct('<12siiffi')
MAGIC = b'POINTCACHE2\0'
MIB = 1024 * 1024
POINT_BYTES = 3 * np.dtype('<f4').itemsize


def cache_modifier(obj):
    uid = obj.fluxsim_skin.cache_uid
    if uid:
        return next((m for m in obj.modifiers if m.type == 'MESH_CACHE'
                     and m.persistent_uid == uid), None)


def _header(filename, count):
    path = Path(bpy.path.abspath(str(filename))).resolve(strict=True)
    if not path.is_file() or path.suffix.lower() != '.pc2':
        raise ValueError("请选择 PC2 文件")
    with path.open('rb') as fp:
        raw = fp.read(HEADER.size)
    if len(raw) != HEADER.size:
        raise ValueError("缓存头损坏")
    magic, version, n, start, step, samples = HEADER.unpack(raw)
    if (magic != MAGIC or version != 1 or n != count or samples < 1
            or not step.is_integer() or not 1 <= step <= 4096 or not np.isfinite(start)
            or path.stat().st_size != HEADER.size + n*POINT_BYTES*samples):
        raise ValueError("请选择顶点数相同、整帧步长的完整 PC2")
    return path, start, int(step), samples


def load_header(filename, count):
    path, start, stride, samples = _header(filename, count)
    return path, start, 1 + (samples-1)*stride


def _tail(md):
    return (md.type in {'SUBSURF', 'SOLIDIFY'} or
            (md.type == 'NODES' and md.node_group and md.node_group.get('_fluxsim_round')))


def use_rest_frame(obj):
    if any(md.type in {'SOFT_BODY', 'CLOTH', 'MESH_SEQUENCE_CACHE'} for md in obj.modifiers):
        raise ValueError("请使用未叠加原生物理的源网格")
    own = cache_modifier(obj)
    return any(md.type == 'MESH_CACHE' and md != own and md.show_viewport
               for md in obj.modifiers)


def attach(obj, path, start, info=None, *, stride=None):
    """Finish configuration before replacing the previous reference."""
    if stride is None:
        _, _, stride, _ = _header(path, len(obj.data.vertices))
    old = cache_modifier(obj)
    settings = obj.fluxsim_skin
    previous = settings.cache_uid, settings.stats
    stack = obj.modifiers
    index = len(stack)
    while index and _tail(stack[index-1]):
        index -= 1
    if old and stack[index-1] != old:
        raise ValueError("请将旧缓存移到末尾的修形、细分和实体化之前")
    md = stack.new("软组织 · XPBD + FEM", 'MESH_CACHE')
    try:
        md.show_viewport = True
        md.cache_format = 'PC2'
        md.time_mode, md.play_mode, md.deform_mode = 'FRAME', 'SCENE', 'OVERWRITE'
        # Blender FRAME mode indexes samples as frame * scale - offset;
        # it does not apply the PC2 header's sample rate automatically.
        md.interpolation = 'LINEAR'
        md.frame_start, md.frame_scale = start/stride, 1./stride
        for prop, axis in (('forward_axis', 1), ('up_axis', 2)):
            items = md.bl_rna.properties[prop].enum_items
            setattr(md, prop, next(x.identifier for x in items if x.value == axis))
        same_drive = Path(bpy.data.filepath).drive.casefold() == path.drive.casefold()
        md.filepath = bpy.path.relpath(str(path)) if bpy.data.is_saved and same_drive else str(path)
        if index != len(stack)-1:
            stack.move(len(stack)-1, index)
        settings.cache_uid = md.persistent_uid
        if info is not None:
            settings.stats = info
        if old:
            stack.remove(old)
    except Exception:
        stack.remove(md)
        settings.cache_uid, settings.stats = previous
        raise


def weights(obj, name):
    group = obj.vertex_groups.get(name)
    if not group:
        raise ValueError("请指定有效顶点组，或按 Tab 选点设置软组织区域")
    index = group.index
    return np.array([next((g.weight for g in v.groups if g.group == index), 0.)
                     for v in obj.data.vertices])


def patches(mesh, weight):
    # Never bridge physically adjacent but topologically separate patches.
    links = {int(i): [] for i in np.flatnonzero(weight > 0.)}
    for edge in mesh.edges:
        a, b = edge.vertices
        if a in links and b in links:
            links[a].append(b)
            links[b].append(a)
    while links:
        island = []
        stack = [next(iter(links))]
        while stack:
            idx = stack.pop()
            if idx in links:
                stack.extend(links.pop(idx))
                island.append(idx)
        if len(island) < 3:
            raise ValueError("权重组中存在孤立点，请为每一块选择相连的面")
        yield np.asarray(island, dtype=np.intp)


def parameters(scene, s):
    gravity = np.array(scene.gravity)*s.gravity*scene.unit_settings.scale_length
    return dict(fps=scene.render.fps/scene.render.fps_base/s.time_scale,
                mu=s.mu, bulk=s.bulk, density=s.density, depth=s.depth, drag=s.drag+s.friction,
                gravity=gravity if scene.use_gravity else np.zeros(3), inertia=s.inertia,
                substeps=s.substeps, iterations=s.iterations, layers=s.layers,
                resolution=int(s.resolution), surface=s.surface, foundation=s.foundation)


def simulate(context, obj, start, frames, dst, weight, islands, *, step=1, stride=1):
    """Run the same sequential integrator as LivePreview, without a preview object."""
    scene = context.scene
    current = scene.frame_current, scene.frame_subframe
    old = cache_modifier(obj)
    bypass = []
    for md in reversed(obj.modifiers[:]):
        if md != old and not _tail(md):
            break
        if md.show_viewport:
            bypass.append(md)
    if old and old.show_viewport and old not in bypass:
        raise ValueError("旧缓存后还有其他变形，请先解除缓存")
    try:
        for md in bypass:
            md.show_viewport = False
        sim = Simulation(context, obj, weight, islands)
        sim.capture_reference(context)
        last = 0
        for i in range(frames):
            scene.frame_set(start+i)
            graph = context.evaluated_depsgraph_get()
            # Integrate even the discarded frames: the step is a storage option,
            # never a larger physics timestep. Always retain the final pose.
            xyz = sim.positions(obj.evaluated_get(graph), graph, start+i)
            if i % step == 0 or i == frames-1:
                index = (i+stride-1)//stride
                dst[index] = xyz
                for j in range(last+1, index):
                    dst[j] = _lerp(dst[last], dst[index], (j-last)/(index-last))
                last = index
            context.window_manager.progress_update(100.*(i+1)/frames)
        return sim.info(frames)
    finally:
        for md in bypass:
            md.show_viewport = True
        scene.frame_set(current[0], subframe=current[1])


def frame_range(scene, s):
    return (scene.frame_start, scene.frame_end) if s.scene_range else (s.frame_start, s.frame_end)


def sample_count(start, end, step):
    return 0 if end < start else 1 + (end-start+step-1)//step


def _lerp(a, b, t):
    return a*(1.-t) + b*t


def memory_frame(data, start, end, step, frame):
    """Linearly interpolate in frame time, including a shorter terminal interval."""
    if frame <= start:
        return data[0]
    if frame >= end:
        return data[-1]
    index, offset = divmod(frame-start, step)
    index = int(index)
    if not offset:
        return data[index]
    duration = min(step, end-start-index*step)
    return _lerp(data[index], data[index+1], offset/duration)


def memory_size(scene, obj):
    """Uncompressed playback bytes, excluding transient solver workspace."""
    start, end = frame_range(scene, obj.fluxsim_skin)
    return sample_count(start, end, obj.fluxsim_skin.frame_step) * len(obj.data.vertices) * POINT_BYTES


def _plan(context, obj, *, memory):
    s = obj.fluxsim_skin
    start, end = frame_range(context.scene, s)
    frames = end-start+1
    if not 2 <= frames <= 4096:
        raise ValueError("请选择 2 至 4096 帧")
    if memory:
        needed = memory_size(context.scene, obj)
        if needed > s.memory_limit * MIB:
            raise ValueError(f"缓存需要 {needed/MIB:.2f} MiB，超过 {s.memory_limit} MiB 上限，请缩短范围或改用磁盘")
    weight = weights(obj, s.group_name)
    islands = list(patches(obj.data, weight))
    if not islands:
        raise ValueError("请选择有权重的局部表面")
    return start, end, s.frame_step, weight, islands


def _sample(context, obj, start, end, step, stride, dst, weight, islands):
    wm = context.window_manager
    wm.progress_begin(0, 100)
    try:
        return simulate(context, obj, start, end-start+1, dst, weight, islands,
                        step=step, stride=stride)
    finally:
        wm.progress_end()


def memory_bake(context, obj):
    """Return one contiguous playback buffer. No directory, file or modifier required."""
    start, end, step, weight, islands = _plan(context, obj, memory=True)
    shape = sample_count(start, end, step), len(weight), 3
    data = np.empty(shape, dtype='<f4')
    info = _sample(context, obj, start, end, step, step, data, weight, islands)
    return start, data, info


def _write_pc2(obj, start, end, step, write_samples):
    """Publish only after writing and closing a complete sibling temporary file."""
    s = obj.fluxsim_skin
    library = None
    if s.use_library_path:
        library = obj.library
        if not library and obj.override_library and obj.override_library.reference:
            library = obj.override_library.reference.library
    if not s.directory or (s.directory.startswith('//') and not (library or bpy.data.is_saved)):
        raise ValueError("请先保存工程，或选择绝对缓存目录")
    folder = Path(bpy.path.abspath(s.directory, library=library))
    if not folder.is_absolute():
        raise ValueError("请用 // 开头的相对路径或绝对路径")
    folder.mkdir(exist_ok=True, parents=True)
    name = bpy.path.clean_name(s.cache_name.strip() or obj.name)[:64]
    # PC2 requires uniform spacing. For a short final span, the greatest common
    # divisor preserves all original knots and both endpoints without padding.
    stride = gcd(step, end-start) if end-start > step else end-start
    samples, count = sample_count(start, end, stride), len(obj.data.vertices)
    required = HEADER.size + samples*count*POINT_BYTES
    if required > shutil.disk_usage(folder).free:
        raise OSError("缓存磁盘剩余空间不足，请缩短范围或更换目录")
    path = folder / f'{name}-{uuid4().hex[:12]}.pc2'
    tmp = path.with_suffix('.tmp')
    pending = None
    try:
        with tmp.open('x+b') as stream:
            pending = tmp
            stream.write(HEADER.pack(MAGIC, 1, count, start, stride, samples))
            info = write_samples(stream, stride, (samples, count, 3))
            if stride != step:
                info += f"\n步长 {step} · PC2 等间隔采样 {stride} 帧"
        if tmp.stat().st_size != required:
            raise OSError("缓存写入不完整，请检查磁盘空间")
        if path.exists():
            raise FileExistsError("缓存文件名冲突，请重试")
        tmp.rename(path)
        pending = path
        attach(obj, path, start, info, stride=stride)
        pending = None
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def bake(context, obj):
    start, end, step, weight, islands = _plan(context, obj, memory=False)

    def sample_file(stream, stride, shape):
        stream.flush()
        dst = np.memmap(stream, dtype='<f4', mode='r+', offset=HEADER.size, shape=shape)
        try:
            info = _sample(context, obj, start, end, step, stride, dst, weight, islands)
            dst.flush()
            return info
        finally:
            dst._mmap.close()

    _write_pc2(obj, start, end, step, sample_file)


def store_memory(obj, start, data, info, *, step=1, end=None):
    """Promote the sampled range as-is, even if the UI frame range has since changed."""
    if (not isinstance(data, np.ndarray) or data.dtype != np.dtype('<f4')
            or data.ndim != 3 or data.shape[1:] != (len(obj.data.vertices), 3)
            or not 2 <= len(data) <= 4096 or not data.flags.c_contiguous):
        raise ValueError("内存缓存与当前网格不匹配，请重新解算")

    if end is None:
        end = start+(len(data)-1)*step
    if step < 1 or not 1 <= end-start < 4096 or sample_count(start, end, step) != len(data):
        raise ValueError("内存缓存的步长与帧范围不匹配，请重新解算")

    def write_buffer(stream, stride, shape):
        # No second full cache, even when interpolating a partial final span.
        if shape == data.shape:
            stream.write(memoryview(data).cast('B'))
        else:
            for frame in range(start, end+1, stride):
                xyz = memory_frame(data, start, end, step, frame)
                stream.write(memoryview(xyz).cast('B'))
        return info

    _write_pc2(obj, start, end, step, write_buffer)
