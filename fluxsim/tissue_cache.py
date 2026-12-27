"""Shared XPBD + FEM sampling for memory playback and external PC2 caches."""
from pathlib import Path
import struct
import shutil
from uuid import uuid4

import bpy
import numpy as np
from .tissue import LivePatch, solve_patch

HEADER = struct.Struct('<12siiffi')
MAGIC = b'POINTCACHE2\0'
MIB = 1024 * 1024
POINT_BYTES = 3 * np.dtype('<f4').itemsize


def cache_modifier(obj):
    uid = obj.fluxsim_skin.cache_uid
    if uid:
        return next((m for m in obj.modifiers if m.type == 'MESH_CACHE'
                     and m.persistent_uid == uid), None)


def load_header(filename, count):
    path = Path(bpy.path.abspath(filename)).resolve(strict=True)
    if not path.is_file() or path.suffix.lower() != '.pc2':
        raise ValueError("请选择 PC2 文件")
    with path.open('rb') as fp:
        raw = fp.read(HEADER.size)
    if len(raw) != HEADER.size:
        raise ValueError("缓存头损坏")
    magic, version, n, start, step, frames = HEADER.unpack(raw)
    if (magic != MAGIC or version != 1 or n != count or frames < 1 or step != 1.
            or not np.isfinite(start) or path.stat().st_size != HEADER.size + n*POINT_BYTES*frames):
        raise ValueError("请选择顶点数相同、每帧一个采样的完整 PC2")
    return path, start, frames


def _tail(md):
    return (md.type in {'SUBSURF', 'SOLIDIFY'} or
            (md.type == 'NODES' and md.node_group and md.node_group.get('_fluxsim_round')))


def use_rest_frame(obj):
    """An active native soft body is a moving base, not a prerecorded contact."""
    own = cache_modifier(obj)
    reference = False
    for md in obj.modifiers:
        if md == own or not md.show_viewport:
            continue
        if md.type == 'MESH_CACHE':
            reference = True
        elif md.type == 'SOFT_BODY':
            if md.persistent_uid != obj.fluxsim_skin.soft_uid:
                raise ValueError("请先接入当前原生软体层")
            if md.point_cache.is_baking:
                raise ValueError("请等待原生软体烘焙完成")
            return False
    return reference


def attach(obj, path, start, info=None):
    """Finish configuration before replacing the previous reference."""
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
        md.frame_start, md.frame_scale = start, 1.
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
                mu=s.mu, bulk=s.bulk, density=s.density, depth=s.depth, drag=s.drag,
                gravity=gravity if scene.use_gravity else np.zeros(3), inertia=s.inertia,
                substeps=s.substeps, iterations=s.iterations, layers=s.layers,
                resolution=int(s.resolution), surface=s.surface, foundation=s.foundation)


def sample(context, obj, start, frames, dst, unit, weight, islands, scale):
    """Temporarily bypass ONLY our playback and trailing finishing modifiers."""
    scene, s = context.scene, obj.fluxsim_skin
    current = scene.frame_current, scene.frame_subframe
    old = cache_modifier(obj)
    bypass = []
    for md in reversed(obj.modifiers[:]):
        if md == old or _tail(md):
            if md.show_viewport:
                bypass.append(md)
        else:
            break
    if old and old.show_viewport and old not in bypass:
        raise ValueError("旧缓存后还有其他变形，请先解除缓存")
    if s.handle == obj:
        raise ValueError("请使用独立的物体控制牵引")
    if s.collider and s.handle:
        raise ValueError("接触网格与牵引物体请仅指定一个")
    reference = use_rest_frame(obj)
    if reference and not s.collider:
        raise ValueError("已有网格缓存，请指定接触网格以重算局部区域")
    if s.collider:
        from .live import _surface
        params = parameters(scene, s)
        solvers = []
        drift = 0.
    handle = np.empty((frames, 3)) if s.handle else None
    grip = np.zeros(frames)
    matrices = np.empty((frames, 4, 4))
    normals = np.empty(dst.shape[1:], np.float32)
    try:
        for md in bypass:
            md.show_viewport = False
        if reference:
            scene.frame_set(scene.frame_start)
            src = obj.evaluated_get(context.evaluated_depsgraph_get())
            if len(src.data.vertices) != len(weight):
                raise ValueError("参考帧顶点数不同，请检查拓扑")
            rest = np.empty_like(normals)
            src.data.vertices.foreach_get('co', rest.ravel())
            src.data.vertices.foreach_get('normal', normals.ravel())
        for i in range(frames):
            scene.frame_set(start+i)
            graph = context.evaluated_depsgraph_get()
            src = obj.evaluated_get(graph)
            verts = src.data.vertices
            if len(verts) != dst.shape[1]:
                raise ValueError("源网格拓扑已变化，请将细分和实体化移到末尾")
            verts.foreach_get('co', dst[i].reshape(-1))
            if not np.isfinite(dst[i]).all():
                raise ValueError(f"第 {start+i} 帧网格坐标无效")
            if i == 0 and not reference:
                verts.foreach_get('normal', normals.ravel())
            matrices[i] = src.matrix_world
            matrices[i, :3] *= unit
            if handle is not None:
                handle[i] = np.asarray(s.handle.evaluated_get(graph).matrix_world.translation)*unit
                grip[i] = src.fluxsim_skin.grip
            if s.collider:
                collider, tri = _surface(s.collider, graph, unit)
                linear = matrices[i, :3, :3]
                inverse = np.linalg.inv(linear)
                for k, ids in enumerate(islands):
                    base = rest[ids] if reference else dst[i, ids]
                    points = base @ linear.T + matrices[i, :3, 3]
                    if reference:
                        dst[i, ids] += (base-dst[i, ids])*weight[ids, None]
                    if not i:
                        rig = scale[ids] if scale is not None else None
                        solvers.append(LivePatch(points, weight[ids], normals[ids] @ inverse,
                                                 rigidity=rig, **params))
                    else:
                        delta = solvers[k].step(points, collider, tri, margin=s.margin, pressure=s.pressure)
                        dst[i, ids] += delta @ inverse.T
                        drift = max(drift, abs(solvers[k].stats[-1, 2]-1.))
                if not np.isfinite(dst[i]).all():
                    raise ValueError("接触解算出现无效数据")
            context.window_manager.progress_update((100. if s.collider else 40.)*(i+1)/frames)
    finally:
        for md in bypass:
            md.show_viewport = True
        scene.frame_set(current[0], subframe=current[1])
    return drift if s.collider else (matrices, normals, handle, grip)


def simulate(context, obj, start, frames, dst, weight, islands):
    scene, s = context.scene, obj.fluxsim_skin
    unit = scene.unit_settings.scale_length
    scale = None
    if s.hardness_group:
        scale = np.clip(1.+weights(obj, s.hardness_group)*(s.hardness-1.), .1, 4.)
    data = sample(context, obj, start, frames, dst, unit, weight, islands, scale)
    if s.collider:
        return f"接触 {frames} 帧 · {len(islands)} 个区域 · 代理体积最大偏差 {data:.2%}"
    matrices, normals, handle, grip = data
    transforms = matrices[:, :3, :3]
    if not np.isfinite(matrices).all() or np.any(np.abs(np.linalg.det(transforms)) < 1.e-20):
        raise ValueError("请检查零缩放与物体变换")
    inverses = np.linalg.inv(transforms)
    params = parameters(scene, s)
    drift = 0.
    for k, ids in enumerate(islands):
        if len(ids)*frames > 6_000_000:
            raise ValueError("请缩小单块区域或缩短帧范围")
        points = dst[:, ids] @ transforms.transpose(0, 2, 1) + matrices[:, None, :3, 3]
        delta, stats = solve_patch(
            points, weight[ids], normals[ids] @ inverses[0], handle=handle, grip=grip,
            radius=s.radius, rigidity=scale[ids] if scale is not None else None, **params)
        if not np.isfinite(delta).all() or not np.isfinite(stats).all() or np.min(stats[:, 0]) <= 0:
            raise ValueError("解算结果异常，请调高子步或减小牵引")
        drift = max(drift, abs(stats[:, 2]-1.).max())
        dst[:, ids] += delta @ inverses.transpose(0, 2, 1)
        context.window_manager.progress_update(40.+60.*(k+1)/len(islands))
    return f"{frames} 帧 · {len(islands)} 个区域 · 代理体积最大偏差 {drift:.2%}"


def frame_range(scene, s):
    return (scene.frame_start, scene.frame_end) if s.scene_range else (s.frame_start, s.frame_end)


def memory_size(scene, obj):
    """Uncompressed playback bytes, excluding transient solver workspace."""
    start, end = frame_range(scene, obj.fluxsim_skin)
    return max(0, end-start+1) * len(obj.data.vertices) * POINT_BYTES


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
    return start, (frames, len(weight), 3), weight, islands


def _sample(context, obj, start, dst, weight, islands):
    wm = context.window_manager
    wm.progress_begin(0, 100)
    try:
        return simulate(context, obj, start, len(dst), dst, weight, islands)
    finally:
        wm.progress_end()


def memory_bake(context, obj):
    """Return one contiguous playback buffer. No directory, file or modifier required."""
    start, shape, weight, islands = _plan(context, obj, memory=True)
    data = np.empty(shape, dtype='<f4')
    info = _sample(context, obj, start, data, weight, islands)
    return start, data, info


def _write_pc2(obj, start, shape, write_samples):
    """Publish only after writing and closing a complete sibling temporary file."""
    s = obj.fluxsim_skin
    if not s.directory or (s.directory.startswith('//') and not bpy.data.is_saved):
        raise ValueError("请先保存工程，或选择绝对缓存目录")
    folder = Path(bpy.path.abspath(s.directory))
    if not folder.is_absolute():
        raise ValueError("请用 // 开头的相对路径或绝对路径")
    folder.mkdir(exist_ok=True, parents=True)
    name = bpy.path.clean_name(s.cache_name.strip() or obj.name)[:64]
    frames, count, _ = shape
    required = HEADER.size + frames*count*POINT_BYTES
    if required > shutil.disk_usage(folder).free:
        raise OSError("缓存磁盘剩余空间不足，请缩短范围或更换目录")
    path = folder / f'{name}-{uuid4().hex[:12]}.pc2'
    tmp = path.with_suffix('.tmp')
    pending = None
    try:
        with tmp.open('x+b') as stream:
            pending = tmp
            stream.write(HEADER.pack(MAGIC, 1, count, start, 1., frames))
            info = write_samples(stream)
        if tmp.stat().st_size != required:
            raise OSError("缓存写入不完整，请检查磁盘空间")
        if path.exists():
            raise FileExistsError("缓存文件名冲突，请重试")
        tmp.rename(path)
        pending = path
        attach(obj, path, start, info)
        pending = None
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def bake(context, obj):
    start, shape, weight, islands = _plan(context, obj, memory=False)

    def sample_file(stream):
        stream.flush()
        dst = np.memmap(stream, dtype='<f4', mode='r+', offset=HEADER.size, shape=shape)
        try:
            info = _sample(context, obj, start, dst, weight, islands)
            dst.flush()
            return info
        finally:
            dst._mmap.close()

    _write_pc2(obj, start, shape, sample_file)


def store_memory(obj, start, data, info):
    """Promote the sampled range as-is, even if the UI frame range has since changed."""
    if (not isinstance(data, np.ndarray) or data.dtype != np.dtype('<f4')
            or data.ndim != 3 or data.shape[1:] != (len(obj.data.vertices), 3)
            or not 2 <= len(data) <= 4096 or not data.flags.c_contiguous):
        raise ValueError("内存缓存与当前网格不匹配，请重新解算")

    def write_buffer(stream):
        # A buffer view, not data.tobytes(): do not allocate a second full cache.
        stream.write(memoryview(data).cast('B'))
        return info

    _write_pc2(obj, start, data.shape, write_buffer)
