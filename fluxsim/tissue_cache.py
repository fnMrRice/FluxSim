"""Sample the deformation stack once; play external point caches without handlers."""
from pathlib import Path
import struct
import shutil
from uuid import uuid4

import bpy
import numpy as np
from .tissue import solve_patch

HEADER = struct.Struct('<12siiffi')
MAGIC = b'POINTCACHE2\0'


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
            or not np.isfinite(start) or path.stat().st_size != HEADER.size + n*12*frames):
        raise ValueError("请选择顶点数相同、每帧一个采样的完整 PC2")
    return path, start, frames


def _tail(md):
    return (md.type in {'SUBSURF', 'SOLIDIFY'} or
            (md.type == 'NODES' and md.node_group and md.node_group.get('_fluxsim_round')))


def attach(obj, path, start):
    """Finish configuration before replacing the previous reference."""
    old = cache_modifier(obj)
    stack = obj.modifiers
    index = len(stack)
    while index and _tail(stack[index-1]):
        index -= 1
    if old and stack[index-1] != old:
        raise ValueError("请将旧缓存移到末尾的修形、细分和实体化之前")
    md = stack.new("软组织 · XPBD + FEM", 'MESH_CACHE')
    try:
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
        obj.fluxsim_skin.cache_uid = md.persistent_uid
    except Exception:
        stack.remove(md)
        raise
    if old:
        stack.remove(old)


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


def sample(context, obj, start, frames, dst, unit):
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
    handle = np.empty((frames, 3)) if s.handle else None
    grip = np.zeros(frames)
    matrices = np.empty((frames, 4, 4))
    normals = np.empty(dst.shape[1:], np.float32)
    try:
        for md in bypass:
            md.show_viewport = False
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
            if i == 0:
                verts.foreach_get('normal', normals.ravel())
            matrices[i] = src.matrix_world
            matrices[i, :3] *= unit
            if handle is not None:
                handle[i] = np.asarray(s.handle.evaluated_get(graph).matrix_world.translation)*unit
                grip[i] = src.fluxsim_skin.grip
            context.window_manager.progress_update(40.*(i+1)/frames)
    finally:
        for md in bypass:
            md.show_viewport = True
        scene.frame_set(current[0], subframe=current[1])
    return matrices, normals, handle, grip


def simulate(context, obj, start, frames, dst, weight, islands):
    scene, s = context.scene, obj.fluxsim_skin
    unit = scene.unit_settings.scale_length
    matrices, normals, handle, grip = sample(context, obj, start, frames, dst, unit)
    transforms = matrices[:, :3, :3]
    if not np.isfinite(matrices).all() or np.any(np.abs(np.linalg.det(transforms)) < 1.e-20):
        raise ValueError("请检查零缩放与物体变换")
    inverses = np.linalg.inv(transforms)
    fps = scene.render.fps / scene.render.fps_base / s.time_scale
    gravity = np.array(scene.gravity)*s.gravity*unit if scene.use_gravity else np.zeros(3)
    scale = None
    if s.hardness_group:
        scale = np.clip(1.+weights(obj, s.hardness_group)*(s.hardness-1.), .1, 4.)
    drift = 0.
    for k, ids in enumerate(islands):
        if len(ids)*frames > 6_000_000:
            raise ValueError("请缩小单块区域或缩短帧范围")
        points = dst[:, ids] @ transforms.transpose(0, 2, 1) + matrices[:, None, :3, 3]
        delta, stats = solve_patch(
            points, weight[ids], normals[ids] @ inverses[0], fps=fps,
            mu=s.mu, bulk=s.bulk, density=s.density, depth=s.depth, drag=s.drag,
            gravity=gravity, inertia=s.inertia, substeps=s.substeps, iterations=s.iterations,
            handle=handle, grip=grip, radius=s.radius, layers=s.layers, resolution=int(s.resolution),
            surface=s.surface, foundation=s.foundation,
            rigidity=scale[ids] if scale is not None else None)
        if not np.isfinite(delta).all() or not np.isfinite(stats).all() or np.min(stats[:, 0]) <= 0:
            raise ValueError("解算结果异常，请调高子步或减小牵引")
        drift = max(drift, abs(stats[:, 2]-1.).max())
        dst[:, ids] += delta @ inverses.transpose(0, 2, 1)
        context.window_manager.progress_update(40.+60.*(k+1)/len(islands))
    return f"{frames} 帧 · {len(islands)} 个区域 · 代理体积最大偏差 {drift:.2%}"


def bake(context, obj):
    scene, s = context.scene, obj.fluxsim_skin
    start, end = ((scene.frame_start, scene.frame_end) if s.scene_range
                  else (s.frame_start, s.frame_end))
    frames = end-start+1
    if not 2 <= frames <= 4096:
        raise ValueError("请选择 2 至 4096 帧")
    if not s.directory or (s.directory.startswith('//') and not bpy.data.is_saved):
        raise ValueError("请先保存工程，或选择绝对缓存目录")
    weight = weights(obj, s.group_name)
    islands = list(patches(obj.data, weight))
    if not islands:
        raise ValueError("请选择有权重的局部表面")
    folder = Path(bpy.path.abspath(s.directory))
    if not folder.is_absolute():
        raise ValueError("请用 // 开头的相对路径或绝对路径")
    folder.mkdir(exist_ok=True, parents=True)
    name = bpy.path.clean_name(s.cache_name.strip() or obj.name)[:64]
    if frames*len(weight)*12+HEADER.size > shutil.disk_usage(folder).free:
        raise OSError("缓存磁盘剩余空间不足，请缩短范围或更换目录")
    path = folder / f'{name}-{uuid4().hex[:12]}.pc2'
    tmp = path.with_suffix('.tmp')
    count = len(weight)
    wm = context.window_manager
    wm.progress_begin(0, 100)
    try:
        with tmp.open('xb') as stream:
            stream.write(HEADER.pack(MAGIC, 1, count, start, 1., frames))
            stream.truncate(HEADER.size + frames*count*12)
        dst = np.memmap(tmp, dtype='<f4', mode='r+', offset=HEADER.size, shape=(frames, count, 3))
        try:
            info = simulate(context, obj, start, frames, dst, weight, islands)
            dst.flush()
        finally:
            dst._mmap.close()
        tmp.rename(path)
        attach(obj, path, start)
        s.stats = info
    finally:
        wm.progress_end()
        tmp.unlink(missing_ok=True)
