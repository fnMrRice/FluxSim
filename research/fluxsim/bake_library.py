"""Store vertex samples in compressed, relocatable .blend libraries."""
from pathlib import Path
from uuid import uuid4

import bpy

from . import sparse

FOLDER = "FluxSim-Vertices"


def directory():
    if not bpy.data.filepath:
        raise ValueError("请先保存工程，再写入外部动作库")
    return Path(bpy.data.filepath).parent / FOLDER


def cache(obj):
    return obj.get("_flux_sample_cache") or obj


def _write(meshes):
    folder = directory()
    folder.mkdir(parents=True, exist_ok=True)
    name = Path(bpy.data.filepath).stem[:48]
    path = folder / f"{name}-{uuid4().hex[:12]}.blend"
    if path.exists():
        raise FileExistsError(path)
    bpy.data.libraries.write(str(path), set(meshes), path_remap='RELATIVE_ALL',
                             fake_user=True, compress=True)
    # Reopen and validate the entire batch before touching any local assignment.
    with bpy.data.libraries.load(str(path), link=True, relative=True) as (_, data):
        data.meshes = [m.name for m in meshes]
    for old, new in zip(meshes, data.meshes):
        if not (new and new.library and new.shape_keys and
                len(new.vertices) == len(old.vertices) and
                len(new.shape_keys.key_blocks) == len(old.shape_keys.key_blocks) and
                new.shape_keys.animation_data and new.shape_keys.animation_data.action):
            raise ValueError("动作库回读校验失败，已保留本地烘焙")
    return path, data.meshes


def externalize(context, objects, compact=False):
    """Keep local objects, modifiers and source links. Only move the baked data."""
    directory()
    originals = [obj.data for obj in objects]
    if not objects or len(set(originals)) != len(objects):
        raise ValueError("请选择具有独立网格的烘焙副本")
    for obj, mesh in zip(objects, originals):
        if (obj.library or cache(obj).data.library or not obj.get('_flux_baked_from') or
                not mesh.shape_keys or mesh.shape_keys.use_relative or obj.mode != 'OBJECT'):
            raise ValueError("请选择本地的 FluxSim 烘焙副本")
    plans = {}
    try:
        if compact:
            for obj in objects:
                if obj['_flux_baked_from'].fluxsim.mode == 'SKIN':
                    plan = sparse.prepare(context, obj)
                    if plan:
                        plans[obj] = plan
        path, linked = _write([plans[o].data if o in plans else o.data for o in objects])
        try:
            for obj, mesh in zip(objects, linked):
                if obj in plans:
                    plans[obj].attach(obj, mesh)
                else:
                    obj.data = mesh
        except Exception:
            for obj, original in zip(objects, originals):
                obj.data = original
                if obj in plans:
                    plans[obj].detach(obj)
            raise
    finally:
        for plan in plans.values():
            plan.cleanup()
    for mesh in originals:
        if not mesh.users:
            bpy.data.meshes.remove(mesh)
    return path
