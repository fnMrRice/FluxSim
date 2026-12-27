"""blender -b --factory-startup --python-exit-code 1 -P tests/check_skin_fem.py"""
from pathlib import Path
import struct
import sys
import tempfile

import bmesh
import bpy
import numpy as np


if not bpy.app.background or '--factory-startup' not in sys.argv or bpy.data.filepath:
    raise RuntimeError("请在独立的 Blender 工厂后台进程中运行")
installed = '--installed' in sys.argv
module = 'bl_ext.user_default.fluxsim'
ctx, api = bpy.context, bpy.ops.fluxsim
scene = ctx.scene
start, end = 3, 12


def buttons():
    draw = bpy.types.PHYSICS_PT_add.draw
    return sum(fn.__name__ == 'draw_skin_button' for fn in getattr(draw, '_draw_funcs', ()))


def sample(obj, frame):
    scene.frame_set(frame)
    ctx.view_layer.update()
    mesh = obj.evaluated_get(ctx.evaluated_depsgraph_get()).data
    positions = np.array([v.co[:] for v in mesh.vertices])
    assert positions.shape == (169, 3) and np.isfinite(positions).all()
    return positions


def bake(obj, folder, base, outside):
    assert api.fem_bake() == {'FINISHED'}
    assert [m.type for m in obj.modifiers] == ['MESH_CACHE', 'SUBSURF', 'SOLIDIFY']
    cache = obj.modifiers[0]
    assert cache.cache_format == 'PC2'
    assert cache.filepath.replace('\\', '/').startswith('//FluxSim-Vertices/')
    path = Path(bpy.path.abspath(cache.filepath)).resolve()
    assert path.is_relative_to(folder / 'FluxSim-Vertices') and path.suffix.lower() == '.pc2'
    raw = path.read_bytes()
    magic, version, count, _, step, frames = struct.unpack('<12siiffi', raw[:32])
    assert (magic, version, count, step, frames) == (b'POINTCACHE2\0', 1, len(base), 1., end-start+1)
    assert len(raw) == 32 + frames*count*12
    playback = np.stack([sample(obj, frame) for frame in range(start, end+1)])
    recorded = np.frombuffer(raw, '<f4', offset=32).reshape(frames, count, 3)
    np.testing.assert_allclose(playback, recorded, atol=1.e-6)
    motion = playback - base
    assert np.max(abs(motion[:, outside])) < 1.e-6
    return path, motion


def run(folder):
    scene.frame_start, scene.frame_end = start, end
    scene.render.fps, scene.render.fps_base = 24, 1.
    scene.frame_set(start)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=12, y_subdivisions=12, size=.24)
    obj = ctx.active_object
    soft = obj.modifiers.new("Conflict", 'SOFT_BODY')
    assert not api.skin_enable.poll() or api.skin_enable() == {'CANCELLED'}
    assert not obj.fluxsim_skin.enabled and list(obj.modifiers) == [soft]
    obj.modifiers.remove(soft)
    for kind in ('SUBSURF', 'SOLIDIFY'):
        obj.modifiers.new(kind, kind).show_viewport = False
    base = sample(obj, start)
    center = int(np.argmin(np.linalg.norm(base, axis=1)))
    outside = np.max(np.abs(base[:, :2]), axis=1) > .081
    rig = obj.vertex_groups.new(name="Spine")
    rig.add([center], .35, 'REPLACE')
    assert api.skin_enable() == {'FINISHED'}
    settings = obj.fluxsim_skin
    assert settings.enabled and settings.gravity == 1.
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='DESELECT')
    before = len(obj.vertex_groups)
    assert not api.fem_region.poll() or api.fem_region(rings=1) == {'CANCELLED'}
    assert len(obj.vertex_groups) == before
    bm = bmesh.from_edit_mesh(obj.data)
    for v in bm.verts:
        if max(abs(v.co.x), abs(v.co.y)) < .061:
            v.select_set(True)
    assert sum(v.select for v in bm.verts) == 49
    bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
    assert api.fem_region(rings=1) == {'FINISHED'}
    bpy.ops.object.mode_set(mode='OBJECT')
    assert obj.vertex_groups[settings.group_name] != obj.vertex_groups['Spine']
    assert abs(obj.vertex_groups['Spine'].weight(center)-.35) < 1.e-6
    project = folder / 'SkinTest.blend'
    assert bpy.ops.wm.save_as_mainfile(filepath=str(project)) == {'FINISHED'}
    _, first = bake(obj, folder, base, outside)
    assert first[:, center, 2].min() < -1.e-5
    path, second = bake(obj, folder, base, outside)
    np.testing.assert_allclose(second, first, atol=1.e-6)
    settings.scene_range, settings.frame_start, settings.frame_end = False, 4, 7
    assert api.fem_bake() == {'FINISHED'}
    short = Path(bpy.path.abspath(obj.modifiers[0].filepath))
    assert short != path and short.stat().st_size == 32+4*len(base)*12
    assert obj.modifiers[0].frame_start == 4
    assert api.fem_load(filepath=str(path)) == {'FINISHED'}
    assert obj.modifiers[0].frame_start == start
    for f in range(start, end+1):
        np.testing.assert_allclose(sample(obj, f), base+first[f-start], atol=1.e-6)
    settings.scene_range = True
    original = path.read_bytes()
    assert api.fem_unlink() == {'FINISHED'}
    assert [m.type for m in obj.modifiers] == ['SUBSURF', 'SOLIDIFY']
    assert path.read_bytes() == original
    np.testing.assert_allclose(sample(obj, end), base, atol=1.e-7)

    handle = bpy.data.objects.new("Pull", None)
    ctx.collection.objects.link(handle)
    handle.keyframe_insert(data_path="location", frame=start)
    handle.location.z = .008
    handle.keyframe_insert(data_path="location", frame=end-3)
    scene.frame_set(start)
    settings.gravity, settings.handle = 0., handle
    settings.grip, settings.radius = 1500000., .03
    path, pull = bake(obj, folder, base, outside)
    assert pull[:, center, 2].max() > 1.e-5
    print(f'FEM_MOTION drop={-first[:, center, 2].min():.7f} lift={pull[:, center, 2].max():.7f}')
    return obj, path, base + pull


assert buttons() == 0
with tempfile.TemporaryDirectory() as tmp:
    if installed:
        assert bpy.ops.preferences.addon_enable(module=module) == {'FINISHED'}
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import fluxsim
        fluxsim.register()
    try:
        assert buttons() == 1
        obj, path, positions = run(Path(tmp).resolve())
    finally:
        if installed:
            assert bpy.ops.preferences.addon_disable(module=module) == {'FINISHED'}
        else:
            fluxsim.unregister()
    assert buttons() == 0 and not hasattr(bpy.types.Object, 'fluxsim_skin')
    assert path.is_file() and obj.modifiers[0].type == 'MESH_CACHE'
    for i, xyz in enumerate(positions):
        np.testing.assert_allclose(sample(obj, start+i), xyz, atol=1.e-7)
    obj.modifiers[0].show_viewport = False
print('SKIN_FEM_OK panel selection gravity repeat unlink handle PC2 persistence')
