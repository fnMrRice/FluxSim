"""blender -b --factory-startup --python-exit-code 1 -P tests/check_playback_modes.py"""
from pathlib import Path
import sys
import tempfile

import bpy
import numpy as np


if not bpy.app.background or '--factory-startup' not in sys.argv or bpy.data.filepath:
    raise RuntimeError("请在独立的 Blender 工厂后台进程中运行")
installed = '--installed' in sys.argv
module = 'bl_ext.user_default.fluxsim'
ctx, api = bpy.context, bpy.ops.fluxsim
scene = ctx.scene
handlers = tuple(bpy.app.handlers.frame_change_post)
frames = range(3, 21)


def xyz(obj):
    coords = np.array([v.co[:] for v in obj.data.vertices])
    assert coords.shape == (169, 3) and np.isfinite(coords).all()
    return coords


def previews():
    return [o for o in bpy.data.objects if o.get('_fluxsim_contact_preview')]


def preview(obj, frame=None):
    if frame is not None:
        scene.frame_set(frame)
    copy, = previews()
    assert obj.hide_get() and copy.data != obj.data
    return xyz(copy)


def clean(obj, base, meshes):
    assert not obj.hide_get() and not previews()
    assert set(bpy.data.meshes.keys()) == meshes
    np.testing.assert_array_equal(xyz(obj), base)
    ctx.view_layer.objects.active = obj
    obj.select_set(True)


def setup(folder):
    scene.frame_start, scene.frame_end = frames[0], frames[-1]
    scene.render.fps, scene.render.fps_base = 24, 1.
    bpy.ops.mesh.primitive_cube_add(size=.06)
    probe = ctx.active_object
    for frame, bottom in [(3, .02), (6, .02), (10, -.012), (13, -.012), (17, .02)]:
        probe.location.z = bottom + .03
        probe.keyframe_insert(data_path='location', index=2, frame=frame)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=12, y_subdivisions=12, size=.24)
    obj = ctx.active_object
    region = obj.vertex_groups.new(name="Contact")
    ids = np.flatnonzero(np.max(abs(xyz(obj)[:, :2]), axis=1) < .061)
    region.add(ids.tolist(), 1., 'REPLACE')
    assert api.skin_enable() == {'FINISHED'}
    s = obj.fluxsim_skin
    s.group_name, s.gravity, s.collider = region.name, 0., probe
    s.margin, s.pressure = .002, 3000000.
    s.resolution, s.layers, s.substeps, s.iterations = '9', 3, 5, 3
    s.directory = str(folder)
    scene.frame_set(10)
    return obj


def check_limit(obj):
    s = obj.fluxsim_skin
    s.playback_mode, s.memory_limit = 'MEMORY', 1
    scene.frame_end = frames.start + 1023  # 1024 × 169 × 12 bytes > 1 MiB
    visited = []

    def record(scene, *_):
        visited.append(scene.frame_current)

    bpy.app.handlers.frame_change_pre.append(record)
    try:
        assert not api.memory_start.poll() or api.memory_start() == {'CANCELLED'}
    finally:
        bpy.app.handlers.frame_change_pre.remove(record)
    assert not visited and scene.frame_current == 10 and ctx.active_object == obj
    assert not s.cache_uid and not obj.modifiers and obj.select_get()
    scene.frame_end, s.memory_limit = frames[-1], 64


def check_switches(obj, path):
    s = obj.fluxsim_skin
    md, = obj.modifiers
    uid, raw = md.persistent_uid, path.read_bytes()
    # An unrelated, visible PC2 must never be muted along with the owned modifier.
    other = obj.modifiers.new("Independent", 'MESH_CACHE')
    other.cache_format, other.filepath = 'PC2', md.filepath
    other.show_render = False
    for visible in (True, False):
        md.show_viewport, md.show_render = visible, not visible
        for mode in ('MEMORY', 'LIVE', 'DISK'):
            s.playback_mode = mode
            assert md.show_viewport == (mode == 'DISK' and visible)
            assert md.show_render != visible and other.show_viewport and not other.show_render
            assert s.cache_uid == md.persistent_uid == uid and uid
            assert Path(bpy.path.abspath(md.filepath)).resolve() == path and path.read_bytes() == raw
    obj.modifiers.remove(other)
    assert api.fem_unlink() == {'FINISHED'}
    assert not obj.modifiers and not s.cache_uid and path.read_bytes() == raw


def run(folder):
    obj = setup(folder)
    s, base, meshes = obj.fluxsim_skin, xyz(obj), set(bpy.data.meshes.keys())
    check_limit(obj)
    clean(obj, base, meshes)
    s.playback_mode = 'LIVE'
    scene.frame_set(frames.start)
    assert api.live_start() == {'FINISHED'}
    live = np.stack([preview(obj, f) for f in frames])
    assert api.live_stop() == {'FINISHED'}
    clean(obj, base, meshes)

    s.playback_mode = 'MEMORY'
    scene.frame_set(10)
    assert api.memory_start() == {'FINISHED'}
    assert scene.frame_current == 10
    current = preview(obj)
    memory = np.stack([preview(obj, f) for f in frames])
    np.testing.assert_allclose(memory, live, atol=1.e-6)
    np.testing.assert_array_equal(current, memory[10-frames.start])
    center = np.argmin(np.linalg.norm(base, axis=1))
    assert current[center, 2] < -1.e-4
    for f in (20, 3, 13, 5, 18, 10, 10, 6, 20, 3):
        np.testing.assert_array_equal(preview(obj, f), memory[f-frames.start])
    assert api.live_stop() == {'FINISHED'}
    clean(obj, base, meshes)
    assert not any(p.is_file() for p in folder.rglob('*'))
    assert api.memory_start() == {'FINISHED'}
    assert not s.cache_uid and not obj.modifiers and not any(p.is_file() for p in folder.rglob('*'))
    assert api.memory_to_disk() == {'FINISHED'}
    clean(obj, base, meshes)
    assert s.playback_mode == 'DISK'
    path, = folder.glob('*.pc2')
    for f, expected in zip(frames, memory):
        scene.frame_set(f)
        np.testing.assert_allclose(xyz(obj.evaluated_get(ctx.evaluated_depsgraph_get())), expected, atol=1.e-6)
    check_switches(obj, path)
    assert api.fem_bake() == {'FINISHED'}
    md, = obj.modifiers
    assert md.show_viewport and md.show_render
    s.playback_mode = 'MEMORY'
    scene.frame_set(10)
    assert api.memory_start() == {'FINISHED'}
    np.testing.assert_allclose(preview(obj), current, atol=1.e-6)
    assert not md.show_viewport and md.show_render
    return obj, base, meshes, current


with tempfile.TemporaryDirectory() as tmp:
    if installed:
        assert bpy.ops.preferences.addon_enable(module=module) == {'FINISHED'}
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import fluxsim
        fluxsim.register()
    try:
        obj, base, meshes, current = run(Path(tmp).resolve())
    finally:
        if installed:
            assert bpy.ops.preferences.addon_disable(module=module) == {'FINISHED'}
        else:
            fluxsim.unregister()
    clean(obj, base, meshes)
    assert tuple(bpy.app.handlers.frame_change_post) == handlers
    md, = obj.modifiers
    assert md.show_viewport and md.show_render
    scene.frame_set(10)
    np.testing.assert_allclose(xyz(obj.evaluated_get(ctx.evaluated_depsgraph_get())), current, atol=1.e-6)
print('PLAYBACK_MODES_OK limit live memory seek transfer disk visibility unlink unregister')
