"""blender -b --factory-startup --python-exit-code 1 -P tests/check_live_contact.py"""
from pathlib import Path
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
handlers = tuple(bpy.app.handlers.frame_change_post)


def coordinates(obj):
    xyz = np.array([v.co[:] for v in obj.data.vertices])
    assert xyz.shape == (169, 3) and np.isfinite(xyz).all()
    return xyz


def previews():
    return [o for o in bpy.data.objects if o.get('_fluxsim_contact_preview')]


def collider():
    # Closed, outward-facing triangle mesh. Animate the height of its bottom face.
    mesh = bpy.data.meshes.new("Probe")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=.06)
    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    bm.to_mesh(mesh)
    bm.free()
    probe = bpy.data.objects.new("Probe", mesh)
    ctx.collection.objects.link(probe)
    for f, bottom in [(1, .02), (4, .02), (9, -.012), (13, -.012), (18, .02), (32, .02)]:
        probe.location.z = bottom + .03
        probe.keyframe_insert(data_path='location', index=2, frame=f)
    return probe


def sample(obj, base, frame):
    scene.frame_set(frame)
    preview, = previews()
    assert obj.hide_get() and preview.data != obj.data
    np.testing.assert_array_equal(coordinates(obj), base)
    return coordinates(preview) - base


def check_clean(obj, base, meshes):
    assert not obj.hide_get() and not previews()
    assert set(bpy.data.meshes.keys()) == meshes
    np.testing.assert_array_equal(coordinates(obj), base)


def check_reference(obj, base, active, center, pulled):
    # Opposing motion in an external PC2 must not leave a hard cut along
    # the local simulation mask. Neither the core nor the exterior may drift.
    import struct
    edges = np.array([e.vertices[:] for e in obj.data.edges])
    motion = np.repeat(base[None], len(pulled), axis=0).astype('<f4')
    motion[1:, :, 2] -= .015
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "base.pc2"
        path.write_bytes(struct.pack('<12siiffi', b'POINTCACHE2', 1, len(base),
                                     1., 1., len(motion)) + motion.tobytes())
        md = obj.modifiers.new("Original", 'MESH_CACHE')
        md.cache_format = 'PC2'
        md.filepath, md.frame_start = str(path), 1.
        for prop, axis in (('forward_axis', 1), ('up_axis', 2)):
            items = md.bl_rna.properties[prop].enum_items
            setattr(md, prop, next(x.identifier for x in items if x.value == axis))
        for mode in ('LIVE', 'MEMORY'):
            scene.frame_set(1)
            ctx.view_layer.objects.active = obj
            obj.select_set(True)
            obj.fluxsim_skin.playback_mode = mode
            assert (api.live_start() if mode == 'LIVE' else api.memory_start()) == {'FINISHED'}
            states = np.stack([sample(obj, base, f) for f in range(1, 33)])
            np.testing.assert_allclose(states[0], 0., atol=1.e-7)
            np.testing.assert_allclose(states[:, ~active], (motion-base)[:, ~active], atol=1.e-7)
            np.testing.assert_allclose(states[:, center], pulled[:, center], atol=1.e-6)
            if mode == 'LIVE':
                live_result = states
            else:
                np.testing.assert_allclose(states, live_result, atol=1.e-6)
            a, b = edges.T
            jump = abs(states[21, a, 2]-states[21, b, 2]).max()
            assert jump < .014, jump
            assert api.live_stop() == {'FINISHED'}
        obj.modifiers.remove(md)
    scene.frame_set(1)
    print(f'CACHE_SEAM_OK max_jump={jump:.6f} core and exterior preserved')


def run():
    scene.frame_start, scene.frame_end = 1, 32
    scene.render.fps, scene.render.fps_base = 24, 1.
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=12, y_subdivisions=12, size=.24)
    obj = ctx.active_object
    base = coordinates(obj)
    center = int(np.argmin(np.linalg.norm(base, axis=1)))
    active = np.max(abs(base[:, :2]), axis=1) < .061
    assert active.sum() == 49
    group = obj.vertex_groups.new(name="Contact")
    group.add(np.flatnonzero(active).tolist(), 1., 'REPLACE')
    assert api.skin_enable() == {'FINISHED'}
    s = obj.fluxsim_skin
    s.group_name, s.gravity, s.collider = group.name, 0., collider()
    s.margin, s.pressure = .002, 3000000.
    s.resolution, s.layers, s.substeps, s.iterations = '9', 3, 5, 3
    scene.frame_set(1)
    meshes = set(bpy.data.meshes.keys())
    assert api.live_start() == {'FINISHED'}
    assert obj.hide_get() and len(previews()) == 1
    motion = np.stack([sample(obj, base, f) for f in range(1, 33)])
    assert np.max(abs(motion[:4])) < 1.e-6
    assert np.max(abs(motion[:, ~active])) < 1.e-6
    peak = -motion[8:13, center, 2].min()
    tail = abs(motion[-3:, center, 2]).max()
    assert peak > 1.e-4 and tail < peak * .5, (peak, tail)
    print(f'LIVE_MOTION indentation={peak:.7f} residual={tail:.7f}')

    # Playback wrap, then rewind while compressed: both must discard solver history.
    replay = np.stack([sample(obj, base, f) for f in range(1, 11)])
    np.testing.assert_allclose(replay, motion[:10], atol=1.e-6)
    np.testing.assert_allclose(sample(obj, base, 1), 0., atol=1.e-6)
    assert api.live_stop() == {'FINISHED'}
    check_clean(obj, base, meshes)
    with tempfile.TemporaryDirectory() as tmp:
        ctx.view_layer.objects.active = obj
        obj.select_set(True)
        s.directory = tmp
        assert api.fem_bake() == {'FINISHED'}
        for frame in (1, 10, 13, 21, 32, 1):
            scene.frame_set(frame)
            evaluated = obj.evaluated_get(ctx.evaluated_depsgraph_get())
            np.testing.assert_allclose(coordinates(evaluated), base+motion[frame-1], atol=1.e-6)
        assert api.fem_unlink() == {'FINISHED'}

    # Slide the probe while pressing, then lift it. Friction alone must not tow
    # the surface after separation; explicit grasp holds until its release key.
    for f, x in ((9, 0.), (13, .008), (32, .008)):
        s.collider.location.x = x
        s.collider.keyframe_insert(data_path='location', index=0, frame=f)

    def trajectory():
        scene.frame_set(1)
        assert api.live_start() == {'FINISHED'}
        result = np.stack([sample(obj, base, f) for f in range(1, 33)])
        assert api.live_stop() == {'FINISHED'}
        return result

    s.static_friction = 0.
    smooth = trajectory()
    s.static_friction = .9
    rough = trajectory()
    shift = (rough[12, center, 0]-smooth[12, center, 0])
    assert shift > 1.e-5 and abs(rough[21, center, 2]) < .001, shift
    for f, value in ((9, 0.), (10, 1.), (23, 0.)):
        s.grasp = value
        s.keyframe_insert(data_path='grasp', frame=f)
    bag = obj.animation_data.action.layers[0].strips[0].channelbag(obj.animation_data.action_slot)
    for key in bag.fcurves[0].keyframe_points:
        key.interpolation = 'CONSTANT'
    pulled = trajectory()
    lift = pulled[21, center, 2]
    assert lift > .005 and abs(pulled[-1, center, 2]) < lift*.2, lift
    scene.frame_set(22)
    assert api.live_start() == {'FINISHED'}
    np.testing.assert_allclose(sample(obj, base, 22), pulled[21], atol=1.e-6)
    assert api.live_stop() == {'FINISHED'}
    # Editing the formerly hidden controls should affect the next step,
    # without resetting the current pull or losing its release key.
    scene.frame_set(19)
    assert api.live_start() == {'FINISHED'}
    original = s.mass, s.mu, s.iterations, s.grasp_radius
    s.mass, s.mu, s.iterations = 1.5, 2.*s.mu, s.iterations+1
    s.grasp_radius *= 1.1
    tuned = sample(obj, base, 20)
    assert tuned[center, 2] > .005
    assert np.max(abs(tuned-pulled[19])) > 1.e-6
    for f in range(21, 33):
        tail = sample(obj, base, f)
    assert abs(tail[center, 2]) < .001
    assert api.live_stop() == {'FINISHED'}
    s.mass, s.mu, s.iterations, s.grasp_radius = original
    scene.frame_set(1)
    assert api.memory_start() == {'FINISHED'}
    np.testing.assert_allclose(sample(obj, base, 22), pulled[21], atol=1.e-6)
    assert api.live_stop() == {'FINISHED'}
    print(f'GRASP_OK tangential={shift:.6f} lift={lift:.6f} release={pulled[-1, center, 2]:.6f}')
    check_reference(obj, base, active, center, pulled)

    # Leave the second preview running so unregister must perform the cleanup.
    ctx.view_layer.objects.active = obj
    obj.select_set(True)
    assert api.live_start() == {'FINISHED'}
    assert obj.hide_get() and len(previews()) == 1
    return obj, base, meshes


if installed:
    assert bpy.ops.preferences.addon_enable(module=module) == {'FINISHED'}
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import fluxsim
    fluxsim.register()
try:
    obj, base, meshes = run()
finally:
    if installed:
        assert bpy.ops.preferences.addon_disable(module=module) == {'FINISHED'}
    else:
        fluxsim.unregister()
assert tuple(bpy.app.handlers.frame_change_post) == handlers
scene.frame_set(2)
check_clean(obj, base, meshes)
print('LIVE_CONTACT_OK pressure release boundary rewind source stop unregister')
