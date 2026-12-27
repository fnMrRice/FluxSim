"""blender -b --factory-startup --python-exit-code 1 -P tests/check_round_surface.py"""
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
if installed:
    assert bpy.ops.preferences.addon_enable(module=module) == {'FINISHED'}
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import fluxsim
    fluxsim.register()

ctx, op = bpy.context, bpy.ops.fluxsim.round_surface
mode = bpy.ops.object.mode_set
N = 15
mid = N*N//2
hidden = mid + 4*N
selection = {mid + x + N*y for x in range(-3, 4) for y in range(-6, 7)} - {hidden}


def select_patch(obj):
    bpy.ops.mesh.select_all(action='DESELECT')
    bm = bmesh.from_edit_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.verts[hidden].hide_set(True)
    for i in selection:
        bm.verts[i].select_set(True)
    bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)


def rejected(obj):
    def counts():
        return len(obj.vertex_groups), len(obj.modifiers), len(bpy.data.node_groups)
    before = counts()
    if op.poll():
        assert op() == {'CANCELLED'}
    assert ctx.mode == 'EDIT_MESH' and counts() == before


def sample(obj, frame):
    ctx.scene.frame_set(frame)
    ctx.view_layer.update()
    mesh = obj.evaluated_get(ctx.evaluated_depsgraph_get()).data
    assert (len(mesh.vertices), len(mesh.polygons)) == (2*N*N, 2*(N-1)**2)
    xyz = np.array([v.co[:] for v in mesh.vertices])
    assert np.isfinite(xyz).all()
    return xyz


def run(folder):
    # Two nearly coincident, disconnected ridges with coplanar subdivisions.
    xyz = np.array([(.01*x, .01*y, h - .005*abs(x))
                    for h in (0., -.0001) for y in range(-7, 8) for x in range(-7, 8)], '<f4')
    faces = [(i, i+1, i+1+N, i+N) for i in range(2*N*N) if i%N < N-1 and i//N%N < N-1]
    mesh = bpy.data.meshes.new("Ridges")
    mesh.from_pydata(xyz.tolist(), [], faces)
    mesh.update()
    obj = bpy.data.objects.new("Ridges", mesh)
    ctx.collection.objects.link(obj)
    bpy.ops.object.select_all(action='DESELECT')
    ctx.view_layer.objects.active = obj
    obj.select_set(True)
    mode(mode='EDIT')
    bpy.ops.mesh.select_all(action='DESELECT')
    rejected(obj)
    select_patch(obj)
    mode(mode='OBJECT')
    other = bpy.data.objects.new("Shared", mesh)
    ctx.collection.objects.link(other)
    mode(mode='EDIT')
    rejected(obj)
    mode(mode='OBJECT')
    other.data = mesh.copy()
    other.select_set(True)
    mode(mode='EDIT')
    assert len(ctx.objects_in_mode) == 2
    rejected(obj)
    mode(mode='OBJECT')
    other.select_set(False)

    rig = obj.vertex_groups.new(name="Spine")
    rig.add([mid], .35, 'REPLACE')
    path = Path(folder) / 'ridges.pc2'
    samples = np.stack((xyz, xyz + np.array([0., 0., .02], '<f4')))
    raw = struct.pack('<12siiffi', b'POINTCACHE2\0', 1, len(xyz), 1., 1., 2) + samples.tobytes()
    path.write_bytes(raw)
    cache = obj.modifiers.new("PC2", 'MESH_CACHE')
    cache.cache_format, cache.filepath, cache.frame_start = 'PC2', str(path), 1.
    for name, axis in (('forward_axis', 1), ('up_axis', 2)):
        items = cache.bl_rna.properties[name].enum_items
        setattr(cache, name, next(item.identifier for item in items if item.value == axis))
    sub = obj.modifiers.new("Sub", 'SUBSURF')
    shell = obj.modifiers.new("Shell", 'SOLIDIFY')
    sub.show_viewport = shell.show_viewport = False
    for f in (1, 2):
        np.testing.assert_allclose(sample(obj, f), samples[f-1], atol=1.e-7)
    mode(mode='EDIT')
    select_patch(obj)
    assert op(strength=1., iterations=6, rings=2, offset=0., limit=.003) == {'FINISHED'}
    assert ctx.mode == 'EDIT_MESH'
    bm = bmesh.from_edit_mesh(mesh)
    bm.verts.index_update()
    assert {v.index for v in bm.verts if v.select} == selection
    mode(mode='OBJECT')
    md = obj.modifiers[1]
    assert md.type == 'NODES' and list(obj.modifiers) == [cache, md, sub, shell]
    assert len(obj.vertex_groups) == 2 and abs(obj.vertex_groups['Spine'].weight(mid)-.35) < 1.e-6
    assert cache.deform_mode == 'OVERWRITE'
    inputs = {s.name: s.identifier for s in md.node_group.interface.items_tree
              if s.item_type == 'SOCKET' and s.in_out == 'INPUT'}
    assert '法向鼓起' in inputs
    protected = [i for i in range(len(xyz)) if i >= N*N or i == hidden or i//N in (0, N-1)
                 or abs(i%N - N//2) > 5]
    for f in (1, 2):
        base = samples[f-1]
        rounded = sample(obj, f)
        delta = rounded - base
        assert np.linalg.norm(delta, axis=1).max() <= .003001
        assert np.max(abs(delta[protected])) < 1.e-7
        assert rounded[mid, 2] < base[mid, 2] - 1.e-6
        assert abs(2*rounded[mid, 2] - rounded[mid-1, 2] - rounded[mid+1, 2]) < .00999
    getattr(md.properties.inputs, inputs['法向鼓起']).value = .001
    obj.update_tag()
    assert sample(obj, 2)[mid, 2] > rounded[mid, 2] + 1.e-5
    getattr(md.properties.inputs, inputs['强度']).value = 0.
    obj.update_tag()
    np.testing.assert_allclose(sample(obj, 2), samples[1], atol=1.e-7)
    np.testing.assert_array_equal(np.array([v.co[:] for v in mesh.vertices]), xyz)
    assert path.read_bytes() == raw
    cache.show_viewport = False


try:
    with tempfile.TemporaryDirectory() as folder:
        run(folder)
finally:
    if installed:
        assert bpy.ops.preferences.addon_disable(module=module) == {'FINISHED'}
    else:
        fluxsim.unregister()
print("ROUND_SURFACE_OK selection protection curvature offset PC2 order persistence")
