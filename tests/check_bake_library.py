"""blender -b --factory-startup --python-exit-code 1 -P tests/check_bake_library.py"""
from contextlib import chdir
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import bpy
import numpy as np

sys.dont_write_bytecode = True
installed = '--installed' in sys.argv
if installed:
    assert bpy.ops.preferences.addon_enable(module='bl_ext.user_default.fluxsim') == {'FINISHED'}
    from bl_ext.user_default import fluxsim
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import fluxsim

SAMPLES = {1: 1., 4: 1.5, 7: 1.125}
QUAD = [(0., 0., 0.), (.5, 0., 0.), (.5, .5, 0.), (0., .5, 0.)]


def source(name, x):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(QUAD, [], [(0, 1, 2, 3)])
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    # Fully pinned: the expected trajectory is independent of the integrator.
    group = obj.vertex_groups.new(name='Pins')
    group.add([0, 1, 2, 3], 1., 'REPLACE')
    obj.fluxsim.pin_group = group.name
    obj.fluxsim.backend = 'CPU'
    for frame, z in SAMPLES.items():
        obj.location = (x, 0., z)
        obj.keyframe_insert('location', frame=frame)
    return obj


def select(*objects):
    bpy.ops.object.select_all(action='DESELECT')
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]


def library(obj):
    lib = obj.data.library
    assert lib and lib.filepath.startswith('//'), obj.name
    path = Path(bpy.path.abspath(lib.filepath)).resolve()
    assert path.parent == Path.cwd().resolve() / 'FluxSim-Vertices' and path.is_file()
    return path


def evaluated(obj):
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return np.array([ev.matrix_world @ v.co for v in ev.data.vertices])


def check():
    scene = bpy.context.scene
    caches = [o for o in scene.objects if o.get('_flux_baked_from')]
    by_source = {o['_flux_baked_from'].name: o for o in caches}
    assert len(caches) == 4 and set(by_source) == set('ABCD')
    a, b, c, d = [library(by_source[k]) for k in 'ABCD']
    assert len({a, b, c}) == 3 and c == d
    assert by_source['C'].data.library == by_source['D'].data.library
    assert all(k.library for k in bpy.data.shape_keys), 'Local shape-key copy left behind'
    for name, obj in by_source.items():
        src = scene.objects[name]
        assert obj.library is None and obj['_flux_baked_from'] == src
        assert src.library is None and src.data.library is None and not src.data.shape_keys
        keys = obj.data.shape_keys
        assert keys.library == obj.data.library and not keys.use_relative and len(keys.key_blocks) == 7
    for frame, z in SAMPLES.items():
        scene.frame_set(frame)
        for x, name in enumerate('ABCD'):
            np.testing.assert_allclose(evaluated(by_source[name]), np.array(QUAD) + (x, 0., z), atol=2e-6)


def check_sparse(name, expected):
    scene = bpy.context.scene
    baked = scene.objects[name]
    assert baked['_flux_baked_from'] == scene.objects['Skin']
    assert len(baked.data.vertices) == 4 and not baked.data.shape_keys
    carrier = baked['_flux_sample_cache']
    library(carrier)
    keys = carrier.data.shape_keys
    assert len(carrier.data.vertices) == 2 and len(keys.key_blocks) == len(expected)
    assert keys.library == carrier.data.library and all(k.library for k in bpy.data.shape_keys)
    peak = 0.
    for frame, xyz in enumerate(expected, 1):
        stored = [v.co for v in keys.key_blocks[frame - 1].data]
        np.testing.assert_allclose(stored, xyz[[1, 3]], atol=2e-6, rtol=0)
        scene.frame_set(frame)
        actual = evaluated(baked)
        np.testing.assert_allclose(actual, xyz, atol=2e-6, rtol=0)
        peak = max(peak, np.max(abs(actual - xyz)))
    return peak


def sparse_skin(project):
    api = bpy.ops.fluxsim
    scene = bpy.context.scene
    p = scene.fluxsim_play
    skin = source('Skin', 4)
    skin.fluxsim.mode = 'SKIN'
    skin.vertex_groups['Pins'].remove([1, 3])  # Noncontiguous indices exercise the remap.
    select(skin)
    p.external_bake = False
    assert api.bake() == {'FINISHED'}
    full = bpy.context.active_object
    assert not full.data.library and len(full.data.shape_keys.key_blocks) == 7
    expected = []
    for frame in range(1, 8):
        scene.frame_set(frame)
        expected.append(evaluated(full))
    for frame, z in SAMPLES.items():
        delta = expected[frame - 1] - (np.array(QUAD) + (4., 0., z))
        np.testing.assert_allclose(delta[[0, 2]], 0., atol=2e-6)
        if frame == 4:
            assert np.all(abs(delta[[1, 3], 2]) > .001), delta
    assert api.baked(render=False) == {'FINISHED'}
    fluxsim.runtime.remove_copy(full)

    p.external_bake = p.compact_skin = True
    assert api.bake() == {'FINISHED'}
    name = bpy.context.active_object.name
    before = check_sparse(name, expected)
    assert bpy.ops.wm.save_as_mainfile(filepath=project) == {'FINISHED'}
    assert bpy.ops.wm.open_mainfile(filepath=project) == {'FINISHED'}
    after = check_sparse(name, expected)
    print(f'SPARSE_SKIN_OK dynamic=2/4 frames=1..7 max_error={before:.7g} reload={after:.7g}')


def settle_cloth():
    """Warm-up holds the animated pins at the start and writes no extra keys."""
    scene = bpy.context.scene
    play = scene.fluxsim_play
    cloth = source('Drape', 5)
    cloth.vertex_groups['Pins'].remove([2, 3])
    cloth.fluxsim.follow_hz = cloth.fluxsim.max_offset = 0.
    play.mutual = False
    scene.frame_set(4)
    drop = []
    for warm in (0, 24):
        play.settle_frames = warm
        obj, = fluxsim.runtime.bake(bpy.context, [cloth])
        assert scene.frame_current == 4
        blocks = obj.data.shape_keys.key_blocks
        assert len(blocks) == 7
        xyz = np.asarray([p.co[:] for p in blocks[0].data])
        np.testing.assert_allclose(xyz[:2], np.array(QUAD[:2]) + (5., 0., 1.), atol=1e-6)
        drop.append(1. - xyz[2:, 2].mean())
        fluxsim.runtime.remove_copy(obj)
    assert abs(drop[0]) < 1e-6 and .1 < drop[1] < .8, drop
    play.settle_frames = 0
    print(f'SETTLE_OK samples=7 held=24 drop={drop[1]:.4f}')


def main():
    api = bpy.ops.fluxsim
    p = bpy.context.scene.fluxsim_play
    p.bake_start, p.bake_end = 1, 7
    p.external_bake = False
    select(source('A', 0), source('B', 1))
    assert api.bake(multi=True) == {'FINISHED'}
    a, b = bpy.context.selected_objects
    original = (a.data, b.data)
    assert all(not m.library and m.shape_keys for m in original)
    try:
        assert api.externalize() == {'CANCELLED'}
    except RuntimeError:  # Blender raises when an operator reports ERROR.
        pass
    assert (a.data, b.data) == original and all(len(m.shape_keys.key_blocks) == 7 for m in original)

    project = str(Path.cwd() / 'main.blend')
    assert bpy.ops.wm.save_as_mainfile(filepath=project) == {'FINISHED'}
    select(a)
    assert api.externalize() == {'FINISHED'}
    assert b.data == original[1] and not b.data.library
    first = library(a)
    snapshot = first.stat().st_mtime_ns, first.read_bytes()
    select(b)
    assert api.externalize() == {'FINISHED'}
    assert library(b) != first and library(a) == first

    select(source('C', 2), source('D', 3))
    p.external_bake = True
    assert bpy.ops.wm.save_as_mainfile(filepath=project) == {'FINISHED'}
    assert api.bake(multi=True) == {'FINISHED'}
    check()
    assert bpy.ops.wm.save_as_mainfile(filepath=project) == {'FINISHED'}
    assert bpy.ops.wm.open_mainfile(filepath=project) == {'FINISHED'}
    check()
    assert snapshot == (first.stat().st_mtime_ns, first.read_bytes())
    print('BAKE_LIBRARY_OK unsaved selected no-overwrite multi relative reload frames=1,4,7')
    sparse_skin(project)
    settle_cloth()


if __name__ == '__main__':
    assert bpy.app.background and not bpy.data.is_saved, 'Use -b --factory-startup'
    bpy.context.preferences.filepaths.save_version = 0
    if not installed:
        fluxsim.register()
    try:
        with TemporaryDirectory(prefix='fluxsim-bake-') as tmp, chdir(tmp):
            main()
    finally:
        if not installed:
            fluxsim.unregister()
