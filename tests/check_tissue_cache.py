"""Exercise cache controls and persistent PC2 samples without native physics."""
from pathlib import Path
import sys
import tempfile

import bpy
import numpy as np


if not bpy.app.background or '--factory-startup' not in sys.argv or bpy.data.filepath:
    raise RuntimeError("请在独立的 Blender 工厂后台进程中运行")
installed = '--installed' in sys.argv
ctx, scene, api = bpy.context, bpy.context.scene, bpy.ops.fluxsim
module = 'bl_ext.user_default.fluxsim'


def create(folder, x):
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8,
                                   size=.18, location=(x, 0, 0))
    obj = ctx.object
    g = obj.vertex_groups.new(name="Skin")
    g.add(list(range(len(obj.data.vertices))), 1., 'REPLACE')
    assert api.skin_enable() == {'FINISHED'}
    s = obj.fluxsim_skin
    assert len(s.cache_slots) == 1
    s.group_name, s.directory, s.resolution, s.substeps = g.name, str(folder), '7', 3
    return obj


def test(folder):
    scene.frame_start, scene.frame_end = 1, 11
    scene.frame_set(1)
    a, b = create(folder, 0.), create(folder, 1.)
    s = b.fluxsim_skin
    s.use_disk_cache = True
    s.use_realtime = True
    assert s.playback_mode == 'LIVE' and not api.cache_add.poll() and not api.tissue_all.poll()
    assert api.live_start() == {'FINISHED'}
    s.use_realtime = False
    assert s.playback_mode == 'DISK' and not b.hide_get() and not fluxsim.live.status()
    assert (s.cache_start, s.cache_end) == (1, 11)
    s.cache_start, s.cache_end, s.frame_step = 2, 10, 2
    assert api.fem_bake() == {'FINISHED'}
    first = Path(bpy.path.abspath(b.modifiers[0].filepath))
    assert first.stat().st_size == 32+5*len(b.data.vertices)*12
    assert api.cache_add() == {'FINISHED'} and s.cache_index == 1
    assert not b.modifiers and first.exists()
    s.frame_step, s.cache_end = 3, 11
    s.cache_index = 0
    assert s.frame_step == 2 and s.cache_end == 10
    assert Path(bpy.path.abspath(b.modifiers[0].filepath)) == first
    s.cache_index = 1
    assert not b.modifiers and s.frame_step == 3 and s.cache_end == 11
    assert api.cache_remove() == {'FINISHED'} and s.cache_index == 0
    assert api.fem_unlink() == {'FINISHED'}
    s.use_disk_cache = False
    s.frame_step = 3
    assert api.tissue_all(action='BAKE') == {'FINISHED'}
    session = fluxsim.live._session
    assert len(session.companions) == 1 and a.hide_get() and b.hide_get()
    assert len(session.data) == 4
    scene.frame_set(9)
    xyz = np.array([v.co[:] for v in session.preview.data.vertices])
    np.testing.assert_allclose(xyz, (session.data[2]+session.data[3])*.5, atol=1.e-6)
    assert api.memory_to_disk() == {'FINISHED'}
    assert not a.hide_get() and not b.hide_get()
    for obj in [a,b]:
        assert [m.type for m in obj.modifiers] == ['MESH_CACHE']
    scene.frame_set(9)
    result = b.evaluated_get(ctx.evaluated_depsgraph_get())
    np.testing.assert_allclose(xyz, [v.co[:] for v in result.data.vertices], atol=1.e-6)
    assert api.tissue_all(action='FREE') == {'FINISHED'}
    assert first.exists() and not a.modifiers and not b.modifiers
    assert api.tissue_all(action='UPDATE') == {'FINISHED'}
    assert fluxsim.live._session.end == 9
    assert api.live_stop() == {'FINISHED'}
    print("TISSUE_CACHE_OK realtime lockout slots RAM step PC2 batch")


if installed:
    assert bpy.ops.preferences.addon_enable(module=module) == {'FINISHED'}
    fluxsim = sys.modules[module]
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import fluxsim
    fluxsim.register()
try:
    with tempfile.TemporaryDirectory() as name:
        test(Path(name))
finally:
    if installed:
        assert bpy.ops.preferences.addon_disable(module=module) == {'FINISHED'}
    else:
        fluxsim.unregister()
