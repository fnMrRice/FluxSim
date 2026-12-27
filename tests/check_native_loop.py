"""blender -b --factory-startup --offline-mode --disable-autoexec --python-exit-code 1 -P tests/check_native_loop.py

Measure two sequential, frame-exact traversals, not viewport drawing or dropped
frames. PointCache.info is sampled during rewind as well as at the last frame.
Timing is descriptive, not a cache-invalidation assertion.
"""
import sys
from pathlib import Path
from time import perf_counter

import bpy
import numpy as np


if not bpy.app.background or '--factory-startup' not in sys.argv or bpy.data.filepath:
    raise RuntimeError("Use an isolated Blender factory-startup background session")

ctx = bpy.context
scene = ctx.scene
N = 24
installed = '--installed' in sys.argv
module = 'bl_ext.user_default.fluxsim'
if installed:
    assert bpy.ops.preferences.addon_enable(module=module) == {'FINISHED'}
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import fluxsim
    fluxsim.register()
scene.frame_start, scene.frame_end = 1, N
scene.render.fps, scene.render.fps_base = 30, 1.


def traverse(obj, cache, tag, expect_info=None):
    xyz = np.empty((N, len(obj.data.vertices), 3), np.float32)
    elapsed = 0.
    for f in range(1, N+1):
        start = perf_counter()
        scene.frame_set(f)
        evaluated = obj.evaluated_get(ctx.evaluated_depsgraph_get())
        evaluated.data.vertices.foreach_get("co", xyz[f-1].ravel())
        elapsed += perf_counter() - start
        if f in (1, 2, N):
            print(f"LOOP {tag} f={f} baked={cache.is_baked} outdated={cache.is_outdated} "
                  f"info={cache.info!r}", flush=True)
            if expect_info is not None:
                assert not cache.is_outdated and cache.info == expect_info
    assert np.isfinite(xyz).all() and np.min(xyz[-1, :, 2]) < -.01
    print(f"TIME {tag} {elapsed*1000:.2f} ms, min_z={np.min(xyz[-1,:,2]):.5f}", flush=True)
    return xyz


def run(kind, bake, warm=False):
    scene.frame_set(1)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=12, y_subdivisions=12, size=2.,
                                    location=(0., 0., 3.))
    obj = ctx.active_object
    pins = obj.vertex_groups.new(name="Top")
    pins.add([v.index for v in obj.data.vertices if v.co.y > .99], 1., 'REPLACE')
    mod = obj.modifiers.new(kind, kind)
    if kind == 'SOFT_BODY':
        mod.settings.use_goal = True
        mod.settings.goal_default = 1.
        mod.settings.vertex_group_goal = pins.name
        mod.settings.use_edges = True
    else:
        mod.settings.vertex_group_mass = pins.name
    cache = mod.point_cache
    cache.frame_start, cache.frame_end, cache.frame_step = 1, N, 1
    cache.use_disk_cache = False
    scene.frame_set(1)
    if bake:
        start = perf_counter()
        with ctx.temp_override(point_cache=cache):
            result = bpy.ops.ptcache.bake(bake=True)
        assert result == {'FINISHED'} and cache.is_baked
        print(f"BAKE_TIME {kind} {(perf_counter()-start)*1000:.2f} ms", flush=True)
    if warm:
        scene.frame_set(2, subframe=.25)
        assert bpy.ops.fluxsim.warm_loop(kind=kind) == {'FINISHED'}
        assert scene.frame_current == 2 and scene.frame_subframe == .25
        assert not cache.is_baked and not cache.is_outdated
        warmed = cache.info
        print("WARM", kind, warmed)
    tag = kind + (' baked' if bake else ' warm' if warm else ' live')
    first = traverse(obj, cache, tag + ' pass1')
    # Compare the complete native summary without assuming an English locale.
    full = cache.info
    assert full and not cache.is_outdated
    if warm:
        assert warmed == full
    second = traverse(obj, cache, tag + ' pass2', full)
    error = np.max(np.abs(second-first))
    print(f"REPEAT {tag} max_difference={error:.8g} m", flush=True)
    assert cache.is_baked == bake and not cache.use_disk_cache
    assert error < 1.e-6
    bpy.data.objects.remove(obj, do_unlink=True)


for physics in ('SOFT_BODY', 'CLOTH'):
    for baked in (False, True):
        run(physics, baked)
    run(physics, False, warm=True)
if installed:
    assert bpy.ops.preferences.addon_disable(module=module) == {'FINISHED'}
else:
    fluxsim.unregister()
print('NATIVE_LOOP_OK')
