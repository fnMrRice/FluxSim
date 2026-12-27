"""Moving pins, hot solver changes and heterogeneous coupled baking in Blender."""
from itertools import combinations
from pathlib import Path
import sys

import bpy
import numpy as np

root = Path(__file__).resolve().parents[1]
installed = '--installed' in sys.argv
if installed:
    assert bpy.ops.preferences.addon_enable(module='bl_ext.user_default.fluxsim') == {'FINISHED'}
    from bl_ext.user_default import fluxsim
else:
    sys.path[:0] = [str(root), str(root / 'build' / 'deps')]
    import fluxsim
    fluxsim.register()

ctx, api = bpy.context, bpy.ops.fluxsim
scene, manager = ctx.scene, fluxsim.runtime.manager
scene.render.fps, scene.render.fps_base = 24, 1.
methods = ('VERLET', 'MASS_SPRING', 'PD', 'XPBD')


def step(frame):
    scene.frame_set(frame)
    manager.step(ctx, 1. / 24.)
    for body in manager.bodies:
        a = body.solver
        assert np.isfinite(a.x).all() and np.isfinite(a.vel).all() and np.abs(a.x).max() < 20.
        np.testing.assert_array_equal(a.x[~a.free], a.target[~a.free])


def switch(body, method):
    a = body.solver
    old = (a.x.copy(), a.vel.copy(), a.target.copy())
    assert np.any(a.vel)
    body.source.fluxsim.algorithm = method
    body.prepare(body.source.evaluated_get(ctx.evaluated_depsgraph_get()))
    assert body.solver is a and body.source.fluxsim.algorithm == method
    for before, now in zip(old, (a.x, a.vel, a.target)):
        np.testing.assert_array_equal(before, now)


def skirt():
    scene.frame_set(1)
    assert api.demo(kind='FOLLOW') == {'FINISHED'}
    obj = ctx.active_object
    paths = {}
    for method in methods:
        scene.frame_set(1)
        obj.fluxsim.algorithm, obj.fluxsim.backend = method, 'CPU'
        manager.start(ctx, [obj])
        a = manager.current.solver
        fixed = ~a.free
        assert fixed.any() and a.free.any()
        origin = a.x[fixed].copy()
        offsets = []
        for frame in range(2, 22):
            step(frame)
            offsets.append((a.x - a.target)[a.free])
        paths[method] = np.asarray(offsets)
        assert np.max(np.abs(a.x[fixed] - origin)) > .05
        assert np.max(np.abs(paths[method])) > .005, method
        manager.stop()
    for left, right in combinations(methods, 2):
        assert np.max(np.abs(paths[left] - paths[right])) > 1.e-5, (left, right)
    scene.frame_set(1)
    manager.start(ctx, [obj])
    step(2)
    for frame, method in enumerate(methods, start=3):
        switch(manager.current, method)
        step(frame)
    manager.stop()
    print('ALGORITHMS_OK moving_pins distinct_response state_preserved', *methods)


def pair():
    scene.frame_set(1)
    assert api.demo(kind='PAIR') == {'FINISHED'}
    scarf = ctx.active_object
    cushion, = [obj for obj in ctx.selected_objects if obj != scarf]
    p = scene.fluxsim_play
    assert p.mutual
    scarf.fluxsim.algorithm, scarf.fluxsim.backend = 'VERLET', 'CPU'
    cushion.fluxsim.algorithm, cushion.fluxsim.backend = 'XPBD_FEM', 'CUDA'
    assert api.start(multi=True) == {'FINISHED'}
    cloth, skin = manager.bodies
    assert cloth.source == scarf and skin.source == cushion
    volume = skin.solver.volume
    frames = []
    for f in range(1, 17):
        if f == 10:
            switch(cloth, 'PD')
        if f > 1:
            step(f)
        assert p.mutual and scarf.fluxsim.backend == 'CPU'
        assert cushion.fluxsim.algorithm == 'XPBD_FEM' and skin.solver.backend_key == 'CUDA'
        assert skin.solver.volume is volume and volume.material_key[0] == 'cuda:0'
        if f <= 5:
            frames.append((cloth.solver.x.copy(), skin.solver.x.copy()))
    manager.stop()

    # Replay the exact initial configuration, before the live algorithm switch.
    scarf.fluxsim.algorithm = 'VERLET'
    p.bake_start, p.bake_end = 1, 5
    scarf.select_set(True)
    cushion.select_set(True)
    ctx.view_layer.objects.active = scarf
    assert api.bake(multi=True) == {'FINISHED'}
    copies = {o.get('_flux_baked_from'): o for o in scene.objects if o.get('_flux_baked_from')}
    assert set(copies) == {scarf, cushion}
    for frame, expected in enumerate(frames, 1):
        scene.frame_set(frame)
        for source, positions in zip((scarf, cushion), expected):
            copy = copies[source]
            assert len(copy.data.shape_keys.key_blocks) == 5
            actual = fluxsim.runtime.coords(copy.evaluated_get(ctx.evaluated_depsgraph_get()))
            np.testing.assert_allclose(actual, positions, atol=1.e-5, rtol=0.)
    print('HETEROGENEOUS_OK VERLET->PD CPU + XPBD_FEM CUDA mutual joint_bake=5')


try:
    skirt()
    pair()
finally:
    manager.stop()
    if not installed:
        fluxsim.unregister()
