"""Real interactive + baked mesh-to-mesh contacts in Blender, using the same frame range."""
import bpy
import numpy as np
from pathlib import Path
from time import perf_counter
import sys

root = Path(__file__).resolve().parents[1]
installed = '--installed' in sys.argv
if installed:
    assert bpy.ops.preferences.addon_enable(module='bl_ext.user_default.fluxsim') == {'FINISHED'}
    from bl_ext.user_default import fluxsim
else:
    sys.path[:0] = [str(root), str(root / 'build' / 'deps')]
    import fluxsim
    fluxsim.register()
ctx = bpy.context
scene = ctx.scene
scene.frame_set(1)
p = scene.fluxsim_play
m = fluxsim.runtime.manager
api = bpy.ops.fluxsim
assert api.demo(kind='PAIR') == {'FINISHED'}
scarf = ctx.active_object
cushion, = [o for o in ctx.selected_objects if o != scarf]
assert scarf.fluxsim.self_collision and cushion.fluxsim.algorithm == 'XPBD_FEM' and p.mutual
assert p.sync
scene.render.fps = 24
scene.render.fps_base = 1.
try:
    assert api.start(multi=True) == {'FINISHED'}
    assert len(m.bodies) == 2
    states = []
    times = []
    for f in range(2,66):
        scene.frame_set(f)
        tick = perf_counter()
        m.step(ctx,1./24.)
        times.append((perf_counter()-tick)*1000.)
        state = tuple(b.solver.x.copy() for b in m.bodies)
        assert all(np.isfinite(a).all() and np.abs(a).max() < 10 for a in state)
        assert np.array_equal(state[1][0],m.bodies[1].solver.target[0])
        states.append(state)
    x,y = states[-1]
    assert x[:,2].max()>1.25 and x[:,2].min()<1.
    print("COUPLED_LIVE",m.simulation.device,"med_ms=%.2f"%np.median(times[4:]), "drape_z=%.4f..%.4f"%(x[:,2].min(),x[:,2].max()))
    m.stop()
    # A unilateral collider cannot push back on the soft body. Check the reciprocal change.
    scene.frame_set(1)
    m.start(ctx,[cushion])
    recoil = []
    for f in range(2,22):
        scene.frame_set(f)
        m.step(ctx,1./24.)
        recoil.append(abs(m.current.solver.x - states[f-2][1]).max())
    assert max(recoil) > .0001
    print('REACTION_OK max_delta=%.6f'%max(recoil))
    m.stop()
    # Force a short, deterministic CPU comparison and exercise a live device switch.
    scene.frame_set(1)
    p.compute='CPU'
    m.start(ctx,[scarf,cushion])
    for f in range(2,9):
        scene.frame_set(f)
        m.step(ctx,1./24.)
    assert m.simulation.device=='cpu'
    p.compute='CUDA'
    m.step(ctx,1./24.)
    assert m.simulation.device=='cuda:0'
    original_backend = cushion.fluxsim.backend
    if fluxsim.settings.HAS_WARP:
        for dev in ['WARP_CPU','WARP_CUDA']:
            p.compute=dev
            cushion.fluxsim.backend = dev
            m.step(ctx,1./24.)
            assert m.simulation.device.startswith('warp:')
            assert m.bodies[1].solver.backend_key == dev
            assert m.bodies[1].solver.volume.material_key[0] == m.simulation.device
            assert all(np.isfinite(b.solver.x).all() for b in m.bodies)
    cushion.fluxsim.backend = original_backend
    p.compute='AUTO'
    m.stop()
    for ob in [cushion,scarf]:
        ob.select_set(True)
    ctx.view_layer.objects.active = scarf
    p.bake_start, p.bake_end = 1, 21
    assert api.bake(multi=True) == {'FINISHED'}
    copies = {o.get('_flux_baked_from'):o for o in scene.objects if o.get('_flux_baked_from')}
    assert len(copies)==2
    peak = 0.
    for i,src in enumerate([scarf,cushion]):
        copy = copies[src]
        anim = copy.data.shape_keys.animation_data
        curves = anim.action.layers[0].strips[0].channelbag(anim.action_slot).fcurves
        assert len(curves)==1 and len(curves[0].keyframe_points)==2
        assert len(copy.data.shape_keys.key_blocks)==21
        for f in range(2,22):
            scene.frame_set(f)
            co = fluxsim.runtime.coords(copy.evaluated_get(ctx.evaluated_depsgraph_get()))
            peak = max(peak, float(np.max(np.abs(co-states[f-2][i]))))
    print('COUPLED_BAKE two_objects=2 samples=21 keys_each=2 max_err=%.7f'%peak)
    assert peak < 1.e-5
    print("COUPLED_OK")
finally:
    m.stop()
    if not installed:
        fluxsim.unregister()
