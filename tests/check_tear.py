"""Exercise the complete seam workflow on a moving animated cloth swatch."""
from pathlib import Path
import sys
import bpy
import bmesh
import numpy as np

root = Path(__file__).resolve().parents[1]
installed = '--installed' in sys.argv
if installed:
    assert bpy.ops.preferences.addon_enable(module='bl_ext.user_default.fluxsim') == {'FINISHED'}
    from bl_ext.user_default import fluxsim
else:
    sys.path.insert(0, str(root))
    import fluxsim
    fluxsim.register()

ctx = bpy.context
scene = ctx.scene
p = scene.fluxsim_play
m = fluxsim.runtime.manager
api = bpy.ops.fluxsim
scene.frame_set(1)
api.demo(kind='TEAR')
o = ctx.active_object
s = o.fluxsim
mesh = o.data
orig = (len(mesh.vertices), len(mesh.edges), len(mesh.polygons))
assert orig[0]==725
# The UI marker preserves UV seams and geometry.
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_mode(type='EDGE')
bpy.ops.mesh.select_all(action='DESELECT')
bm = bmesh.from_edit_mesh(mesh)
layer = bm.edges.layers.bool.get('flux_tear')
for e in bm.edges:
    if e[layer]: e.select_set(True)
assert api.mark(clear=True)=={'FINISHED'} and not s.tearing
assert api.mark(clear=False)=={'FINISHED'} and s.tearing
bpy.ops.object.mode_set(mode='OBJECT')
assert sum(x.value for x in mesh.attributes['flux_tear'].data)==24
p.compute = 'CUDA'
trajectory = []
try:
    for backend in ('CPU','CUDA'):
        scene.frame_set(1)
        s.backend = backend
        m.start(ctx,[o])
        body = m.current
        solver = body.solver
        seam = solver.seam
        assert len(seam.sources)==25 and len(solver.x)==750
        assert len(body.preview.data.uv_layers)==1
        assert len(body.preview.data.polygons)==orig[2]
        counts = [0]
        for frame in range(2,66):
            scene.frame_set(frame)
            m.step(ctx,1./24.)
            assert np.isfinite(solver.x).all() and np.max(np.abs(solver.x)) < 20
            np.testing.assert_array_equal(solver.x[~solver.free],solver.target[~solver.free])
            pairs = seam.exclusions[~seam.broken[seam.owners]]
            np.testing.assert_array_equal(solver.x[pairs[:,0]],solver.x[pairs[:,1]])
            if counts[-1]!=seam.count:
                print('RIP',backend,frame,seam.count)
            assert seam.count>=counts[-1]
            counts.append(seam.count)
            if backend=='CUDA':
                trajectory.append(solver.x.copy())
        gap = np.linalg.norm(solver.x[seam.exclusions[:,0]] - solver.x[seam.exclusions[:,1]],axis=1)
        print('RIP_RESULT',backend,'failed=',counts[-1],'peak_gap=',gap.max())
        assert len(set(counts))>=10 and counts[8]==0 and counts[-1]==25 and gap.max()>.25
        m.step(ctx,1./24.,reset=True)
        assert seam.count==0 and not seam.broken.any()
        m.stop()
        assert not o.hide_get() and mesh==o.data
    scene.frame_set(1)
    p.bake_start,p.bake_end=1,65
    out, = fluxsim.runtime.bake(ctx,[o])
    keys=out.data.shape_keys
    assert len(keys.key_blocks)==65 and len(out.data.vertices)==750
    action = keys.animation_data
    assert len(action.action.layers[0].strips[0].channelbag(action.action_slot).fcurves[0].keyframe_points)==2
    error = 0.
    for f in range(2,66):
        scene.frame_set(f)
        actual = fluxsim.runtime.coords(out.evaluated_get(ctx.evaluated_depsgraph_get()))
        error = max(error,float(np.max(np.abs(actual-trajectory[f-2]))))
    print('RIP_BAKE samples=65 timeline_keys=2 max_error=%.7g'%error)
    assert error < .00005
    assert orig==(len(mesh.vertices),len(mesh.edges),len(mesh.polygons))
    scene.frame_set(1)
    s.tear_threshold=50.
    m.start(ctx,[o])
    for f in range(2,29):
        scene.frame_set(f)
        m.step(ctx,1./24.)
    assert m.current.solver.seam.count==0
    print('TEAR_OK original preserved reset closed strong_seam')
finally:
    m.stop()
    if not installed:
        fluxsim.unregister()
