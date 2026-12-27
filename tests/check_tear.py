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


def check_strain_limit():
    from types import SimpleNamespace
    from importlib import import_module
    Seam = import_module(fluxsim.__name__ + '.tearing').Seam
    start = np.array([[0,0,0], [10,0,0]], np.float32)
    sim = SimpleNamespace(x=start, types=np.array([0]), pairs=np.array([[0,1]], np.int32))
    seam = Seam(np.array([0,1,1]), start, None, None, False)
    seam.bind(sim)
    free = np.array([False, True])
    cfg = SimpleNamespace(max_strain=20., tear_delay=0.)
    def elongate(length, reference=10.):
        x = np.array([[3.,4.,5.], [3.,4.+length,5.]], np.float32)
        seam.sample(x, np.array([reference], np.float32), free, cfg, .01)
    for length in (7.,10.,11.9,12.):
        elongate(length)
        assert seam.count == 0
    elongate(13., reference=13.)
    assert not seam.count
    elongate(12.01)
    assert seam.count == 1
    seam.commit(reset=True)
    cfg.tear_delay = .02
    for length in (13.,11.,13.):
        elongate(length)
        assert not seam.count
    elongate(13.)
    assert seam.count == 1
    print('STRAIN_OK 10->12 intact 10->12.01 torn compression rotation moving_rest duration')


check_strain_limit()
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
assert api.mark(clear=True)=={'FINISHED'} and s.tear_scope == 'OFF'
assert api.mark(clear=False)=={'FINISHED'} and s.tear_scope == 'MARKED'
bpy.ops.object.mode_set(mode='OBJECT')
assert sum(x.value for x in mesh.attributes['flux_tear'].data)==24
p.compute = 'CUDA'
trajectory = []
try:
    # Enabling fracture has no effect on the connected cloth until its limit is exceeded.
    s.backend, s.tear_scope = 'CPU', 'OFF'
    m.start(ctx,[o])
    intact = []
    for f in range(2, 29):
        scene.frame_set(f)
        m.step(ctx,1./24.)
        intact.append(m.current.solver.x.copy())
    m.stop()
    s.tear_scope = 'MARKED'
    results = []
    for backend in ('CPU','CUDA'):
        scene.frame_set(1)
        s.backend = backend
        m.start(ctx,[o])
        body = m.current
        solver = body.solver
        seam = solver.seam
        assert len(seam.sources)==25 and len(solver.x)==725 and body.display_size==750
        assert len(body.preview.data.uv_layers)==1
        assert len(body.preview.data.polygons)==orig[2]
        counts = [0]
        for frame in range(2,66):
            scene.frame_set(frame)
            m.step(ctx,1./24.)
            assert np.isfinite(solver.x).all() and np.max(np.abs(solver.x)) < 20
            np.testing.assert_array_equal(solver.x[~solver.free],solver.target[~solver.free])
            assert len(solver.x) == orig[0] + seam.count
            display = body.display_coords()
            unbroken = ~seam.broken[seam.mapping]
            np.testing.assert_array_equal(display[unbroken], solver.x[seam.mapping[unbroken]])
            if not counts[-1] and backend == 'CPU' and frame <= 28:
                np.testing.assert_array_equal(solver.x[:orig[0]], intact[frame-2])
            if counts[-1]!=seam.count:
                print('RIP',backend,frame,seam.count)
            assert seam.count>=counts[-1]
            counts.append(seam.count)
            if backend=='CUDA':
                trajectory.append(display)
        gap = np.linalg.norm(display[seam.mapping] - display,axis=1)
        results.append(counts)
        print('RIP_RESULT',backend,'failed=',counts[-1],'peak_gap=',gap.max())
        assert len(set(counts))>=10 and counts[8]==0 and counts[-1]==25 and gap.max()>.25
        m.step(ctx,1./24.,reset=True)
        assert seam.count==0 and not seam.broken.any() and len(solver.x)==725
        assert np.array_equal(seam.ids, seam.mapping) and not solver.vel.any()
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
    s.backend = 'CPU'
    s.max_strain = 500.
    m.start(ctx,[o])
    for f in range(2,29):
        scene.frame_set(f)
        m.step(ctx,1./24.)
        np.testing.assert_array_equal(m.current.solver.x, intact[f-2])
    assert m.current.solver.seam.count==0
    print('SAME_SOLVE_OK intact_frames=27 CPU_CUDA_counts_equal=',results[0]==results[1])
    m.stop()
    # With no markings at all, fracture should follow the material strain.
    mesh.attributes.remove(mesh.attributes['flux_tear'])
    s.max_strain, s.tear_scope = 20., 'ALL'
    scene.frame_set(1)
    m.start(ctx,[o])
    b = m.current
    seam = b.solver.seam
    for f in range(2,32):
        scene.frame_set(f)
        m.step(ctx,1./24.)
        assert np.isfinite(b.solver.x).all() and np.max(np.abs(b.solver.x)) < 12.
        assert np.array_equal(seam.origin[seam.ids],seam.mapping)
        assert not seam.broken[~b.solver.free[:725]].any()
        assert len(b.solver.x)==725+seam.count
    assert seam.count > 0 and seam.automatic
    print('AUTO_TEAR_OK unmarked',seam.count,'breaks', b.display_size,'corners')
    m.step(ctx,1./24.,reset=True)
    assert len(b.solver.x)==725 and seam.count==0
    assert orig==(len(mesh.vertices),len(mesh.edges),len(mesh.polygons))
    print('TEAR_OK original preserved reset closed strong_seam')
finally:
    m.stop()
    if not installed:
        fluxsim.unregister()
