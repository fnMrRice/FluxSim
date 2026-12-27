"""Run with --factory-startup; exercise hot swapping on the actual animated skin demo."""
from pathlib import Path
import os
import time
import sys
import bpy
import numpy as np

root = Path(__file__).resolve().parents[1]
os.environ.setdefault("WARP_CACHE_PATH", str(root / 'build' / 'warp_cache'))
installed = '--installed' in sys.argv
if installed:
    assert bpy.ops.preferences.addon_enable(module='bl_ext.user_default.fluxsim') == {'FINISHED'}
    from bl_ext.user_default import fluxsim
else:
    sys.path[:0] = [str(root), str(root / 'build' / 'deps')]
    import fluxsim
    fluxsim.register()

ctx = bpy.context
m = fluxsim.runtime.manager
api = bpy.ops.fluxsim
scene = ctx.scene
p = scene.fluxsim_play
api.demo(kind='SKIN')
src = ctx.active_object
s = src.fluxsim
s.algorithm = 'FEM'
s.resolution = 12
p.compute = 'CPU'
dt = 1./24.


def run(dev):
    scene.frame_set(1)
    s.backend = dev
    m.start(ctx, [src])
    body = m.current
    solver = body.solver
    assert solver.volume and not solver.backend
    frames = []
    try:
        v = solver.volume
        assert v.material_key[0] == ('cuda:0' if dev == 'CUDA' else 'cpu')
        start = v.x.copy()
        times = []
        for frame in range(2, 54):
            scene.frame_set(frame)
            t = time.perf_counter()
            m.step(ctx, dt)
            times.append((time.perf_counter()-t)*1000.)
            frames.append(solver.x.copy())
            np.testing.assert_array_equal(solver.target[~solver.free], solver.x[~solver.free])
            assert np.isfinite(v.x).all() and np.max(np.abs(v.x)) < 12
        assert np.max(np.abs(start - v.x)) > .001
        assert np.max(np.linalg.norm(v.vel[~v.grid.boundary],axis=1)) > .0001
        print('VOLUME',dev,'nodes=%d tets=%d med_ms=%.3f' %
              (len(v.x),len(v.grid.tets),np.median(times[3:])))
        m.step(ctx,dt,reset=True)
        assert not v.vel.any() and not solver.vel.any()
    finally:
        m.stop()
    return np.array(frames)


try:
    cpu = run('CPU')
    gpu = run('CUDA')
    error = np.abs(cpu-gpu).max()
    print('VOLUME_CPU_CUDA max_err=%.7f' % error)
    assert error < .001
    s.algorithm = 'XPBD'
    scene.frame_set(1)
    m.start(ctx, [src])
    body = m.current
    a = body.solver
    a.kick((1., 0., 0.))
    for n, (algorithm, backend) in enumerate((
        ('PBD','CPU'), ('XPBD','CUDA'), ('FEM','CUDA'), ('XPBD_FEM','CUDA'),
        ('PBD_FEM','CPU'), ('FEM','CPU'), ('XPBD','CPU')), start=2):
        s.algorithm, s.backend = algorithm, backend
        # Explicitly disagree so using the scene's contact device for FEM fails.
        p.compute = 'CPU' if backend == 'CUDA' else 'CUDA'
        scene.frame_set(n)
        x, vel = a.x.copy(), a.vel.copy()
        body.prepare(src.evaluated_get(ctx.evaluated_depsgraph_get()))
        assert body.solver is a and np.array_equal(x, a.x) and np.array_equal(vel,a.vel)
        assert (a.volume is not None) == (algorithm in fluxsim.settings.FEM_ALGORITHMS)
        assert (a.backend is not None) == (algorithm != 'FEM')
        if a.volume:
            assert a.volume.material_key[0] == ('cuda:0' if backend == 'CUDA' else 'cpu')
        if a.backend:
            assert a.backend_key == backend
        m.step(ctx,dt)
        assert np.isfinite(a.x).all()
    print('SWITCH_OK surface FEM hybrid XPBD PBD CUDA CPU state_preserved')
    m.stop()
    api.demo(kind='CLOTH')
    cloth = ctx.active_object
    cloth.fluxsim.mode = 'SKIN'
    cloth.fluxsim.algorithm = 'FEM'
    try:
        m.start(ctx,[cloth])
    except ValueError as e:
        assert '封闭' in str(e) and not cloth.hide_get() and not m.bodies
    else:
        raise AssertionError('Open mesh accepted')
    print('VOLUME_OK open_mesh_rejected original_restored')
finally:
    m.stop()
    if not installed:
        fluxsim.unregister()
