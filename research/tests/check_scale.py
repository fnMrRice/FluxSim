"""CPU-vs-GPU throughput of deformation, transfers and mesh update (no viewport drawing)."""
from pathlib import Path
import os
import sys
import time
import bpy
import numpy as np

root = Path(__file__).resolve().parents[1]
os.environ["WARP_CACHE_PATH"] = str(root / "build" / "warp_cache")
sys.path[:0] = [str(root), str(root / "build" / "deps")]
import fluxsim
from fluxsim.runtime import manager
fluxsim.register()
ctx = bpy.context
try:
    for side in (33, 161):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=side-1, y_subdivisions=side-1, size=2., location=(0,0,2))
        mesh = ctx.active_object
        g = mesh.vertex_groups.new(name="Top")
        ids = [v.index for v in mesh.data.vertices if v.co.y > .9999]
        g.add(ids,1.,'REPLACE')
        s = mesh.fluxsim
        s.pin_group = g.name
        s.substeps, s.iterations = 3, 5
        manager.start(ctx, [mesh])
        a = manager.current.solver
        for backend in ('CPU', 'WARP_CPU', 'CUDA', 'WGPU'):
            s.backend = backend
            manager.step(ctx,1./60,reset=True)
            times = []
            for i in range(24):
                t = time.perf_counter()
                manager.step(ctx,1./60)
                times.append((time.perf_counter()-t)*1000.)
            assert np.isfinite(a.x).all() and np.array_equal(a.x[ids], a.target[ids])
            print('SCALE', backend, 'n=%d m=%d med_ms=%.3f' % (len(a.x), len(a.pairs), np.median(times[4:])))
        manager.stop()
finally:
    fluxsim.unregister()
