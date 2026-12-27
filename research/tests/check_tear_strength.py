"""Regional strain thresholds on an actual 2x2 Blender cloth, before/after splits."""
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
import sys

import bpy
import numpy as np

if '--installed' in sys.argv:
    addon = 'bl_ext.user_default.fluxsim'
    assert bpy.ops.preferences.addon_enable(module=addon) == {'FINISHED'}
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    addon = 'fluxsim'

Seam = import_module(addon + '.tearing').Seam
split = import_module(addon + '.tear_mesh').split


def check(automatic, delay):
    initial = np.array([(10*x, 10*y, 0) for y in range(3) for x in range(3)], np.float32)
    mesh = bpy.data.meshes.new("Strength")
    try:
        mesh.from_pydata(initial.tolist(), [], [(i, i+1, i+4, i+3) for i in (0, 1, 3, 4)])
        mesh.update()
        if not automatic:
            mark = mesh.attributes.new('flux_tear', 'BOOLEAN', 'EDGE')
            for edge in mesh.edges:
                mark.data[edge.index].value = all(v % 3 == 1 for v in edge.vertices)
        mapping = split(mesh, all_internal=automatic)
        loops = np.array([loop.vertex_index for loop in mesh.loops], np.int32)
        counts = np.array([face.loop_total for face in mesh.polygons], np.int32)
        display_edges = np.array([tuple(edge.vertices) for edge in mesh.edges], np.int32)
    finally:
        bpy.data.meshes.remove(mesh)

    seam = Seam(mapping, initial, loops, counts, automatic)
    cfg = SimpleNamespace(max_strain=20., tear_delay=delay)
    for bad in (np.ones(10), np.zeros(9), np.full(9, -1.), np.full(9, np.nan), np.full(9, np.inf)):
        try:
            seam.set_strength(bad)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid strength map accepted')
    factors = np.full(9, 4., np.float32)
    factors[[1, 4, 7]] = (.5, 1., 2.)  # Same loading, 10%, 20% and 40% rupture limits.
    seam.set_strength(factors)
    factors.fill(1.)  # The caller's array may be reused after binding.

    def bind():
        sim = SimpleNamespace(x=initial[seam.origin], pairs=seam.ids[display_edges],
                              types=np.zeros(len(display_edges), np.int32))
        seam.bind(sim)
        np.testing.assert_array_equal(seam.origin[seam.ids], mapping)

    def load(length):
        pos = initial[seam.origin].copy()
        pos[:, 0] = (seam.origin % 3) * length
        seam.sample(pos, np.full(len(display_edges), 10., np.float32),
                    np.ones(len(pos), bool), cfg, .01)

    bind()
    for count, (vertex, at_limit) in enumerate(((1, 11.), (4, 12.), (7, 14.))):
        load(at_limit)
        assert seam.count == count and seam.exposure[vertex] == 0.
        if delay:
            load(at_limit + .1)
            load(10.)  # Interrupted exposure must not carry through to failure.
            load(at_limit + .1)
            assert seam.count == count
        load(at_limit + .1)
        assert seam.count == count+1 and seam.broken[vertex]
        old = seam.origin.copy()
        parents = seam.commit()
        assert parents is not None
        np.testing.assert_array_equal(old[parents], seam.origin)
        bind()
    seam.commit(reset=True)
    np.testing.assert_array_equal(seam.ids, mapping)
    assert not seam.count and not seam.broken.any() and not seam.exposure.any()
    bind()
    load(11.1)
    if delay:
        assert not seam.count
        load(11.1)
    assert seam.count == 1 and seam.broken[1]
    print('TEAR_STRENGTH_OK', 'ALL' if automatic else 'MARKED', 'delay=', delay,
          'limits=10/20/40% rebind reset')


for scope in (False, True):
    for seconds in (0., .02):
        check(scope, seconds)
