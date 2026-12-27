"""Run against the *installed zip* from a private Blender extension repository."""
import os
import time
from pathlib import Path
import bpy
import numpy as np

ctx, scene = bpy.context, bpy.context.scene
mod = "bl_ext.user_default.fluxsim"
assert bpy.ops.preferences.addon_enable(module=mod) == {'FINISHED'}
from bl_ext.user_default.fluxsim import runtime, settings, cpu

root = Path(__file__).resolve().parents[1]
assert Path(runtime.__file__).resolve().is_relative_to(root / "build")
print("INSTALL_OK", bpy.app.version_string, runtime.__file__)
api, m = bpy.ops.fluxsim, runtime.manager
def control(a):
    assert api.control(action=a) == {'FINISHED'}

# Blender UI's actual edit-mode path. Full weight pins, half neutral hardness.
cube = ctx.active_object
cube.fluxsim.mode = 'SKIN'
assert cube.fluxsim.follow_hz > 1.
api.preset(preset='TISSUE')
assert cube.fluxsim.max_offset < .06
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='DESELECT')
import bmesh
bm = bmesh.from_edit_mesh(cube.data)
bm.verts.ensure_lookup_table()
bm.verts[0].select_set(True)
cube.fluxsim.paint_weight = 1.
assert api.assign(target='PIN') == {'FINISHED'}
cube.fluxsim.paint_weight = .25
assert api.assign(target='HARD') == {'FINISHED'}
bpy.ops.object.mode_set(mode='OBJECT')
pin = cube.vertex_groups[cube.fluxsim.pin_group]
hard = cube.vertex_groups[cube.fluxsim.hardness_group]
assert pin.weight(0)==1. and hard.weight(0)==.25 and hard.weight(1)==.5
assert api.start()=={'FINISHED'}
control("PAUSE")
assert m.paused
control("PUSH")
a = m.current.solver
assert np.linalg.norm(a.x[0]-a.target[0])<1e-7 and np.linalg.norm(a.x[1]-a.target[1])>0
control("RESET")
assert not a.vel.any()
control("STOP")
assert not cube.hide_get()
print("WEIGHT_EDIT_OK pin=1 hard=.25 neutral=.5 kick reset")

# Verify native greedy coloring beyond the 64-bit fast path.
star = np.array([[0, n] for n in range(1, 141)], np.int32)
order, offsets = cpu.ordering(141, star)
assert len(offsets)==141 and np.all(np.diff(offsets)==1)
assert np.array_equal(order,np.arange(140))

# Free fall, no force, inverted gravity, and soft-tissue oscillation.
api.demo(kind='CLOTH')
cloth = ctx.active_object
s = cloth.fluxsim
s.floor_enabled, s.collider, s.damping = False, None, 0.
api.start()
a = m.current.solver
start = a.x.copy()
for scale in (0., 1., -1.):
    s.gravity_scale = scale
    control("RESET")
    for _ in range(6):
        m.step(ctx, 1./60.)
    delta = (a.x - start).mean(axis=0)
    print("GRAVITY", scale, "dz=%.6f" % delta[2])
    assert abs(delta[2] + scale * .051775) < .0001
s.gravity_scale = 1.
api.preset(preset='TISSUE')
control("RESET")
z = []
for _ in range(100):
    m.step(ctx, 1./60.)
    z.append(float((a.x-start)[:,2].mean()))
assert min(z)<z[-1]-.001 and -.04<z[-1]<-.01
print("SOFT_TISSUE_OK min_dz=%.6f settled_dz=%.6f" % (min(z), z[-1]))
control("STOP")

scene.frame_set(1)
api.demo(kind='FOLLOW')
skirt = ctx.active_object
s = skirt.fluxsim
api.start()
a = m.current.solver
for algorithm in ('XPBD', 'PBD', 'VERLET'):
    reference = None
    s.algorithm = algorithm
    for key, *_ in settings.backend_items(s, ctx):
        scene.frame_set(1)
        s.backend = key
        control('RESET')
        assert a.backend_key == key and a is m.current.solver
        m.step(ctx, 1./24.)
        control('RESET')
        spans = []
        vals = []
        for i in range(2, 22):
            scene.frame_set(i)
            t = time.perf_counter()
            m.step(ctx, 1./24.)
            spans.append((time.perf_counter()-t)*1000.)
            vals.append(a.x.copy())
            assert np.array_equal(a.x[:108],a.target[:108]) and np.isfinite(a.x).all()
        actual = np.array(vals)
        if reference is None:
            reference = actual
        err = np.abs(actual-reference).max()
        print("BENCH",algorithm,key,a.backend.name, "n=%d m=%d med_ms=%.3f max_err=%.7f" %
              (len(a.x),len(a.light_pairs if a.light else a.pairs),np.median(spans),err))
        assert err<.003, err
    if algorithm=='XPBD':
        xpbd = reference
    else:
        if algorithm=='VERLET':
            assert a.light and len(a.light_pairs) < len(a.pairs)
        diff = np.abs(xpbd-reference).max()
        assert diff > 1e-4
        print("ALGORITHM_SWITCH_OK max_delta=%.6f" % diff)
s.backend = 'CPU'
s.algorithm = 'XPBD'
for isa in ('SCALAR', 'SSE2', 'SSE41', 'AVX2', 'AVX512', 'AUTO'):
    s.cpu_isa = isa
    control('STEP')
    assert m.current.solver.backend.isa == cpu.select_isa(isa)
control('RESET')
control('PAUSE')
control('STEP')
control('PAUSE')
assert not m.paused
scene.fluxsim_play.sync = True
scene.frame_set(22)
assert runtime.tick() is not None and m.frame==22
scene.frame_set(1)
assert runtime.tick() is not None and np.array_equal(a.x,a.target)
scene.fluxsim_play.sync = False
assert runtime.tick() is not None
control('STOP')
assert not m.bodies and not bpy.app.timers.is_registered(runtime.tick)
scene.fluxsim_play.bake_end=12
assert api.bake()=={'FINISHED'}
cache=ctx.active_object
assert cache.hide_render and len(cache.data.shape_keys.key_blocks)==12
api.baked(render=True)
assert not cache.hide_render and skirt.hide_render
api.baked(render=True)
api.baked(render=False)
assert ctx.active_object==skirt and not skirt.hide_get() and cache.hide_get()
print("PLAYBACK_OK timer seek bake render swap")
api.start()
import sys
# Exercise unregister without asking Windows to delete third-party DLLs still
# mapped by this python.exe. Uninstallation uses a fresh Blender process.
sys.modules[mod].unregister()
assert not hasattr(bpy.types.Object, "fluxsim") and not skirt.hide_get()
assert not bpy.app.timers.is_registered(runtime.tick)
sys.modules[mod].register()
print("DISABLE_OK mesh visibility timer")
print("PACKAGE_TESTS_PASS")
