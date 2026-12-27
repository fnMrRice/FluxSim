"""blender -b --factory-startup --python-exit-code 1 -P tests/check_effectors.py"""
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
import sys

import bpy
from mathutils import Matrix
import numpy as np


if not bpy.app.background or '--factory-startup' not in sys.argv or bpy.data.filepath:
    raise RuntimeError("请在独立的 Blender 工厂后台进程中运行")
installed = '--installed' in sys.argv
module = 'bl_ext.user_default.fluxsim' if installed else 'fluxsim'
ctx, source = bpy.context, bpy.context.object
positions = np.array([[.03, .02, .07], [.04, -.08, -.02]])
normals = np.array([[0., 0., 1.], [1., 0., .2]])
velocities = np.array([[.1, .5, .0], [0., .1, .5]])


def sampler():
    ctx.view_layer.update()
    return fields.sample(ctx.scene, ctx.evaluated_depsgraph_get(), source.fluxsim_skin, 1., source)


def response():
    return sampler()(positions, velocities, normals, .3)


def test_fields():
    s = source.fluxsim_skin
    assert sampler() is None
    for kind, key in fields.WEIGHTS.items():
        bpy.ops.object.effector_add(type=kind if kind != 'FLUID_FLOW' else 'FLUID')
        obj = ctx.object
        assert obj.field.type == kind
        if kind == 'TEXTURE':
            assert sampler() is None
            obj.field.texture = bpy.data.textures.new(name="Sample", type='BLEND')
        if kind == 'FLUID_FLOW':
            assert sampler() is None  # No domain assigned.
        else:
            original = response()
            assert np.isfinite(original).all() and np.any(original), kind
            setattr(s, 'field_'+key, .5)
            np.testing.assert_allclose(response(), original*.5)
            setattr(s, 'field_'+key, 0.)
            assert sampler() is None
            setattr(s, 'field_'+key, 1.)
        if kind == 'WIND':
            obj.field.z_direction = 'POSITIVE'
            assert np.any(response()[0]) and not np.any(response()[1])
            obj.field.use_max_distance, obj.field.distance_max = True, .01
            assert not np.any(response())
            s.field_collection = bpy.data.collections.new("Empty")
            assert sampler() is None
            s.field_collection = None
            s.field_all = 0.
            assert sampler() is None
            s.field_all = 1.
        bpy.data.objects.remove(obj, do_unlink=True)
    s.aero = 1.
    assert sampler() is None
    s.use_edges = True
    drag = response()
    assert (drag*velocities).sum() < 0.
    s.aerodynamics_type = 'LIFT_FORCE'
    lift = response()
    assert not np.allclose(drag, lift) and (lift*velocities).sum() < 0.
    assert not source.modifiers


def test_fluid_grid():
    # Two synthetic cells avoid creating a Mantaflow cache in an addon test.
    class Grid(list):
        def foreach_get(self, out):
            out[:] = self

    settings = SimpleNamespace(domain_resolution=(2, 1, 1), velocity_grid=Grid([1, 2, 3, 4, 5, 6]),
                               density_grid=Grid([.5, 1.]))
    md = SimpleNamespace(type='FLUID', fluid_type='DOMAIN', domain_settings=settings)
    domain = SimpleNamespace(modifiers=[md], bound_box=[(-1.,)*3, (1.,)*3], matrix_world=Matrix.Identity(4))
    obj = SimpleNamespace(evaluated_get=lambda graph: domain)
    lookup = fields._fluid(SimpleNamespace(source_object=obj, use_smoke_density=True), None, 1.)
    velocity, inside = lookup(np.array([[-.5, 0., 0.], [.5, 0., 0.], [1.5, 0., 0.]]))
    np.testing.assert_allclose(velocity, [[.5, 1., 1.5], [4., 5., 6.], [0., 0., 0.]])
    assert inside.ravel().tolist() == [True, True, False]


if installed:
    assert bpy.ops.preferences.addon_enable(module=module) == {'FINISHED'}
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import_module(module).register()
try:
    fields = import_module(module + '.effectors')
    test_fields()
    test_fluid_grid()
finally:
    if installed:
        assert bpy.ops.preferences.addon_disable(module=module) == {'FINISHED'}
    else:
        import_module(module).unregister()
print("EFFECTORS_OK 12 Blender fields + synthetic fluid grid, collection, falloff, SIMPLE / LIFT_FORCE")
