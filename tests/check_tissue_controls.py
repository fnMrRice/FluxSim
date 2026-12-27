"""Real solver sensitivity, zero native modifiers, and playback parity."""
from pathlib import Path
import sys
import tempfile

import bpy
import numpy as np


if not bpy.app.background or '--factory-startup' not in sys.argv or bpy.data.filepath:
    raise RuntimeError("请在独立的 Blender 工厂后台进程中运行")
installed = '--installed' in sys.argv
module = 'bl_ext.user_default.fluxsim'
ctx, scene, api = bpy.context, bpy.context.scene, bpy.ops.fluxsim


def check(folder):
    scene.frame_start, scene.frame_end = 1, 9
    scene.frame_set(1)
    bpy.ops.mesh.primitive_cube_add(size=.055, location=(.014, .006, .04))
    probe = ctx.object
    for frame, height in ((1, .04), (4, .015), (6, .015), (9, .04)):
        probe.location.z = height
        probe.keyframe_insert(data_path='location', index=2, frame=frame)
    contacts = bpy.data.collections.new("Contact")
    scene.collection.children.link(contacts)
    contacts.objects.link(probe)
    bpy.ops.object.effector_add(type='WIND', location=(0., 0., -.2))
    wind = ctx.object
    wind.field.strength = 12.
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=12, y_subdivisions=12, size=.24)
    obj = ctx.object
    positions = np.array([v.co[:] for v in obj.data.vertices])
    active = np.flatnonzero(np.max(abs(positions[:, :2]), axis=1) < .061)
    group = obj.vertex_groups.new(name="Patch")
    group.add(active.tolist(), 1., 'REPLACE')
    control = obj.vertex_groups.new(name="Control")
    control.add(active[positions[active, 0] <= 0.].tolist(), .8, 'REPLACE')
    assert api.skin_enable() == {'FINISHED'}
    s = obj.fluxsim_skin
    assert not hasattr(s, 'soft_uid') and 'soft_layer_add' not in dir(api)
    assert not obj.modifiers
    s.group_name, s.resolution, s.layers = group.name, '9', 2
    s.substeps, s.iterations, s.field_wind = 4, 3, 0.
    s.directory = str(folder)
    s.collision_collection = contacts

    def run(**values):
        old = {name: getattr(s, name) for name in values}
        for name, value in values.items():
            setattr(s, name, value)
        _, data, info = fluxsim.tissue_cache.memory_bake(ctx, obj)
        for name, value in old.items():
            setattr(s, name, value)
        assert not obj.modifiers and np.isfinite(data).all()
        return data, info

    first, _ = run()
    direct, _ = run(collision_collection=None, collider=probe)
    np.testing.assert_array_equal(first, direct)
    assert np.min(first[..., 2]) < -.003
    changes = {
        'mass': dict(mass=3.), 'mass_group': dict(vertex_group_mass=control.name),
        'medium': dict(friction=25.), 'wind': dict(field_wind=2.),
        'goal': dict(use_goal=True, goal_spring=.995),
        'goal_group': dict(use_goal=True, vertex_group_goal=control.name, goal_friction=5.),
        'edges': dict(use_edges=True, pull=.9, bend=2., spring_length=95.),
        'diagonal': dict(use_edges=True, use_stiff_quads=True, shear=.9),
        'spring_group': dict(use_edges=True, vertex_group_spring=control.name),
        'sampling': dict(use_edge_collision=False, use_face_collision=False),
        'self': dict(use_self_collision=True, ball_size=1.1, ball_stiff=5.),
        'choke': dict(choke=90.),
    }
    for name, settings in changes.items():
        data, _ = run(**settings)
        assert np.max(abs(data-first)) > 1.e-8, name
    uniform, _ = run(use_edges=True, spring_length=90.)
    plastic, _ = run(use_edges=True, spring_length=90., plastic=100.)
    assert np.max(abs(uniform-plastic)) > 1.e-8
    assert not any(folder.iterdir())

    s.use_edges, s.plastic, s.spring_length = True, 30., 95.
    s.use_goal, s.vertex_group_goal, s.use_self_collision = True, control.name, True
    s.use_auto_step, s.step_min, s.step_max = True, 2, 8
    s.use_diagnose, s.use_estimate_matrix = True, True
    s.field_wind, s.aero = 1., 1.
    expected, info = run()
    assert '峰值子步' in info and '[R | t' in info and '误差' in info
    scene.frame_set(1)
    assert api.live_start() == {'FINISHED'}
    buff = []
    for frame in range(1, 10):
        scene.frame_set(frame)
        session = fluxsim.live._session
        assert not obj.modifiers
        buff.append(np.array([v.co[:] for v in session.preview.data.vertices]))
    assert 2 <= session.sim.max_steps <= 8
    assert api.live_stop() == {'FINISHED'}
    np.testing.assert_allclose(buff, expected, atol=1.e-6)
    assert api.fem_bake() == {'FINISHED'}
    assert [m.type for m in obj.modifiers] == ['MESH_CACHE']
    path = Path(bpy.path.abspath(obj.modifiers[0].filepath))
    raw = np.fromfile(path, dtype='<f4', offset=32).reshape(expected.shape)
    np.testing.assert_allclose(raw, expected, atol=1.e-6)
    assert api.fem_unlink() == {'FINISHED'} and not obj.modifiers
    # An unrelated native simulation must never get adopted, reordered or removed.
    existing = obj.modifiers.new("Unrelated", 'SOFT_BODY')
    existing.settings.mass = .37
    assert api.memory_start() == {'CANCELLED'}
    assert api.skin_disable() == {'FINISHED'}
    assert list(obj.modifiers) == [existing] and abs(existing.settings.mass-.37) < 1.e-6
    print(f"TISSUE_CONTROLS_OK effects={len(changes)+1} live=memory=pc2 native=0")


if installed:
    assert bpy.ops.preferences.addon_enable(module=module) == {'FINISHED'}
    fluxsim = sys.modules[module]
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import fluxsim
    fluxsim.register()
try:
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp))
finally:
    if installed:
        assert bpy.ops.preferences.addon_disable(module=module) == {'FINISHED'}
    else:
        fluxsim.unregister()
