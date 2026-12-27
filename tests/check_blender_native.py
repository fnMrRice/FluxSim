"""blender -b --factory-startup --python-exit-code 1 -P tests/check_blender_native.py"""
from pathlib import Path
import sys
import bpy

if not bpy.app.background or '--factory-startup' not in sys.argv or bpy.data.filepath:
    raise RuntimeError("请在独立的 Blender 工厂后台进程中运行")
installed = '--installed' in sys.argv
module = 'bl_ext.user_default.fluxsim'
if installed:
    assert bpy.ops.preferences.addon_enable(module=module) == {'FINISHED'}
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import fluxsim
    fluxsim.register()

ctx, api = bpy.context, bpy.ops.fluxsim
scene = ctx.scene
scene.frame_start, scene.frame_end = 1, 8
scene.render.fps, scene.render.fps_base = 24, 1.
scene.frame_set(1)


def make(kind, x):
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=6, y_subdivisions=6, size=2.,
                                    location=(x, 0., -2. if kind == 'COLLISION' else 2.))
    obj = ctx.active_object
    arm = obj.modifiers.new("Rig", 'ARMATURE')
    sub = obj.modifiers.new("Smooth", 'SUBSURF')
    thick = obj.modifiers.new("Shell", 'SOLIDIFY')
    assert api.add_physics(kind=kind) == {'FINISHED'}
    mod = next(m for m in obj.modifiers if m.type == kind)
    assert list(obj.modifiers) == [arm, mod, sub, thick]
    # Sample the original vertex order, ahead of the two finishing modifiers.
    sub.show_viewport = thick.show_viewport = False
    if kind == 'COLLISION':
        assert obj.collision.use
        obj.collision.thickness_outer = .037
    else:
        pins = obj.vertex_groups.new(name="Belt")
        pins.add([v.index for v in obj.data.vertices if v.co.y > .99], 1., 'REPLACE')
        s = mod.settings
        s.mass = .43
        if kind == 'CLOTH':
            s.vertex_group_mass = pins.name
        else:
            s.use_goal, s.goal_default, s.vertex_group_goal = True, 1., pins.name
        mod.point_cache.frame_start, mod.point_cache.frame_end = 1, 8
    assert api.add_physics(kind=kind) == {'FINISHED'}
    assert list(obj.modifiers) == [arm, mod, sub, thick]
    if kind == 'COLLISION':
        assert abs(obj.collision.thickness_outer - .037) < 1.e-6
    else:
        assert abs(mod.settings.mass - .43) < 1.e-6
    return obj, mod


def cache_op(pair, op):
    obj, mod = pair
    scene.frame_set(1)
    for other in ctx.selected_objects:
        other.select_set(False)
    obj.select_set(True)
    ctx.view_layer.objects.active = obj
    assert op(kind=mod.type) == {'FINISHED'}


def check_motion(pair):
    obj, mod = pair
    evaluated = obj.evaluated_get(ctx.evaluated_depsgraph_get())
    assert len(obj.data.vertices) == len(evaluated.data.vertices) == 49
    verts = evaluated.data.vertices
    belt = [v.index for v in obj.data.vertices if v.co.y > .99]
    fixed = max((verts[i].co - obj.data.vertices[i].co).length for i in belt)
    drop = -min(v.co.z for v in verts)
    assert fixed < 1.e-4 and drop > .01, (mod.type, fixed, drop)
    print(f'NATIVE_MOTION {mod.type} pin_error={fixed:.7f} drop={drop:.5f}')


def check_skin_region():
    scene.frame_set(1)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8, size=2., location=(9., 0., 2.))
    obj = ctx.active_object
    rig = obj.vertex_groups.new(name="Spine")
    rig.add([40], .33, 'REPLACE')
    assert api.add_physics(kind='SOFT_BODY') == {'FINISHED'}
    soft = obj.modifiers[0].settings
    soft.vertex_group_goal = rig.name
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='DESELECT')
    import bmesh
    bm = bmesh.from_edit_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.verts[40].select = True
    assert api.skin_region(follow=.55, rings=2) == {'FINISHED'}
    bpy.ops.object.mode_set(mode='OBJECT')
    group = obj.vertex_groups[soft.vertex_group_goal]
    assert soft.use_goal and soft.goal_default == 1 and group != rig
    assert abs(rig.weight(40) - .33) < .00001
    assert abs(group.weight(40) - .55) < .00001
    assert group.weight(40) < group.weight(41) < group.weight(42) < group.weight(43) == 1.
    for frame in range(1, 9):
        scene.frame_set(frame)
    verts = obj.evaluated_get(ctx.evaluated_depsgraph_get()).data.vertices
    assert abs(verts[0].co.z) < .0001 and verts[40].co.z < -.0001
    print(f'SKIN_REGION_OK center={verts[40].co.z:.6f} outside={verts[0].co.z:.6f} rig_preserved')


try:
    collider = make('COLLISION', 0.)
    cloth = make('CLOTH', -3.)
    soft = make('SOFT_BODY', 3.)
    for frame in range(1, 9):
        scene.frame_set(frame)
    for pair in (cloth, soft):
        check_motion(pair)
    a, b = cloth[1].point_cache, soft[1].point_cache
    cache_op(cloth, api.bake)
    assert a.is_baked and not b.is_baked
    cache_op(soft, api.bake)
    assert a.is_baked and b.is_baked
    cache_op(cloth, api.free_bake)
    assert not a.is_baked and b.is_baked
    cache_op(soft, api.free_bake)
    assert not a.is_baked and not b.is_baked
    print('NATIVE_CACHE_OK isolated bake and free')
    check_skin_region()
finally:
    if installed:
        assert bpy.ops.preferences.addon_disable(module=module) == {'FINISHED'}
    else:
        fluxsim.unregister()

for obj, mod in (cloth, soft, collider):
    assert obj.modifiers[1] == mod
assert collider[0].collision.use and cloth[1].settings.vertex_group_mass == 'Belt'
assert soft[1].settings.vertex_group_goal == 'Belt'
print('BLENDER_NATIVE_OK modifier_order reuse motion cache persistence')
