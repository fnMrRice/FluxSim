"""blender -b --factory-startup --python-exit-code 1 -P tests/check_soft_layer.py"""
from importlib import import_module
from pathlib import Path
import sys
import tempfile

import bpy
from bl_ui import properties_physics_softbody as native


if not bpy.app.background or '--factory-startup' not in sys.argv or bpy.data.filepath:
    raise RuntimeError("请在独立的 Blender 工厂后台进程中运行")
installed = '--installed' in sys.argv
module = 'bl_ext.user_default.fluxsim' if installed else 'fluxsim'
ctx, api = bpy.context, bpy.ops.fluxsim
scene = ctx.scene
original = tuple(native.classes)


def check_panels():
    panels = import_module(module + '.soft_panels').CLASSES
    assert len(panels) == len(original)
    ids = tuple(p.bl_rna.identifier for p in panels)
    assert len(set(ids)) == len(panels)
    mapping = dict(zip((p.bl_rna.identifier for p in original), ids))
    assert not set(mapping).intersection(ids)
    for src, panel, name in zip(original, panels, ids):
        assert getattr(bpy.types, name) is panel
        assert (panel.bl_space_type, panel.bl_region_type, panel.bl_category) == ('VIEW_3D', 'UI', 'FluxSim')
        assert panel.bl_label == src.bl_label and callable(panel.draw)
        parent = getattr(src, 'bl_parent_id', '')
        assert (getattr(panel, 'bl_parent_id', '') or '') == (mapping[parent] if parent else '')
        if hasattr(src, 'draw_header'):
            assert callable(panel.draw_header)
    return ids


def check_existing(obj, md):
    assert list(obj.modifiers) == [md]
    soft = md.settings
    assert soft.use_goal and soft.vertex_group_goal == 'Rig'
    assert abs(soft.goal_default - .61) < 1.e-6 and abs(soft.mass - .37) < 1.e-6
    assert (md.point_cache.frame_start, md.point_cache.frame_end) == (1, 9)


def adopt_existing():
    bpy.ops.mesh.primitive_grid_add(size=.24, location=(1., 0., 0.))
    obj = ctx.active_object
    rig = obj.vertex_groups.new(name="Rig")
    rig.add([0], .84, 'REPLACE')
    md = obj.modifiers.new("Existing", 'SOFT_BODY')
    soft = md.settings
    soft.use_goal, soft.vertex_group_goal = True, rig.name
    soft.mass, soft.goal_default = .37, .61
    md.point_cache.frame_start, md.point_cache.frame_end = 1, 9
    assert api.skin_enable() == {'FINISHED'}
    assert obj.fluxsim_skin.enabled and obj.fluxsim_skin.soft_uid == md.persistent_uid
    check_existing(obj, md)
    assert api.skin_disable() == {'FINISHED'}
    assert not obj.fluxsim_skin.enabled
    check_existing(obj, md)
    return obj, md


def check_stack(obj, md, sub):
    assert [m.type for m in obj.modifiers] == ['SOFT_BODY', 'MESH_CACHE', 'SUBSURF']
    assert obj.modifiers[0] == md and obj.modifiers[2] == sub and sub.show_viewport
    assert abs(md.settings.mass - .43) < 1.e-6 and abs(md.settings.pull - .72) < 1.e-6


def bake_stack(folder):
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=12, y_subdivisions=12, size=.24)
    obj = ctx.active_object
    sub = obj.modifiers.new("Smooth", 'SUBSURF')
    shell = obj.modifiers.new("Shell", 'SOLIDIFY')
    assert api.skin_enable() == {'FINISHED'}
    s = obj.fluxsim_skin
    assert s.enabled and not s.soft_uid and list(obj.modifiers) == [sub, shell]
    assert api.soft_layer_add() == {'FINISHED'}
    md = obj.modifiers[0]
    assert md.type == 'SOFT_BODY' and s.soft_uid == md.persistent_uid
    md.settings.mass, md.settings.pull = .43, .72
    assert api.soft_layer_add() == {'FINISHED'}
    assert list(obj.modifiers) == [md, sub, shell] and s.soft_uid == md.persistent_uid
    assert abs(md.settings.mass - .43) < 1.e-6
    obj.modifiers.remove(shell)
    group = obj.vertex_groups.new(name="Local")
    ids = [v.index for v in obj.data.vertices if max(abs(v.co.x), abs(v.co.y)) < .061]
    assert len(ids) == 49
    group.add(ids, 1., 'REPLACE')
    s.group_name, s.gravity = group.name, 0.
    s.playback_mode, s.directory = 'DISK', str(folder)
    assert api.fem_bake() == {'FINISHED'}
    check_stack(obj, md, sub)
    cache = obj.modifiers[1]
    assert cache.persistent_uid == s.cache_uid and cache.cache_format == 'PC2'
    path = Path(bpy.path.abspath(cache.filepath)).resolve()
    assert path.parent == folder and path.stat().st_size == 32 + 5*169*12
    return obj, md, sub


with tempfile.TemporaryDirectory() as tmp:
    if installed:
        assert bpy.ops.preferences.addon_enable(module=module) == {'FINISHED'}
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import fluxsim
        fluxsim.register()
    try:
        ids = check_panels()
        scene.frame_start, scene.frame_end = 2, 6
        scene.gravity = (0., 0., 0.)
        scene.frame_set(2)
        existing = adopt_existing()
        stack = bake_stack(Path(tmp).resolve())
    finally:
        if installed:
            assert bpy.ops.preferences.addon_disable(module=module) == {'FINISHED'}
        else:
            fluxsim.unregister()
    assert not any(hasattr(bpy.types, name) for name in ids)
    assert tuple(native.classes) == original
    assert all(getattr(bpy.types, p.bl_rna.identifier) is p for p in original)
    check_existing(*existing)
    check_stack(*stack)
print(f'SOFT_LAYER_OK panels={len(ids)} adoption reuse settings order PC2 persistence')
