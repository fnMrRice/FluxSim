"""Exercise real XPBD previews and record the Physics and sidebar draw calls."""
from pathlib import Path
import sys
from types import SimpleNamespace

import bpy


if not bpy.app.background or '--factory-startup' not in sys.argv or bpy.data.filepath:
    raise RuntimeError("请在独立的 Blender 工厂后台进程中运行")
installed = '--installed' in sys.argv
module = 'bl_ext.user_default.fluxsim'
ctx, scene, api = bpy.context, bpy.context.scene, bpy.ops.fluxsim
CACHE = 'fluxsim_tissue_cache'


class Layout:
    """Record bindings, accounting for Blender's inherited active/enabled flags."""
    active = enabled = True

    def __init__(self, record, parent=None, panel_id=None):
        self.record, self.parent, self.panel_id = record, parent, panel_id

    @property
    def usable(self):
        return self.active and self.enabled and (not self.parent or self.parent.usable)

    def row(self, **kwargs):
        return Layout(self.record, self, self.panel_id)

    column = grid_flow = box = split = row

    def panel(self, key, **kwargs):
        self.record.panels.append(key)
        header = Layout(self.record, self, key)
        body = None if key == CACHE and self.record.folded else Layout(self.record, self, key)
        return header, body

    def prop(self, owner, key, *args, **kwargs):
        assert key in owner.bl_rna.properties, key
        assert owner.id_data == self.record.source, (key, owner.id_data)
        self.record.props[key] = self

    prop_search = prop

    def template_list(self, name, ident, owner, items, current, index, **kwargs):
        self.prop(owner, items)
        self.prop(current, index)

    def operator(self, key, **kwargs):
        self.record.ops.append((key, self))
        return SimpleNamespace()

    def label(self, **kwargs):
        pass

    separator = label


def draw(panel, source, folded):
    if panel is fluxsim.tissue_ui.FLUXSIM_PT_Tissue:
        assert panel.poll(ctx)
    record = SimpleNamespace(source=source, folded=folded, panels=[], props={}, ops=[])
    panel.draw(SimpleNamespace(layout=Layout(record)), ctx)
    assert record.panels.count(CACHE) == 1
    return record


def check_preview(panel, obj, folded, baseline, realtime):
    result = draw(panel, obj, folded)
    assert result.panels == baseline.panels, (panel.__name__, result.panels)
    assert ('use_realtime' in result.props) != folded
    for key, item in baseline.props.items():
        if item.panel_id != CACHE:
            assert key in result.props, key
            if realtime:
                assert result.props[key].usable == item.usable, key
    if folded:
        assert not any(item.panel_id == CACHE for item in result.props.values())
        return
    if realtime:
        assert result.props['use_realtime'].usable
        for key in ('cache_slots', 'cache_start', 'cache_end', 'frame_step', 'use_disk_cache'):
            assert result.props[key].panel_id == CACHE and not result.props[key].usable, key
        assert any(key == 'fluxsim.cache_calculate' for key, _ in result.ops)
        for key, item in result.ops:
            if item.panel_id == CACHE and key != 'fluxsim.live_stop':
                assert not item.usable, key
    else:
        assert any(k == 'fluxsim.live_stop' and item.usable for k, item in result.ops)
        assert any(k == 'fluxsim.memory_to_disk' for k, _ in result.ops)


def test():
    scene.frame_start, scene.frame_end = 1, 4
    scene.frame_set(1)
    other = ctx.object
    assert api.skin_enable() == {'FINISHED'}
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8, size=.18)
    obj = ctx.object
    group = obj.vertex_groups.new(name="Patch")
    group.add(list(range(len(obj.data.vertices))), 1., 'REPLACE')
    assert api.skin_enable() == {'FINISHED'}
    s = obj.fluxsim_skin
    s.group_name, s.resolution, s.substeps = group.name, '7', 3
    s.use_goal = s.use_edges = s.use_self_collision = True
    panels = (fluxsim.tissue_ui.FLUXSIM_PT_Tissue, fluxsim.ui.FLUXSIM_PT_Main)
    idle = {p: draw(p, obj, False) for p in panels}
    for record in idle.values():
        for key in ('mass', 'time_scale', 'goal_spring', 'pull', 'ball_size', 'iterations',
                    'field_wind', 'group_name', 'collider', 'mu', 'handle'):
            assert record.props[key].usable, key
    for realtime in (True, False):
        s.use_realtime = realtime
        assert (api.live_start() if realtime else api.memory_start()) == {'FINISHED'}
        scene.frame_set(2)
        assert obj.hide_get() and fluxsim.live.status()
        if realtime:
            s.mass, s.iterations = 2., 5
            scene.frame_set(3)
            patch = fluxsim.live._session.sim.solvers[0]
            assert patch._args[4] == 5 and abs(patch._fields[0, 0]-2.) < 1.e-6
            s.resolution = '9'
            scene.frame_set(4)
            assert fluxsim.live._session.sim.solvers[0]._n == 9
        # The viewport can focus the proxy or lose the active object entirely.
        for active in (fluxsim.live._session.preview, None):
            ctx.view_layer.objects.active = active
            for panel in panels:
                for folded in (False, True):
                    check_preview(panel, obj, folded, idle[panel], realtime)
        # Selecting a different tissue must not silently edit the hidden source.
        ctx.view_layer.objects.active = other
        for panel in panels:
            record = draw(panel, other, False)
            assert record.props['mu'].usable
            assert any(k == 'fluxsim.live_stop' and item.usable for k, item in record.ops)
            assert 'use_realtime' not in record.props
        assert api.live_stop() == {'FINISHED'}
        assert not obj.hide_get() and not fluxsim.live.status()
        ctx.view_layer.objects.active = obj
        obj.select_set(True)
    print('PREVIEW_UI_OK live RAM Physics sidebar folded expanded hidden proxy unrelated cache lockout')


if installed:
    assert bpy.ops.preferences.addon_enable(module=module) == {'FINISHED'}
    fluxsim = sys.modules[module]
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import fluxsim
    fluxsim.register()
try:
    test()
finally:
    if installed:
        assert bpy.ops.preferences.addon_disable(module=module) == {'FINISHED'}
    else:
        fluxsim.unregister()
