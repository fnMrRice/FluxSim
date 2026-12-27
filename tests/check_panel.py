"""Check the sidebar and Physics panels, RNA dropdowns and live preview controls."""
from pathlib import Path
import sys
import bpy

root = Path(__file__).resolve().parents[1]
installed = '--installed' in sys.argv
if installed:
    assert bpy.ops.preferences.addon_enable(module='bl_ext.user_default.fluxsim') == {'FINISHED'}
    from bl_ext.user_default import fluxsim
else:
    sys.path.insert(0, str(root))
    import fluxsim
    fluxsim.register()


class Rows:
    def __init__(self):
        self.rows = []

    def column(self, *, align):
        assert align
        return self

    def split(self, *, factor, align):
        assert align and 0. < factor < 1.
        self.rows.append([factor])
        return self

    def label(self, *, text):
        self.rows[-1].append(text)

    def prop(self, settings, field, *, text):
        assert text == '' and getattr(settings, field)
        self.rows[-1].append(field)


def check():
    ctx, mod = bpy.context, fluxsim.settings
    s = ctx.active_object.fluxsim
    assert (s.mode, s.algorithm, s.backend) == ('CLOTH', 'XPBD', 'CPU')
    assert 'solver' not in s.bl_rna.properties
    surface = ['XPBD', 'PBD', 'VERLET', 'MASS_SPRING', 'PD']
    volume = ['FEM', 'XPBD_FEM', 'PBD_FEM']
    extra = ['WARP_CUDA', 'WARP_CPU'] if mod.HAS_WARP else []
    for mode in ('CLOTH', 'SKIN'):
        s.mode = mode
        options = mod.algorithm_items(s, ctx)
        assert options is mod.algorithm_items(s, None)
        assert [i[0] for i in options] == (surface if mode == 'CLOTH' else surface + volume)
        for key, *_ in options:
            s.algorithm = key
            assert s.algorithm == key
            backends = mod.backend_items(s, ctx)
            assert backends is mod.backend_items(s, None)
            expected = ['CPU', 'CUDA'] + (['WGPU'] if key in surface else []) + extra
            assert [i[0] for i in backends] == (['CPU'] if key in {'PD','MASS_SPRING'} else expected)
            for dev, *_ in backends:
                s.backend = dev
                assert s.backend == dev
            row = Rows()
            fluxsim.ui._solver_rows(row, s)
            assert len(row.rows) == 2 and row.rows[0][0] == row.rows[1][0]
            assert [r[1:] for r in row.rows] == [['实现算法：', 'algorithm'], ['计算后端：', 'backend']]
    for key in volume:
        s.mode, s.algorithm, s.backend = 'SKIN', 'PBD', 'WGPU'
        s.algorithm = key
        assert s.backend == 'CPU'
        s.backend = 'CUDA'
        s.mode = 'CLOTH'
        assert s.algorithm == ('PBD' if key == 'PBD_FEM' else 'XPBD')
        assert s.backend == 'CUDA'
        try:
            s.algorithm = key
        except TypeError:
            pass
        else:
            raise AssertionError('Invalid cloth algorithm accepted')
    assert ctx.scene.fluxsim_play.compute == 'AUTO'
    print('PANEL_OK CLOTH=', len(surface), 'SKIN=',len(surface+volume),'dropdowns=2 backend_fallback=CPU warp=', mod.HAS_WARP)


def check_physics():
    ctx, api, live = bpy.context, bpy.ops.fluxsim, fluxsim.runtime.manager
    panel = fluxsim.ui.FLUXSIM_PT_Physics
    assert bpy.types.FLUXSIM_PT_physics is panel
    assert (panel.bl_space_type, panel.bl_region_type, panel.bl_context) == ('PROPERTIES', 'WINDOW', 'physics')
    assert bpy.types.FLUXSIM_PT_main is fluxsim.ui.FLUXSIM_PT_Main
    assert (bpy.types.FLUXSIM_PT_main.bl_space_type, bpy.types.FLUXSIM_PT_main.bl_region_type) == ('VIEW_3D', 'UI')

    cube, camera = ctx.active_object, ctx.scene.camera
    cube.fluxsim.backend = 'CPU'
    cube.fluxsim.algorithm = 'VERLET'
    area = next(a for a in ctx.screen.areas if a.type == 'PROPERTIES')
    region = next(r for r in area.regions if r.type == 'WINDOW')
    with ctx.temp_override(area=area, region=region):
        ctx.space_data.context = 'PHYSICS'
        assert ctx.space_data.context == 'PHYSICS' and panel.poll(ctx)
        cube.select_set(False)
        camera.select_set(True)
        ctx.view_layer.objects.active = camera
        assert not panel.poll(ctx)
        camera.select_set(False)
        cube.select_set(True)
        ctx.view_layer.objects.active = cube
        assert panel.poll(ctx) and ctx.object.fluxsim.algorithm == 'VERLET'

        # Keep both selected even for single-object start. Opposite gravity
        # makes a step verify that the two per-object settings really apply.
        other = cube.copy()
        other.location.x += 4.
        ctx.scene.collection.objects.link(other)
        other.select_set(True)
        other.fluxsim.algorithm = 'XPBD'
        other.fluxsim.gravity_scale = -1.
        for multi in (False, True):
            expected = [cube, other] if multi else [cube]
            assert api.start(multi=multi) == {'FINISHED'}
            assert panel.poll(ctx) and [b.source for b in live.bodies] == expected
            assert cube.hide_get() and other.hide_get() == multi
            assert api.control(action='STEP') == {'FINISHED'} and live.paused
            for body, sign in zip(live.bodies, (-1, 1)):
                solver = body.solver
                assert solver.backend_key == 'CPU' and solver.light == (body.source == cube)
                assert (sign * (solver.x[:, 2] - solver.initial[:, 2]) > 0.).all()
            assert api.control(action='STOP') == {'FINISHED'} and not live.bodies
            assert ctx.active_object == cube and set(ctx.selected_objects) == {cube, other}
            assert not any(o.get('_flux_preview') for o in ctx.scene.objects)
    bpy.data.objects.remove(other, do_unlink=True)
    print('PHYSICS_PANEL_OK mesh camera single multi step stop selection_restore')


try:
    check()
    check_physics()
finally:
    if installed:
        assert bpy.ops.preferences.addon_disable(module='bl_ext.user_default.fluxsim') == {'FINISHED'}
    else:
        fluxsim.unregister()
assert not hasattr(bpy.types, 'FLUXSIM_PT_physics') and not hasattr(bpy.types, 'FLUXSIM_PT_main')
print('PANELS_UNREGISTERED_OK')
