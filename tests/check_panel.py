"""Exercise RNA enum callbacks, per-object selection and the two dropdown rows."""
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


try:
    check()
finally:
    if not installed:
        fluxsim.unregister()
