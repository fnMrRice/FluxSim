"""blender -b --factory-startup --python-exit-code 1 -P tests/check_demos.py"""

from pathlib import Path
import sys

import bpy
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fluxsim import settings, runtime, demos


def local(obj):
    xyz = np.empty((len(obj.data.vertices), 3), dtype=np.float32)
    obj.data.vertices.foreach_get('co', xyz.ravel())
    return xyz


def evaluated(obj):
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mat = np.asarray(ev.matrix_world)
    return local(ev) @ mat[:3, :3].T + mat[:3, 3]


def check():
    ctx, scene, manager = bpy.context, bpy.context.scene, runtime.manager
    scene.render.fps, scene.render.fps_base = 24, 1.
    scene.cursor.location = (0.2, 0.4, -0.7)
    sources = [demos.create_demo(ctx, k) for k in ('CLOTH', 'SKIN', 'FOLLOW')]
    cloth, skin, skirt = sources
    assert skirt.modifiers[0].type == 'ARMATURE'
    assert skirt.modifiers[0].object.animation_data.action
    assert [len(o.data.vertices) for o in sources] == [1089, 974, 1080]
    original = [(o.data, local(o)) for o in sources]
    cloth.select_set(True)
    selection = set(ctx.selected_objects)
    names = set(bpy.data.objects.keys()), set(bpy.data.meshes.keys())
    visible = {}
    for frame in (13, 33, 65, 1):
        scene.frame_set(frame)
        visible[frame] = evaluated(skin), evaluated(skirt)
    # The torso translates by a transform. The skirt's *geometry* moves via its modifier.
    assert np.linalg.norm(visible[13][1][0] - visible[1][1][0]) > .4
    np.testing.assert_allclose(visible[65][1], visible[1][1], atol=2e-6)
    body = runtime.Body(skirt, ctx.evaluated_depsgraph_get())
    assert body.preview is None and not skirt.hide_get()
    assert (~body.solver.free).sum() == 108
    np.testing.assert_allclose(body.solver.x, visible[1][1], atol=2e-6)
    assert names == (set(bpy.data.objects.keys()), set(bpy.data.meshes.keys()))

    def assert_restored():
        assert not manager.bodies and not bpy.app.timers.is_registered(runtime.tick)
        assert names == (set(bpy.data.objects.keys()), set(bpy.data.meshes.keys()))
        assert ctx.active_object == skirt and set(ctx.selected_objects) == selection
        for o, (data, xyz) in zip(sources, original):
            assert o.data == data and not o.hide_get() and data.shape_keys is None
            np.testing.assert_array_equal(local(o), xyz)

    # Reject a duplicate after one attachment, with no stranded previews.
    try:
        manager.start(ctx, [cloth, cloth])
    except ValueError:
        assert_restored()
    else:
        raise AssertionError("duplicate source accepted")

    center = np.asarray(cloth.fluxsim.collider.matrix_world.translation)
    radius = .82 + cloth.fluxsim.margin
    x, _, z = original[1][1].T
    soft, hard = (x < -.70) & (z > .80), (x > .70) & (z > .80)
    assert soft.any() and hard.any()
    manager.start(ctx, sources)
    try:
        assert len(manager.bodies) == 3 and bpy.app.timers.is_registered(runtime.tick)
        previews = [b.preview for b in manager.bodies]
        for source, preview in zip(sources, previews):
            assert source.hide_get() and preview.data != source.data
            assert preview.hide_render and preview.get('_flux_driver') == source
            np.testing.assert_allclose(evaluated(preview), evaluated(source), atol=2e-6)
        skin_cache = [evaluated(previews[1])]
        offsets, closest, pin_error = [], np.inf, 0.
        for frame in range(2, 66):
            scene.frame_set(frame)
            manager.step(ctx, 1. / 24)
            c, s, f = map(evaluated, previews)
            for points, b in zip((c, s, f), manager.bodies):
                assert np.isfinite(points).all()
                np.testing.assert_allclose(points, b.solver.x, atol=2e-6)
                assert points[:, 2].min() >= b.source.fluxsim.floor_z + b.source.fluxsim.margin - 2e-6
            skin_target, skirt_target = evaluated(skin), evaluated(skirt)
            if frame in visible:
                # Ensure hiding a source does not freeze its dependency graph.
                np.testing.assert_allclose(skin_target, visible[frame][0], atol=2e-6)
                np.testing.assert_allclose(skirt_target, visible[frame][1], atol=2e-6)
            ds = np.linalg.norm(s - skin_target, axis=1)
            df = np.linalg.norm(f - skirt_target, axis=1)
            pin_error = max(pin_error, ds[:253].max(), df[:108].max())
            offsets.append((ds[soft].mean(), ds[hard].mean(), df[-54:].mean()))
            distances = np.linalg.norm(c - center, axis=1)
            closest = min(closest, distances.min())
            if frame <= 24:
                skin_cache.append(s)
        contacts = int((distances < radius + .002).sum())
        assert radius - 2e-6 <= closest <= radius + 2e-6 and contacts > 80
        assert np.ptp(c[:, 2]) > 1.2
        print(f"DRAPE_OK radius={radius:.6f} nearest={closest:.6f} contacts={contacts}")
        soft_lag, hard_lag, hem = np.asarray(offsets).T
        assert pin_error < 2e-6 and hem.max() > .15
        assert soft_lag.mean() > hard_lag.mean() * 1.2 and soft_lag.max() > .05
        print(f"FOLLOW_OK pin_error={pin_error:.7f} peak_hem_lag={hem.max():.5f} "
              f"mean_soft={soft_lag.mean():.5f} mean_hard={hard_lag.mean():.5f}")
        manager.step(ctx, 1. / 24, reset=True)
        for b in manager.bodies:
            np.testing.assert_allclose(evaluated(b.preview), evaluated(b.source), atol=2e-6)
            assert not b.solver.vel.any()
    finally:
        manager.stop()
    assert_restored()

    # Absolute keys must reproduce live positions, not just store 24 shape names.
    scene.frame_set(37, subframe=.25)
    scene.fluxsim_play.bake_start, scene.fluxsim_play.bake_end = 1, len(skin_cache)
    baked, = runtime.bake(ctx, [skin])
    assert scene.frame_current == 37 and abs(scene.frame_subframe - .25) < 1e-6
    assert baked.data != skin.data and baked.get('_flux_baked_from') == skin
    keys = baked.data.shape_keys
    assert not keys.use_relative and len(keys.key_blocks) == len(skin_cache)
    error = 0.
    for frame, expected in enumerate(skin_cache, 1):
        scene.frame_set(frame)
        error = max(error, abs(evaluated(baked) - expected).max())
    assert error < 2e-5, error
    print(f"BAKE_OK keys={len(skin_cache)} max_abs_error={error:.7f} frame_restored")
    runtime.remove_copy(baked)
    assert_restored()
    print("DEMOS_OK 3 simultaneous sources, 64 steps, reset, cleanup, originals unchanged")


if __name__ == '__main__':
    bpy.utils.register_class(settings.FLUXSIM_PG_Settings)
    bpy.utils.register_class(settings.FLUXSIM_PG_Playback)
    bpy.types.Object.fluxsim = bpy.props.PointerProperty(type=settings.FLUXSIM_PG_Settings)
    bpy.types.Scene.fluxsim_play = bpy.props.PointerProperty(type=settings.FLUXSIM_PG_Playback)
    try:
        check()
    finally:
        runtime.manager.stop()
        del bpy.types.Scene.fluxsim_play
        del bpy.types.Object.fluxsim
        bpy.utils.unregister_class(settings.FLUXSIM_PG_Playback)
        bpy.utils.unregister_class(settings.FLUXSIM_PG_Settings)
