"""blender -b --factory-startup --python-exit-code 1 -P tests/check_bake_keys.py"""
from pathlib import Path
import sys
import bpy

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fluxsim"))
from bake_keys import animate
sys.path.pop(0)


def check(start, end):
    scene = bpy.context.scene
    mesh = bpy.data.meshes.new("Test")
    mesh.from_pydata([(0., 0., 0.)], [], [])
    obj = bpy.data.objects.new("Test", mesh)
    scene.collection.objects.link(obj)
    for i in range(end - start + 1):
        block = obj.shape_key_add(name=f"Cache {i}", from_mix=False)
        mesh.shape_keys.use_relative = False
        block.interpolation = 'KEY_LINEAR'
        block.data[0].co.z = i / (end - start)
    animate(obj, start, end)
    keys = mesh.shape_keys
    anim = keys.animation_data
    curves = anim.action.layers[0].strips[0].channelbag(anim.action_slot).fcurves
    assert len(curves) == 1 and curves[0].data_path == 'eval_time'
    fc = curves[0]
    assert len(fc.keyframe_points) == 2 and fc.extrapolation == 'CONSTANT'
    assert all(p.interpolation == 'LINEAR' for p in fc.keyframe_points)
    assert tuple(fc.keyframe_points[0].co) == (start, 0.)
    assert tuple(fc.keyframe_points[1].co) == (end, keys.key_blocks[-1].frame)
    # Check actual dependency graph evaluation, including subframes and holds.
    peak = 0.
    for f in range(start-1, end+2):
        for sub in (0., .5):
            scene.frame_set(f, subframe=sub)
            ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
            z = ev.data.vertices[0].co.z
            expected = min(1., max(0., (f + sub - start) / (end - start)))
            peak = max(peak, abs(z - expected))
    assert peak < 1.e-5, peak
    print(f'BAKE_KEYS_OK frames={start}..{end} points=2 linear constant_hold max_err={peak:.7g}')


if __name__ == '__main__':
    check(5, 6)
    check(-5, 59)
    check(101, 700)
