"""Drive an absolute shape-key cache with one linear segment."""
import bpy


def animate(obj, start, end):
    """Attach a new two-point eval_time curve to a freshly baked mesh."""
    keys = obj.data.shape_keys
    if not keys or keys.use_relative or end <= start or len(keys.key_blocks) != end - start + 1:
        raise ValueError("请按烘焙区间逐帧生成绝对形态键")
    anim = keys.animation_data_create()
    if anim.action or anim.drivers or anim.nla_tracks:
        raise ValueError("请使用空白的形态键动画数据")
    action = bpy.data.actions.new(obj.name + " · 烘焙时间")
    anim.action = action
    curve = action.fcurve_ensure_for_datablock(keys, "eval_time")
    curve.extrapolation = 'CONSTANT'
    curve.keyframe_points.add(count=2)
    for point, frame, block in zip(curve.keyframe_points, (start, end),
                                   (keys.key_blocks[0], keys.key_blocks[-1])):
        point.co = (frame, block.frame)
        point.interpolation = 'LINEAR'
    curve.update()
