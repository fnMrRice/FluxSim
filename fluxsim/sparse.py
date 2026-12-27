"""Compact fixed-topology skin playback using Blender's native geometry nodes."""
import bpy
import numpy as np

from . import runtime
from .bake_keys import animate


def _dynamic(context, src, keys, first):
    # A point can be omitted only if the evaluated driver reproduces every sample.
    # This also handles changed weights and edited animation on existing bakes.
    scene = context.scene
    saved = scene.frame_current, scene.frame_subframe
    hidden = src.hide_get()
    xyz = np.empty((len(keys.key_blocks[0].data), 3), np.float32)
    keep = np.zeros(len(xyz), bool)
    try:
        src.hide_set(False)
        for i, block in enumerate(keys.key_blocks):
            scene.frame_set(first + i)
            obj = src.evaluated_get(context.evaluated_depsgraph_get())
            if len(obj.data.vertices) != len(xyz):
                return None
            block.data.foreach_get("co", xyz.ravel())
            keep |= np.max(np.abs(runtime.coords(obj) - xyz), axis=1) > 2.e-6
            if keep.all():
                return None
    finally:
        src.hide_set(hidden)
        scene.frame_set(saved[0], subframe=saved[1])
    return keep if keep.any() else None


def prepare(context, obj):
    keys = obj.data.shape_keys
    ad = keys.animation_data
    if (not ad or not ad.action or ad.drivers or ad.nla_tracks or
            len(ad.action.layers) != 1 or len(ad.action.layers[0].strips) != 1 or
            obj.animation_data or obj.parent or obj.constraints or not obj.matrix_world.is_identity):
        return None
    slot = ad.action.layers[0].strips[0].channelbag(ad.action_slot)
    if not slot or any(k.interpolation != 'KEY_LINEAR' for k in keys.key_blocks):
        return None
    curves = slot.fcurves
    if len(curves) != 1 or curves[0].data_path != "eval_time":
        return None
    points = curves[0].keyframe_points
    if len(points) != 2 or points[0].interpolation != 'LINEAR' or curves[0].modifiers:
        return None
    first = round(points[0].co.x)
    last = first + len(keys.key_blocks) - 1
    if (tuple(points[0].co) != (first, keys.key_blocks[0].frame) or
            tuple(points[1].co) != (last, keys.key_blocks[-1].frame)):
        return None
    src = obj['_flux_baked_from']
    if src.name not in context.view_layer.objects or src.hide_viewport:
        return None
    keep = _dynamic(context, src, keys, first)
    if keep is None:
        return None
    plan = Plan()
    try:
        plan.data = bpy.data.meshes.new(obj.name + " · 动态点")
        plan.carrier = bpy.data.objects.new("Flux · 动态点", plan.data)
        xyz = np.empty((len(keep), 3), np.float32)
        for i, block in enumerate(keys.key_blocks):
            block.data.foreach_get("co", xyz.ravel())
            if i == 0:
                plan.data.from_pydata(xyz[keep].tolist(), [], [])
            new = plan.carrier.shape_key_add(name=block.name, from_mix=False)
            plan.data.shape_keys.use_relative = False
            new.interpolation = 'KEY_LINEAR'
            new.data.foreach_set('co', xyz[keep].ravel())
        animate(plan.carrier, first, last)
        # Keep topology, material slots and vertex attributes but not the full keys.
        plan.surface = bpy.data.meshes.new_from_object(
            obj, preserve_all_data_layers=True, depsgraph=context.evaluated_depsgraph_get())
        if plan.surface.shape_keys or len(plan.surface.vertices) != len(keep):
            raise ValueError("无法建立静态表面，请关闭精简选项")
        attr = plan.surface.attributes.new('flux_sample', 'INT', 'POINT')
        index = np.full(len(keep), -1, np.int32)
        index[keep] = np.arange(keep.sum())
        attr.data.foreach_set('value', index)
        plan.nodes = bpy.data.node_groups.new("Flux · 还原皮肤", 'GeometryNodeTree')
        _reconstruct(plan.nodes, src, plan.carrier, attr.name)
        return plan
    except Exception:
        plan.cleanup()
        raise


class Plan:
    data = carrier = surface = nodes = modifier = None
    attached = False

    def attach(self, obj, linked):
        self.carrier.data = linked
        obj.data = self.surface
        obj['_flux_sample_cache'] = self.carrier
        self.modifier = obj.modifiers.new("Flux · 还原皮肤", 'NODES')
        self.modifier.node_group = self.nodes
        obj.modifiers.move(len(obj.modifiers) - 1, 0)
        self.attached = True

    def detach(self, obj):
        if self.modifier:
            obj.modifiers.remove(self.modifier)
        if obj.get('_flux_sample_cache') == self.carrier:
            del obj['_flux_sample_cache']
        self.attached = False

    def cleanup(self):
        if not self.attached:
            if self.nodes:
                bpy.data.node_groups.remove(self.nodes)
            if self.carrier:
                bpy.data.objects.remove(self.carrier, do_unlink=True)
            if self.surface and not self.surface.users:
                bpy.data.meshes.remove(self.surface)
        if self.data and not self.data.users:
            bpy.data.meshes.remove(self.data)


def _reconstruct(tree, source, carrier, attribute):
    tree.interface.new_socket(name='Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    tree.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    link = tree.links.new

    def node(kind, x, y):
        n = tree.nodes.new(kind)
        n.location = (x, y)
        return n

    index = node('GeometryNodeInputIndex', -830, 120)
    attr = node('GeometryNodeInputNamedAttribute', -830, -330)
    attr.data_type = 'INT'
    attr.inputs['Name'].default_value = attribute
    pos = node('GeometryNodeInputPosition', -830, 45)
    switch = node('GeometryNodeSwitch', -40, 90)
    switch.input_type = 'VECTOR'
    test = node('FunctionNodeCompare', -300, -360)
    test.data_type = 'INT'
    test.operation = 'GREATER_EQUAL'
    link(attr.outputs[0], next(i for i in test.inputs if i.name == 'A' and i.enabled))
    next(i for i in test.inputs if i.name == 'B' and i.enabled).default_value = 0
    link(test.outputs[0], switch.inputs['Switch'])
    for obj, idx, label, y in [(source, index, 'False', 400), (carrier, attr, 'True', -40)]:
        info = node('GeometryNodeObjectInfo', -610, y)
        info.inputs['Object'].default_value = obj
        info.transform_space = 'ORIGINAL' if obj == carrier else 'RELATIVE'
        sample = node('GeometryNodeSampleIndex', -320, y)
        sample.data_type = 'FLOAT_VECTOR'
        sample.domain = 'POINT'
        link(info.outputs['Geometry'], sample.inputs['Geometry'])
        link(idx.outputs[0], sample.inputs['Index'])
        link(pos.outputs[0], sample.inputs['Value'])
        link(sample.outputs[0], switch.inputs[label])
    setpos = node('GeometryNodeSetPosition', 180, 250)
    link(node('NodeGroupInput', -40, 330).outputs[0], setpos.inputs['Geometry'])
    link(switch.outputs[0], setpos.inputs['Position'])
    link(setpos.outputs[0], node('NodeGroupOutput', 400, 250).inputs[0])
