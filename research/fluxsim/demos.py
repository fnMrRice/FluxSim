"""Small, editable examples. Only new objects receive geometry, materials or keys."""

from math import cos, pi, sin, tau

import bpy
from mathutils import Vector

from .settings import apply_preset


def _material(name, rgb, roughness=0.53, metallic=0.0):
    mat = bpy.data.materials.new("Flux · " + name)
    mat.diffuse_color = (*rgb, 1.0)
    mat.roughness = roughness
    mat.metallic = metallic
    mat.use_nodes = True
    shader = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    shader.inputs["Base Color"].default_value = mat.diffuse_color
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Metallic"].default_value = metallic
    return mat


def _mesh(collection, name, origin, verts, faces, materials, slots=None):
    data = bpy.data.meshes.new(name)
    data.from_pydata(verts, [], faces)
    data.update()
    for mat in materials:
        data.materials.append(mat)
    for face in data.polygons:
        face.use_smooth = True
        if slots is not None:
            face.material_index = slots[face.index]
    obj = bpy.data.objects.new(name, data)
    collection.objects.link(obj)
    obj.location = origin
    obj.color = materials[0].diffuse_color
    return obj


def _round_mesh(point, sectors, bands):
    """One vertex per pole, no duplicated seam. Rings run from bottom to top."""
    verts = [point(0, 0)]
    for i in range(1, bands):
        verts.extend(point(tau * j / sectors, pi * i / bands) for j in range(sectors))
    top = len(verts)
    verts.append(point(0, pi))
    faces = []
    for i in range(bands):
        for j in range(sectors):
            a = 1 + (i - 1) * sectors + j
            b = 1 + (i - 1) * sectors + (j + 1) % sectors
            if i == 0:
                faces.append((0, b + sectors, a + sectors))
            elif i == bands - 1:
                faces.append((a, b, top))
            else:
                faces.append((a, b, b + sectors, a + sectors))
    return verts, faces


def _cloth(collection, cursor):
    center = cursor + Vector((-3.0, 0.0, 0.86))
    radius = 0.82

    def sphere_point(u, v):
        r = radius * sin(v)
        return r * cos(u), r * sin(u), -radius * cos(v)

    sphere = _mesh(collection, "Flux · 承托球", center, *_round_mesh(sphere_point, 48, 32),
                   [_material("琥珀", (0.78, 0.26, 0.055), 0.28, 0.38)])
    # Narrow parallel woven stripes at the hem; break the symmetry just enough
    # that folds develop freely instead of locking into four identical lobes.
    half = [0.114 * i for i in range(13)] + [1.408, 1.49, 1.535, 1.60]
    axis = [-v for v in reversed(half[1:])] + half
    n = len(axis)
    verts = [(x, y, 0.012 * sin(5 * x + y) * cos(6 * y) + 0.019 * x)
             for y in axis for x in axis]
    faces, slots = [], []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            faces.append((a, a + 1, a + 1 + n, a + n))
            ring = min(i, j, n - 2 - i, n - 2 - j)
            slots.append((1, 2, 1, 2)[ring] if ring < 4 else 0)
    cloth = _mesh(collection, "Flux · 双边方巾", center + Vector((0.048, -0.028, 1.26)),
                  verts, faces, [_material("青碧", (0.012, 0.37, 0.34)),
                                 _material("松石", (0.006, 0.118, 0.144)),
                                 _material("麦金", (0.98, 0.73, 0.32))], slots)
    s = cloth.fluxsim
    s.mode = 'CLOTH'
    apply_preset(s, 'COTTON')
    s.collider = sphere
    s.collision_mode = 'SPHERE'
    s.friction = 0.5
    s.floor_enabled = True
    s.floor_z = cursor.z
    s.margin = 0.022
    return cloth


def _loop(obj, name):
    anim = obj.animation_data
    action = anim.action
    action.name = name
    if hasattr(anim, "action_slot"):  # Blender 4.4+ layered actions
        curves = action.layers[0].strips[0].channelbag(anim.action_slot).fcurves
    else:
        curves = action.fcurves
    for curve in curves:
        for key in curve.keyframe_points:
            key.interpolation = 'BEZIER'
            key.handle_left_type = key.handle_right_type = 'AUTO_CLAMPED'
        curve.modifiers.new('CYCLES')
        curve.update()


def _animate(obj, start):
    origin = obj.location.copy()
    # Two quick changes of direction and a hold to let the soft surface settle.
    for t, x, y, z in ((0, 0, 0, 0), (6, 0, 0, 0), (13, 0.61, 0.13, 0.19),
                       (17, 0.61, 0.13, 0), (26, -0.63, -0.08, 0.30),
                       (31, -0.63, -0.08, 0), (39, 0, 0, 0.11), (43, 0, 0, 0),
                       (52, 0, 0, 0)):
        obj.location = origin + Vector((x, y, z))
        obj.keyframe_insert(data_path="location", frame=start + t)
    _loop(obj, "Flux · 往返弹跳")


def _skin(collection, cursor, start):
    sectors, bands = 36, 28

    def dome(u, v):
        h = ((1 - cos(v)) * 0.5) ** 1.28
        r = sin(v) ** 0.93 * (1.0 + 0.21 * cos(v))
        return r * cos(u) + 0.105 * h * h, 0.91 * r * sin(u), 1.78 * h

    verts, faces = _round_mesh(dome, sectors, bands)
    slots = [1 if i < 6 else 2 if i == 6 else 0 for i in range(bands) for _ in range(sectors)]
    obj = _mesh(collection, "Flux · 弹性软垫", cursor + Vector((3.0, 0, 0.025)),
                verts, faces, [_material("珊瑚", (0.94, 0.25, 0.135), 0.34),
                               _material("赤陶", (0.36, 0.055, 0.032)),
                               _material("杏仁", (1.0, 0.66, 0.30))], slots)
    group = obj.vertex_groups.new(name="Flux · 固定基底")
    group.add([0], 1.0, 'REPLACE')
    for i in range(1, 15):
        t = max(0.0, (i - 7) / 8)
        weight = 1 - t * t * (3 - 2 * t)
        group.add(list(range(1 + (i - 1) * sectors, 1 + i * sectors)), weight, 'REPLACE')
    # Compare the two sides under identical motion, independently of the base pins.
    hardness = obj.vertex_groups.new(name="Flux · 左软右硬")
    for i, (x, _, _) in enumerate(verts):
        u = max(0.0, min(1.0, 0.5 + x / 1.60))
        hardness.add([i], u * u * (3 - 2 * u), 'REPLACE')
    s = obj.fluxsim
    s.mode = 'SKIN'
    apply_preset(s, 'SOFT')
    s.pin_group = group.name
    s.hardness_group = hardness.name
    s.floor_enabled = True
    s.floor_z = cursor.z
    s.margin = 0.018
    s.max_offset = 0.26
    _animate(obj, start)
    return obj


def _skirt(collection, cursor):
    sectors, bands = 54, 19
    verts, faces, slots = [], [], []
    for i in range(bands + 1):
        # A straight waistband opens into nine increasingly deep pleats.
        t = max(0.0, (i - 2) / (bands - 2))
        for j in range(sectors):
            u = tau * j / sectors
            wave = cos(9 * u + 0.32 * t)
            r = 0.44 + 0.61 * t ** 1.28 + 0.092 * t * wave
            z = -1.56 * i / bands + 0.022 * t * wave
            verts.append((r * cos(u), 0.89 * r * sin(u), z))
            if i < bands:
                a = i * sectors + j
                b = i * sectors + (j + 1) % sectors
                faces.append((a, a + sectors, b + sectors, b))
                slots.append({0: 1, 1: 2, 16: 2, 18: 1}.get(i, 0))
    obj = _mesh(collection, "Flux · 百褶裙", cursor + Vector((0, -3.45, 2.34)),
                verts, faces, [_material("群青", (0.066, 0.129, 0.50)),
                               _material("墨蓝", (0.014, 0.024, 0.118)),
                               _material("浅金", (0.99, 0.64, 0.23))], slots)
    pins = obj.vertex_groups.new(name="Flux · 固定裙腰")
    for i, weight in enumerate((1.0, 1.0, 0.80, 0.37, 0.08)):
        pins.add(list(range(i * sectors, (i + 1) * sectors)), weight, 'REPLACE')
    s = obj.fluxsim
    s.mode = 'CLOTH'
    apply_preset(s, 'COTTON')
    s.pin_group = pins.name
    s.pin_strength = 1.0
    s.follow_hz = 1.4
    s.max_offset = 0.0
    s.floor_enabled = True
    s.floor_z = cursor.z
    s.margin = 0.018
    rig = bpy.data.objects.new("Flux · 腰部骨架", bpy.data.armatures.new("Flux · 腰部骨架"))
    rig.location = obj.location
    collection.objects.link(rig)
    return obj, rig


def _rig_skirt(context, obj, rig):
    # Only the new rig is selected during the brief edit-mode switch.
    rig.select_set(True)
    context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        bone = rig.data.edit_bones.new("Waist")
        bone.head, bone.tail = (0, 0, 0), (0, 0, 0.32)
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')
        rig.select_set(False)
    # Weight the whole target to the bone. The separate pin group determines
    # which simulated particles must follow this animation exactly.
    deform = obj.vertex_groups.new(name="Waist")
    deform.add(list(range(len(obj.data.vertices))), 1.0, 'REPLACE')
    mod = obj.modifiers.new("Flux · 裙腰驱动", 'ARMATURE')
    mod.object = rig
    pose = rig.pose.bones["Waist"]
    pose.rotation_mode = 'XYZ'
    start = context.scene.frame_start
    for t, x, lift, turn, tilt in ((0, 0, 0, 0, 0), (12, 0.47, 0.12, 0.38, 0.11),
                                   (17, 0.47, 0, 0.47, 0.05), (32, -0.45, 0.11, -0.36, -0.13),
                                   (37, -0.45, 0, -0.46, -0.04), (50, 0, 0.045, 0.06, 0.01),
                                   (55, 0, 0, 0, 0), (64, 0, 0, 0, 0)):
        pose.location = (x, lift, 0)  # bone-local Y is vertical
        pose.rotation_euler = (0, turn, tilt)
        pose.keyframe_insert(data_path="location", frame=start + t)
        pose.keyframe_insert(data_path="rotation_euler", frame=start + t)
    _loop(rig, "Flux · 转身摆裙")


def create_demo(context, kind):
    """Return the active demo mesh, without starting playback or moving the cursor."""
    names = {'CLOTH': "布料示例", 'SKIN': "皮肤示例", 'FOLLOW': "裙摆跟随示例"}
    if context.mode != 'OBJECT' or kind not in names:
        raise ValueError("请在物体模式中选择布料或皮肤示例")
    scene = context.scene
    cursor = scene.cursor.location.copy()
    collection = bpy.data.collections.new("Flux · " + names[kind])
    if kind == 'CLOTH':
        obj = _cloth(collection, cursor)
    elif kind == 'SKIN':
        obj = _skin(collection, cursor, scene.frame_start)
    else:
        obj, rig = _skirt(collection, cursor)
    scene.collection.children.link(collection)
    context.view_layer.update()
    space = context.space_data
    if space and space.type == 'VIEW_3D' and space.local_view:
        for member in collection.objects:
            member.local_view_set(space, True)
    for other in context.selected_objects:
        other.select_set(False)
    if kind == 'FOLLOW':
        _rig_skirt(context, obj, rig)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    context.view_layer.update()
    return obj
