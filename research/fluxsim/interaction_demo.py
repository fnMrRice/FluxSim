"""An unpinned scarf falling onto a moving tetrahedral cushion."""
from math import cos, sin, sqrt

import bpy
from mathutils import Vector

from .demos import _loop, _material, _mesh, _round_mesh
from .settings import apply_preset


def _cushion(group, center, first):
    sectors, bands = 32, 24

    def profile(u, v):
        h = (1. - cos(v)) * .5
        radius = .93 * sin(v) ** .82 * (1. + .12 * cos(v))
        return radius * cos(u), .94 * radius * sin(u), 1.54 * h ** 1.14

    verts, faces = _round_mesh(profile, sectors, bands)
    slots = [1 if i < 5 else 2 if i == 5 else 0
             for i in range(bands) for _ in range(sectors)]
    obj = _mesh(group, "Flux · 体积软垫", center + Vector((0, 0, .025)), verts, faces,
                [_material("柿橙", (.89, .21, .067), .38),
                 _material("铁锈", (.28, .048, .016)),
                 _material("杏黄", (.98, .63, .19))], slots)
    pins = obj.vertex_groups.new(name="Flux · 软垫底座")
    pins.add([0], 1., 'REPLACE')
    for i in range(1, 10):
        w = min(1., (10 - i) / 5.)
        pins.add(list(range(1 + (i - 1) * sectors, 1 + i * sectors)), w, 'REPLACE')
    s = obj.fluxsim
    apply_preset(s, 'SOFT')
    s.algorithm = 'XPBD_FEM'
    s.pin_group = pins.name
    s.resolution = 10
    s.contact_mass = 5.
    s.max_offset = .145
    s.follow_hz = 3.
    s.damping = 10.

    # Let the fabric land before the first move. Adjust both horizontal
    # radii during squash/stretch so the animated rest volume stays constant.
    origin = obj.location.copy()
    for t, x, y, height in ((0, 0, 0, 1.), (12, 0, 0, 1.), (21, .19, .05, .93),
                            (30, .12, .04, 1.04), (42, -.22, -.045, .94),
                            (52, -.10, -.025, 1.035), (60, 0, 0, 1.), (64, 0, 0, 1.)):
        obj.location = origin + Vector((x, y, 0))
        obj.scale = (1. / sqrt(height), 1. / sqrt(height), height)
        obj.keyframe_insert(data_path="location", frame=first + t)
        obj.keyframe_insert(data_path="scale", frame=first + t)
    _loop(obj, "Flux · 承托与回弹")
    return obj


def _scarf(group, center):
    n = 29
    verts = []
    for j in range(n):
        for i in range(n):
            x, y = (i - 14) * .102, (j - 14) * .088
            verts.append((x, y, .012 * sin(7*x + y) * cos(5*y) + .008*x))
    faces, slots = [], []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            faces.append((a, a + 1, a + 1 + n, a + n))
            ring = min(i, j, n - 2 - i, n - 2 - j)
            slots.append(3 if min(i, n-2-i) == min(j, n-2-j) == 3
                         else (1, 2, 1)[ring] if ring < 3 else 0)
    obj = _mesh(group, "Flux · 落帕", center + Vector((.027, .045, 1.82)), verts, faces,
                [_material("孔雀蓝", (.009, .23, .39)), _material("海军蓝", (.007, .059, .13)),
                 _material("浅金", (.98, .67, .24)), _material("象牙", (.96, .87, .63))], slots)
    s = obj.fluxsim
    apply_preset(s, 'COTTON')
    s.self_collision = True
    s.bend = .11
    s.damping = 3.8
    return obj


def create_interaction(ctx):
    """Return both selected sources in coupled-solver order, cloth first."""
    if ctx.mode != 'OBJECT':
        raise ValueError("请在物体模式下创建互撞示例")
    from .compute import available
    backend = 'CUDA' if available() else 'CPU'
    scene = ctx.scene
    center = scene.cursor.location + Vector((0, 3.5, 0))
    group = bpy.data.collections.new("Flux · 布料与皮肤互撞")
    skin = _cushion(group, center, scene.frame_start)
    cloth = _scarf(group, center)
    scene.collection.children.link(group)
    ctx.view_layer.update()
    for old in ctx.selected_objects:
        old.select_set(False)
    for obj in (cloth, skin):
        s = obj.fluxsim
        s.backend = backend
        s.floor_enabled = True
        s.floor_z = center.z
        s.margin = .015
        s.contact_radius = .016
        s.friction = .72
        s.substeps = 4
        if ctx.space_data and ctx.space_data.type == 'VIEW_3D' and ctx.space_data.local_view:
            obj.local_view_set(ctx.space_data, True)
        obj.select_set(True)
    ctx.view_layer.objects.active = cloth
    scene.fluxsim_play.mutual = True
    scene.fluxsim_play.contact_iterations = 4
    scene.fluxsim_play.sync = True
    scene.fluxsim_play.compute = 'AUTO'
    ctx.view_layer.update()
    return [cloth, skin]
