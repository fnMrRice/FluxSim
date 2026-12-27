"""A stitched linen swatch with animated grips and one breakable seam."""
from math import pi, sin

import bpy
from mathutils import Vector

from .demos import _material, _mesh
from .settings import apply_preset


def _linen(name, color):
    mat = _material(name, color, .73)
    tree = mat.node_tree
    shader = next(node for node in tree.nodes if node.type == 'BSDF_PRINCIPLED')
    shader.inputs['Sheen Weight'].default_value = .23
    uv = tree.nodes.new('ShaderNodeTexCoord')
    uv.location = (-1120, 100)
    weave = tree.nodes.new('ShaderNodeMath')
    weave.operation = 'MULTIPLY'
    weave.location = (-600, 100)
    for i, axis in enumerate(('X', 'Y')):
        wave = tree.nodes.new('ShaderNodeTexWave')
        wave.location = (-890, 280 - 440*i)
        wave.bands_direction = axis
        wave.inputs['Scale'].default_value = (42., 38.)[i]
        tree.links.new(uv.outputs['UV'], wave.inputs['Vector'])
        tree.links.new(wave.outputs['Fac'], weave.inputs[i])
    bump = tree.nodes.new('ShaderNodeBump')
    bump.location = (-370, 100)
    bump.inputs['Distance'].default_value = .0012
    bump.inputs['Strength'].default_value = .25
    tree.links.new(weave.outputs[0], bump.inputs['Height'])
    tree.links.new(bump.outputs['Normal'], shader.inputs['Normal'])
    return mat


def _pull(obj, uv, start):
    # The cubic weights add up to one along either grip. Four overlapping
    # ramps move the loaded region down the fabric without discontinuities.
    obj.shape_key_add(name='原形', from_mix=False)
    times = ((3, 20), (13, 34), (25, 49), (39, 62))
    for i, (begin, end) in enumerate(times):
        key = obj.shape_key_add(name=f"夹边牵引 {i+1}", from_mix=False)
        for p, (u, v) in zip(key.data, uv):
            w = (1., 3., 3., 1.)[i] * v**(3-i) * (1.-v)**i
            side = 2.*u - 1.
            p.co.x += w * side * (.49 + .16*v)
            p.co.y += w * side * (.038 + .035*v)
            p.co.z += w * (.08*v - .025)
        key.value = 0.
        key.keyframe_insert(data_path='value', frame=start+begin)
        key.value = 1.
        key.keyframe_insert(data_path='value', frame=start+end)
    anim = obj.data.shape_keys.animation_data
    anim.action.name = "Flux · 从上向下撕开"
    for curve in anim.action.layers[0].strips[0].channelbag(anim.action_slot).fcurves:
        curve.extrapolation = 'CONSTANT'
        for p in curve.keyframe_points:
            p.interpolation = 'BEZIER'
            p.handle_left_type = p.handle_right_type = 'AUTO_CLAMPED'
        curve.update()


def create_demo(ctx):
    """Add one selected swatch. Start simulation at scene.frame_start."""
    if ctx.mode != 'OBJECT':
        raise ValueError("请在物体模式下创建撕裂示例")
    scene = ctx.scene
    origin = scene.cursor.location + Vector((0., -3., 1.4))
    group = bpy.data.collections.new("Flux · 撕裂示例")
    # Narrow contrasting selvages and a continuous, slightly curved centerline.
    half = [i*.09 for i in range(12)] + [1.034, 1.057, 1.1]
    xs = [-x for x in reversed(half[1:])] + half
    zs = [1., .960, .936] + [.9 - i*.1 for i in range(19)] + [-.936, -.960, -1.]
    nx, nz = len(xs), len(zs)
    mid = nx//2
    verts, uv, faces, slots = [], [], [], []
    for j, z in enumerate(zs):
        v = (z + 1.)*.5
        for i, x in enumerate(xs):
            u = x/1.1
            f = 1.-u*u
            verts.append((x + .043*f*sin(2*pi*v),
                          .023*f*sin(4*pi*u + 1.5*v) + .007*sin(3*pi*v),
                          z - .026*f))
            uv.append(((u+1.)*.5, v))
            if i == nx-1 or j == nz-1:
                continue
            a = j*nx + i
            faces.append((a, a+nx, a+nx+1, a+1))
            ring = min(i, nx-2-i, j, nz-2-j)
            if ring < 3:
                slot = (1, 2, 1)[ring]
            elif min(i, nx-2-i) == 3:
                slot = 3 if j % 4 in (0, 1) else 0
            elif i in (mid-1, mid):
                slot = 3 if j % 2 else 0
            else:
                slot = 0
            slots.append(slot)

    obj = _mesh(group, "Flux · 朱砂织片", origin, verts, faces,
                [_linen("朱砂", (.72, .109, .039)), _linen("酒红", (.16, .018, .024)),
                 _linen("象牙", (.98, .80, .5)), _linen("琥珀红", (.89, .205, .042))], slots)
    mesh = obj.data
    layer = mesh.uv_layers.new(name="织纹")
    for loop in mesh.loops:
        layer.uv[loop.index].vector = uv[loop.vertex_index]
    seam = mesh.attributes.new(name="flux_tear", type='BOOLEAN', domain='EDGE')
    for edge in mesh.edges:
        a, b = edge.vertices
        seam.data[edge.index].value = a % nx == b % nx == mid
    pins = obj.vertex_groups.new(name="Flux · 左右夹边")
    pins.add([j*nx+i for j in range(nz) for i in (0, nx-1)], 1., 'REPLACE')
    _pull(obj, uv, scene.frame_start)
    s = obj.fluxsim
    s.mode = 'CLOTH'
    apply_preset(s, 'COTTON')
    s.pin_group = pins.name
    s.tear_scope = 'MARKED'
    s.max_strain = 20.
    s.tear_delay = 0.
    s.follow_hz = 1.5
    s.damping = 10.
    s.pose_rest = 0.
    s.gravity_scale = .35
    s.self_collision = True
    s.substeps = 4
    s.contact_radius = .004
    scene.fluxsim_play.sync = True
    scene.collection.children.link(group)
    ctx.view_layer.update()
    if ctx.space_data and ctx.space_data.type == 'VIEW_3D' and ctx.space_data.local_view:
        obj.local_view_set(ctx.space_data, True)
    for other in ctx.selected_objects:
        other.select_set(False)
    obj.select_set(True)
    ctx.view_layer.objects.active = obj
    ctx.view_layer.update()
    return obj
