"""Local, non-destructive rounding of the evaluated surface, including PC2 playback."""
import bmesh
import bpy
from bpy.props import FloatProperty, IntProperty


def _weights(bm, rings):
    """Expand by edge distance, keeping hidden, open and sharp boundaries fixed."""
    bm.verts.index_update()

    def movable(v):
        return not v.hide and not v.is_boundary and v.is_manifold and all(
            edge.smooth for edge in v.link_edges)

    frontier = {v for v in bm.verts if v.select and movable(v)}
    weights = {v.index: 1.0 for v in frontier}
    for ring in range(1, rings + 1):
        frontier = {w for v in frontier for edge in v.link_edges if not edge.hide
                    for w in (edge.other_vert(v),) if w.index not in weights and movable(w)}
        if not frontier:
            break
        t = ring / (rings + 1)
        factor = 1.0 - t*t*(3.0 - 2.0*t)
        weights.update((v.index, factor) for v in frontier)
    return weights


def _build_tree(tree, group_name, settings):
    """Build a native field graph; no scene handler or shape-key driver is needed."""
    tree['_fluxsim_round'] = True
    io = tree.interface
    io.new_socket(name="几何", in_out='INPUT', socket_type='NodeSocketGeometry')
    io.new_socket(name="几何", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    for name, value, lo, hi, subtype in (
        ("强度", settings.strength, 0., 1., 'FACTOR'),
        ("平滑次数", settings.iterations, 1, 32, None),
        ("法向鼓起", settings.offset, -100., 100., 'DISTANCE'),
        ("位移上限", settings.limit, 0., 100., 'DISTANCE'),
    ):
        kind = 'NodeSocketInt' if subtype is None else 'NodeSocketFloat'
        socket = io.new_socket(name=name, in_out='INPUT', socket_type=kind)
        if subtype:
            socket.subtype = subtype
        socket.min_value, socket.max_value, socket.default_value = lo, hi, value
        socket.force_non_field = True

    link = tree.links.new

    def node(kind, x, y):
        n = tree.nodes.new(kind)
        n.location = x, y
        return n

    def vector(op, a, b, x, y):
        n = node('ShaderNodeVectorMath', x, y)
        n.operation = op
        link(a, n.inputs[0])
        if b is not None:
            link(b, n.inputs['Scale'] if op == 'SCALE' else n.inputs[1])
        return n.outputs['Value' if op == 'DOT_PRODUCT' else 'Vector']

    def scalar(op, a, b, x, y):
        n = node('ShaderNodeMath', x, y)
        n.operation = op
        link(a, n.inputs[0])
        if isinstance(b, float):
            n.inputs[1].default_value = b
        else:
            link(b, n.inputs[1])
        return n.outputs[0]

    inputs = node('NodeGroupInput', -1300, 600).outputs

    def blur(value, x, y, count=None):
        n = node('GeometryNodeBlurAttribute', x, y)
        n.data_type = 'FLOAT_VECTOR'
        link(value, n.inputs['Value'])
        if count is None:
            link(inputs['平滑次数'], n.inputs['Iterations'])
        else:
            n.inputs['Iterations'].default_value = count
        n.inputs['Weight'].default_value = 1.
        return n.outputs['Value']

    # Subtract the slow component of Laplacian smoothing to reduce shrinkage.
    # For positions X, P = blur(X), R = blur(P), the displacement is 2P-R-X.
    pos = node('GeometryNodeInputPosition', -1300, 150).outputs[0]
    first = blur(pos, -1080, 150)
    second = blur(first, -860, 150)
    change = vector('SUBTRACT', first, pos, -630, 320)
    drift = vector('SUBTRACT', second, first, -630, 70)
    correction = vector('SUBTRACT', change, drift, -410, 200)

    # Measure displacements in scene units. Normals transform with inverse scale.
    info = node('GeometryNodeObjectInfo', -840, -420)
    info.transform_space = 'ORIGINAL'
    link(node('GeometryNodeSelfObject', -1080, -480).outputs[0], info.inputs['Object'])
    scale = info.outputs['Scale']
    normal = blur(node('GeometryNodeInputNormal', -1300, -180).outputs[0], -1080, -180, 2)
    inverse = vector('DIVIDE', normal, scale, -610, -240)
    direction = vector('NORMALIZE', inverse, None, -390, -240)
    local = vector('DIVIDE', direction, scale, 260, -390)
    world = vector('MULTIPLY', correction, scale, -170, 180)
    height = vector('DOT_PRODUCT', world, direction, 40, 100)
    amount = scalar('ADD', height, inputs['法向鼓起'], 260, 140)
    lower = scalar('MULTIPLY', inputs['位移上限'], -1., 250, -120)
    clamp = node('ShaderNodeClamp', 480, 120)
    link(amount, clamp.inputs['Value'])
    link(lower, clamp.inputs['Min'])
    link(inputs['位移上限'], clamp.inputs['Max'])
    mask = node('GeometryNodeInputNamedAttribute', 470, 420)
    mask.data_type = 'FLOAT'
    mask.inputs['Name'].default_value = group_name
    gain = scalar('MULTIPLY', mask.outputs['Attribute'], inputs['强度'], 700, 410)
    step = scalar('MULTIPLY', gain, clamp.outputs[0], 910, 160)
    delta = vector('SCALE', local, step, 1120, 40)
    move = node('GeometryNodeSetPosition', 1340, 550)
    link(inputs[0], move.inputs['Geometry'])
    link(delta, move.inputs['Offset'])
    link(move.outputs[0], node('NodeGroupOutput', 1570, 550).inputs[0])


class FLUXSIM_OT_RoundSurface(bpy.types.Operator):
    bl_idname = 'fluxsim.round_surface'
    bl_label = "圆润选区"
    bl_description = "沿法线柔化细分后的折角，保留原网格和缓存；过渡只沿相连边扩展"
    bl_options = {'REGISTER', 'UNDO'}

    strength: FloatProperty(name="强度", default=1., min=0., max=1., subtype='FACTOR')
    iterations: IntProperty(name="平滑次数", default=6, min=1, max=32)
    rings: IntProperty(name="过渡环数", default=3, min=0, max=20,
                       description="从选区向外渐弱，0 仅调整选中顶点")
    offset: FloatProperty(name="法向鼓起", subtype='DISTANCE', default=0., min=-100., max=100.,
                          soft_min=-.01, soft_max=.01, precision=4,
                          description="正值向外鼓起，负值向内收拢")
    limit: FloatProperty(name="位移上限", subtype='DISTANCE', default=.003, min=0., max=100.,
                         soft_max=.02, precision=4, description="限制单点移动距离")

    @classmethod
    def poll(cls, context):
        obj = context.edit_object
        return bool(context.mode == 'EDIT_MESH' and obj and obj.is_editable
                    and obj.data.is_editable and not obj.get('_flux_baked_from'))

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        obj = context.edit_object
        mesh = obj.data
        if mesh.users != 1 or len(context.objects_in_mode) != 1:
            self.report({'WARNING'}, "请单独编辑一个独享网格数据的物体")
            return {'CANCELLED'}
        if any(md.type in {'CLOTH', 'SOFT_BODY'} and md.point_cache.is_baking
               for md in obj.modifiers):
            self.report({'WARNING'}, "请等待烘焙完成")
            return {'CANCELLED'}
        bm = bmesh.from_edit_mesh(mesh)
        weights = _weights(bm, self.rings)
        if not weights:
            self.report({'WARNING'}, "请选择可见的内部顶点，避开锐边和开放边界")
            return {'CANCELLED'}
        stack = obj.modifiers
        index = len(stack)
        while index and stack[index - 1].type in {'SUBSURF', 'SOLIDIFY'}:
            index -= 1
        previous = obj.vertex_groups.active_index
        group = tree = md = None
        try:
            group = obj.vertex_groups.new(name="FluxSim · 圆润范围")
            layer = bm.verts.layers.deform.verify()
            bm.verts.ensure_lookup_table()
            for i, weight in weights.items():
                bm.verts[i][layer][group.index] = weight
            bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
            tree = bpy.data.node_groups.new("FluxSim · 曲面圆润", 'GeometryNodeTree')
            _build_tree(tree, group.name, self)
            md = stack.new("FluxSim · 曲面圆润", 'NODES')
            md.node_group = tree
            md.show_in_editmode = True
            if index != len(stack)-1:
                stack.move(len(stack)-1, index)
        except Exception as exc:
            if md is not None:
                stack.remove(md)
            if tree is not None:
                bpy.data.node_groups.remove(tree)
            if group is not None:
                obj.vertex_groups.remove(group)
            self.report({'WARNING'}, f"创建圆润修改器失败：{exc}")
            return {'CANCELLED'}
        finally:
            if 0 <= previous < len(obj.vertex_groups):
                obj.vertex_groups.active_index = previous
        self.report({'INFO'}, f"圆润范围 {len(weights)} 点，可在修改器中调节")
        return {'FINISHED'}


CLASSES = (FLUXSIM_OT_RoundSurface,)
