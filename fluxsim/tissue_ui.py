"""One XPBD + FEM form for both Physics Properties and the 3D View sidebar."""
import bpy
from . import live
from .cache_ui import draw_cache
from .controls import FIELD_GROUPS
from .skin import cache_modifier, conflict


def active_mesh(context):
    obj = context.object
    return obj is not None and obj.type == 'MESH' and obj == context.active_object


def draw_skin_button(self, context):
    if live.status() or not active_mesh(context):
        return
    obj = context.object
    row = self.layout.row()
    if obj.fluxsim_skin.enabled:
        row.operator("fluxsim.skin_disable", text="软组织", icon='X')
        return
    blocked = conflict(obj)
    row.enabled = not blocked
    row.operator("fluxsim.skin_enable", text="软组织", icon='MOD_SOFT')
    if blocked:
        self.layout.label(text="请选源网格", icon='INFO')


def section(layout, key, title, closed=True, toggle=None):
    header, body = layout.panel("fluxsim_tissue_" + key, default_closed=closed)
    if toggle:
        header.use_property_split = False
        header.prop(*toggle, text="")
    header.label(text=title)
    if body:
        body.use_property_split = True
        body.use_property_decorate = False
    return body


def flow(layout):
    return layout.grid_flow(row_major=True, columns=0, even_columns=True, align=True)


def draw_region(layout, context, obj, s):
    body = section(layout, "region", "模拟区域", closed=bool(obj.vertex_groups.get(s.group_name)))
    if not body:
        return
    body.prop_search(s, 'group_name', obj, 'vertex_groups', text="权重组")
    if context.mode == 'EDIT_MESH':
        body.operator("fluxsim.fem_region", icon='GROUP_VERTEX')
    elif not obj.vertex_groups.get(s.group_name):
        body.label(text="按 Tab 进入编辑模式，选点设置区域", icon='INFO')
    body.prop_search(s, 'hardness_group', obj, 'vertex_groups', text="硬度组")
    row = body.row()
    row.enabled = bool(obj.vertex_groups.get(s.hardness_group))
    row.prop(s, 'hardness', text="硬度倍率")


def draw_goal(layout, obj, s):
    body = section(layout, "goal", "目标", toggle=(s, 'use_goal'))
    if not body:
        return
    body.active = s.use_goal
    body.prop_search(s, 'vertex_group_goal', obj, 'vertex_groups', text="顶点组")
    sub = section(body, "goal_settings", "设置")
    if sub:
        grid = flow(sub)
        grid.column().prop(s, 'goal_spring')
        grid.column().prop(s, 'goal_friction')
    sub = section(body, "goal_strengths", "强度")
    if sub:
        grid = flow(sub)
        default = grid.column()
        default.active = not s.vertex_group_goal
        default.prop(s, 'goal_default')
        col = grid.column(align=True)
        col.alert = s.goal_max < s.goal_min
        col.prop(s, 'goal_min')
        col.prop(s, 'goal_max')


def draw_edges(layout, obj, s):
    body = section(layout, "edge", "边", toggle=(s, 'use_edges'))
    if not body:
        return
    grid = flow(body)
    grid.active = s.use_edges
    col = grid.column()
    col.prop_search(s, 'vertex_group_spring', obj, 'vertex_groups', text="弹簧")
    col.separator()
    col.prop(s, 'pull')
    col.prop(s, 'push')
    col = grid.column()
    col.prop(s, 'damping')
    col.prop(s, 'plastic')
    col.prop(s, 'bend')
    col.separator()
    col.prop(s, 'spring_length')
    # Contact sampling is independent of the optional XPBD edge springs.
    col = body.column(align=True, heading="碰撞")
    col.prop(s, 'use_edge_collision')
    col.prop(s, 'use_face_collision')
    sub = section(body, "aerodynamics", "空气动力学")
    if sub:
        sub.active = s.use_edges
        sub.prop(s, 'aerodynamics_type')
        sub.prop(s, 'aero')
    sub = section(body, "stiffness", "硬度", toggle=(s, 'use_stiff_quads'))
    if sub:
        sub.active = s.use_edges and s.use_stiff_quads
        sub.prop(s, 'shear')


def draw_solver(layout, s):
    body = section(layout, "solver", "解算器")
    if not body:
        return
    body.prop(s, 'use_auto_step')
    if s.use_auto_step:
        col = body.column(align=True)
        col.alert = s.step_max < s.step_min
        col.prop(s, 'step_min')
        col.prop(s, 'step_max')
        body.prop(s, 'error_threshold')
    else:
        body.prop(s, 'substeps')
    body.prop(s, 'iterations')
    body.separator()
    body.prop(s, 'resolution')
    body.prop(s, 'layers')
    sub = section(body, "diagnostics", "诊断")
    if sub:
        sub.prop(s, 'use_diagnose')
        sub.prop(s, 'use_estimate_matrix')
    sub = section(body, "helpers", "辅助器")
    if sub:
        sub.prop(s, 'choke')
        row = sub.row()
        row.active = s.use_auto_step
        row.prop(s, 'fuzzy')


def draw_fields(layout, scene, s):
    body = section(layout, "field_weights", "力场权重")
    if not body:
        return
    body.prop(s, 'field_collection')
    if not scene.use_gravity or scene.gravity.length == 0.:
        body.label(text="场景重力已关闭或为零", icon='INFO')
    grid = flow(body)
    for i, group in enumerate(FIELD_GROUPS):
        col = grid.column()
        if i == 0:
            col.prop(s, 'gravity', text="重力", slider=True)
        for key, _ in group:
            col.prop(s, 'field_' + key, slider=True)


def draw_tissue(layout, context, obj, session=None):
    """Blender Soft Body's section order, with only FluxSim RNA and operators."""
    if conflict(obj):
        layout.label(text="请使用独立的软组织网格", icon='ERROR')
        return
    s = obj.fluxsim_skin
    col = layout.column()
    col.use_property_split = True
    col.prop(s, 'collision_collection')
    if s.handle and (s.collider or s.collision_collection):
        layout.label(text="接触和牵引请只选一种", icon='ERROR')
    body = section(layout, "object", "物体")
    if body:
        grid = flow(body)
        grid.column().prop(s, 'friction')
        col = grid.column()
        col.prop(s, 'mass')
        col.prop_search(s, 'vertex_group_mass', obj, 'vertex_groups', text="控制点")
    body = section(layout, "simulation", "模拟")
    if body:
        body.prop(s, 'time_scale', text="速率")
        body.prop(s, 'inertia')
    if session or not live.status():
        draw_cache(layout, context, obj, s, session)
    else:
        body = section(layout, "cache", "缓存", closed=False)
        if body:
            body.label(text="停止当前预览后可操作此物体的缓存", icon='INFO')
    draw_goal(layout, obj, s)
    draw_edges(layout, obj, s)
    body = section(layout, "self_collision", "自碰撞", toggle=(s, 'use_self_collision'))
    if body:
        body.active = s.use_self_collision
        body.prop(s, 'collision_type')
        manual = s.collision_type == 'MANUAL'
        body.prop(s, 'ball_size', text="球尺寸 (m)" if manual else "球尺寸倍率")
        body.prop(s, 'ball_stiff')
        body.prop(s, 'ball_damp')
    draw_solver(layout, s)
    draw_fields(layout, context.scene, s)
    draw_region(layout, context, obj, s)
    body = section(layout, "contact", "接触", closed=False)
    if body:
        if any(m.type == 'MESH_CACHE' and m != cache_modifier(obj) for m in obj.modifiers):
            body.label(text="已有缓存：选区以场景首帧为参考", icon='INFO')
        body.prop(s, 'collider')
        if s.collider or s.collision_collection:
            body.prop(s, 'margin')
            body.prop(s, 'pressure')
            body.prop(s, 'static_friction')
            row = body.row()
            row.active = s.static_friction > 0.
            row.prop(s, 'sliding_friction')
            body.separator()
            grab = body.row()
            grab.use_property_decorate = True
            grab.prop(s, 'grasp', slider=True)
            body.prop(s, 'grasp_radius')
            body.prop(s, 'grasp_stiffness')
    body = section(layout, "material", "材料与分层")
    if body:
        body.prop(s, 'density')
        body.prop(s, 'mu')
        body.prop(s, 'bulk')
        body.prop(s, 'drag')
        body.separator()
        body.prop(s, 'depth')
        body.prop(s, 'surface')
        body.prop(s, 'foundation')
    body = section(layout, "handle", "牵引", closed=s.handle is None)
    if body:
        body.prop(s, 'handle')
        controls = body.column()
        controls.enabled = s.handle is not None
        controls.prop(s, 'radius')
        controls.use_property_decorate = True
        controls.prop(s, 'grip')


class FLUXSIM_PT_Tissue(bpy.types.Panel):
    bl_label = "软组织 · XPBD + FEM"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = "physics"

    @classmethod
    def poll(cls, context):
        return bool(live.status()) or (active_mesh(context) and context.object.fluxsim_skin.enabled)

    def draw(self, context):
        session = live.draw_status(self.layout, context.object)
        if session:
            draw_tissue(self.layout, context, session.source, session)
        elif active_mesh(context) and context.object.fluxsim_skin.enabled:
            draw_tissue(self.layout, context, context.object)


CLASSES = (FLUXSIM_PT_Tissue,)
