"""Soft-tissue controls in Blender's Physics properties."""
import os

import bpy
from . import live
from .skin import cache_modifier, conflict


def active_mesh(context):
    obj = context.object
    return obj is not None and obj.type == 'MESH' and obj == context.active_object


def draw_skin_button(self, context):
    if live.draw_status(self.layout):
        return
    if not active_mesh(context):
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


def section(layout, key, title, closed=True):
    header, body = layout.panel("fluxsim_tissue_" + key, default_closed=closed)
    header.label(text=title)
    if body:
        body.use_property_split = True
        body.use_property_decorate = False
    return body


def draw_region(layout, context, obj, s):
    body = section(layout, "region", "模拟区域", closed=False)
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


def draw_cache(layout, context, obj, s):
    md = cache_modifier(obj)
    if md and not os.path.isfile(bpy.path.abspath(md.filepath, library=obj.library)):
        warning = layout.row()
        warning.alert = True
        warning.label(text="缓存文件缺失，请重新载入或烘焙", icon='ERROR')
    body = section(layout, "cache", "烘焙与缓存", closed=False)
    if not body:
        return
    scene = context.scene
    body.prop(s, 'scene_range', text=f"使用场景范围  {scene.frame_start} – {scene.frame_end}")
    if not s.scene_range:
        frames = body.column(align=True)
        frames.prop(s, 'frame_start', text="起始帧")
        frames.prop(s, 'frame_end', text="结束帧")
    body.prop(s, 'directory', text="保存目录")
    body.prop(s, 'cache_name', text="缓存名称")
    actions = body.column(align=True)
    actions.enabled = context.mode == 'OBJECT'
    actions.operator("fluxsim.fem_bake", text="重新烘焙" if md else "烘焙", icon='REC')
    row = actions.row(align=True)
    row.operator("fluxsim.fem_load", text="载入 PC2", icon='FILE_FOLDER')
    if md:
        row.operator("fluxsim.fem_unlink", text="解除链接", icon='UNLINKED')
    if context.mode == 'EDIT_MESH':
        body.label(text="按 Tab 回到物体模式烘焙", icon='INFO')
    if not md:
        return
    body.separator()
    path = body.row()
    path.enabled = False
    path.prop(md, 'filepath', text="已链接文件")
    for line in s.stats.splitlines():
        body.label(text=line)
    row = body.row(align=True)
    row.use_property_split = False
    row.prop(md, 'show_viewport', text="视口", toggle=True)
    row.prop(md, 'show_render', text="渲染", toggle=True)
    body.prop(md, 'frame_start', text="播放起始帧")
    body.prop(md, 'frame_scale', text="帧缩放")
    body.prop(md, 'factor', text="混合权重", slider=True)


class FLUXSIM_PT_Tissue(bpy.types.Panel):
    bl_label = "软组织 · XPBD + FEM"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = "physics"

    @classmethod
    def poll(cls, context):
        return active_mesh(context) and context.object.fluxsim_skin.enabled

    def draw(self, context):
        ui, obj = self.layout, context.object
        if live.status():
            return
        s = obj.fluxsim_skin
        if any(m.type == 'MESH_CACHE' and m != cache_modifier(obj) for m in obj.modifiers):
            ui.label(text="已有缓存：选区以场景首帧为参考", icon='INFO')
        draw_region(ui, context, obj, s)
        body = section(ui, "contact", "实时接触", closed=False)
        if body:
            body.prop(s, 'collider')
            if s.collider:
                body.prop(s, 'margin')
                body.prop(s, 'pressure')
                if cache_modifier(obj):
                    body.label(text="先解除软组织缓存再预览", icon='INFO')
                else:
                    body.operator("fluxsim.live_start", icon='PLAY')
                body.label(text="按时间线播放；渲染前请烘焙")
        body = section(ui, "material", "材料与分层")
        if body:
            body.prop(s, 'density', text="密度 (kg/m³)")
            body.prop(s, 'mu', text="剪切模量 (Pa)")
            body.prop(s, 'bulk', text="体积模量 (Pa)")
            body.prop(s, 'drag', text="阻尼")
            body.separator()
            body.prop(s, 'depth', text="组织厚度 (m)")
            body.prop(s, 'surface', text="表层刚度倍率")
            body.prop(s, 'foundation', text="深层刚度倍率")
        body = section(ui, "motion", "运动")
        if body:
            if not context.scene.use_gravity or context.scene.gravity.length == 0.:
                body.label(text="场景重力已关闭或为零", icon='INFO')
            body.prop(s, 'gravity', text="重力倍率")
            body.prop(s, 'inertia', text="惯性倍率")
            body.prop(s, 'time_scale', text="时间缩放")
        body = section(ui, "handle", "牵引", closed=s.handle is None)
        if body:
            body.prop(s, 'handle', text="牵引物体")
            controls = body.column()
            controls.enabled = s.handle is not None
            controls.prop(s, 'radius', text="影响半径 (m)")
            controls.use_property_decorate = True
            controls.prop(s, 'grip', text="牵引刚度 (N/m³)")
        body = section(ui, "solver", "求解精度")
        if body:
            body.prop(s, 'resolution', text="代理分辨率")
            body.prop(s, 'layers', text="厚度层数")
            body.prop(s, 'substeps', text="子步数")
            body.prop(s, 'iterations', text="迭代次数")
        draw_cache(ui, context, obj, s)


CLASSES = (FLUXSIM_PT_Tissue,)
