"""3D View sidebar: edit native RNA rather than copying it to plugin preferences."""
import bpy
from . import live
from .physics import KINDS, modifier, cache_locked, mesh_ready
from .skin import conflict


class FLUXSIM_OT_Properties(bpy.types.Operator):
    bl_idname = 'fluxsim.properties'
    bl_label = "打开物理属性"
    bl_description = "切换到 Blender 的物理属性页，布料标题栏右侧可选预设"

    def execute(self, context):
        for area in context.screen.areas:
            if area.type == 'PROPERTIES':
                space = area.spaces.active
                if space.pin_id and space.pin_id != context.active_object:
                    continue
                space.context = 'PHYSICS'
                area.tag_redraw()
                return {'FINISHED'}
        self.report({'WARNING'}, "请打开属性编辑器或取消固定")
        return {'CANCELLED'}


def loop_controls(layout, md):
    cache = md.point_cache
    if cache.is_outdated:
        layout.label(text="缓存已失效", icon='ERROR')
    if not cache_locked(cache):
        layout.operator("fluxsim.warm_loop", icon='TIME').kind = md.type


def draw_loop(self, context):
    if context.object and context.object == context.active_object:
        md = context.cloth if isinstance(self, bpy.types.PHYSICS_PT_cloth_cache) else context.soft_body
        if md:
            loop_controls(self.layout, md)


def draw_cache(layout, md):
    cache = md.point_cache
    box = layout.box()
    box.label(text="原生缓存 · " + md.name, icon='PHYSICS')
    row = box.row(align=True)
    row.enabled = not cache_locked(cache)
    row.prop(cache, 'frame_start', text="起始")
    row.prop(cache, 'frame_end', text="结束")
    if cache.info:
        box.label(text=cache.info)
    loop_controls(box, md)
    if cache.use_external:
        box.label(text="使用外部缓存", icon='LINKED')
    elif cache.is_baking:
        box.label(text="正在烘焙…")
    elif cache.is_baked:
        box.operator("fluxsim.free_bake", icon='TRASH').kind = md.type
    else:
        if bpy.data.is_saved:
            box.prop(cache, 'use_disk_cache', text="磁盘缓存")
        box.operator("fluxsim.bake", icon='REC').kind = md.type


def draw_cloth(box, obj, md):
    s = md.settings
    box.label(text="在物理属性的「布料」标题栏选预设")
    box.prop_search(s, 'vertex_group_mass', obj, 'vertex_groups', text="固定组")
    box.prop(s, 'mass', text="顶点质量")
    box.prop(s, 'quality', text="质量步数")
    box.prop(md.collision_settings, 'use_collision', text="物体碰撞")
    box.prop(md.collision_settings, 'use_self_collision', text="自碰撞")


def draw_skin(box, obj, md):
    s = md.settings
    box.label(text="编辑模式选点，设置局部柔软度", icon='GROUP_VERTEX')
    box.prop(s, 'use_goal', text="跟随动画")
    if s.use_goal:
        box.prop_search(s, 'vertex_group_goal', obj, 'vertex_groups', text="跟随组")
        box.prop(s, 'goal_default', text="默认跟随", slider=True)
        box.prop(s, 'goal_spring', text="回弹刚度")
        box.prop(s, 'goal_friction', text="跟随阻尼")
    box.prop(s, 'use_edges', text="边弹簧")
    if s.use_edges:
        box.prop(s, 'pull', text="抗拉伸")
        box.prop(s, 'push', text="抗压缩")
        box.prop(s, 'damping', text="弹簧阻尼")


class FLUXSIM_PT_Main(bpy.types.Panel):
    bl_label = "FluxSim · 物理"
    bl_idname = "FLUXSIM_PT_main"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'FluxSim'

    def draw(self, context):
        ui, obj = self.layout, context.active_object
        ui.use_property_decorate = False
        if live.draw_status(ui):
            return
        if not obj or obj.type != 'MESH':
            ui.label(text="选择网格", icon='INFO')
            return
        if obj.get('_flux_baked_from'):
            ui.label(text="已烘焙副本，请选择原件", icon='INFO')
            ui.label(text=obj['_flux_baked_from'].name)
            return
        if context.mode == 'EDIT_MESH':
            ui.operator("fluxsim.round_surface", icon='MOD_SMOOTH')
            if obj.fluxsim_skin.enabled:
                ui.operator("fluxsim.fem_region", icon='GROUP_VERTEX')
            if not modifier(obj, 'SOFT_BODY'):
                return
            ui.label(text="原生软体 · 局部跟随", icon='MOD_SOFT')
            if cache_locked(modifier(obj, 'SOFT_BODY').point_cache):
                ui.label(text="请先在物体模式解除缓存")
            else:
                ui.label(text="选择顶点，数值越低越柔软")
                ui.operator("fluxsim.skin_region", icon='GROUP_VERTEX')
                ui.label(text="初次创建独立跟随组，其余区域固定")
            return
        if not mesh_ready(context):
            ui.label(text="请在物体模式选择可编辑网格")
            return
        ui.label(text=obj.name, icon='MESH_DATA')
        ui.operator("fluxsim.properties", icon='PHYSICS')
        has_sim = any(m.type in {'CLOTH', 'SOFT_BODY'} for m in obj.modifiers)
        if obj.fluxsim_skin.enabled:
            ui.label(text="软组织 · XPBD + FEM", icon='MOD_SOFT')
            if obj.fluxsim_skin.collider:
                ui.operator("fluxsim.live_start", icon='PLAY')
            ui.label(text="在物理属性调整参数和缓存")
        elif not has_sim and not conflict(obj):
            ui.operator("fluxsim.skin_enable", text="软组织 · XPBD + FEM", icon='MOD_SOFT')
            if not modifier(obj, 'MESH_CACHE'):
                row = ui.row(align=True)
                row.operator("fluxsim.add_physics", text="添加布料", icon='MOD_CLOTH').kind = 'CLOTH'
                row.operator("fluxsim.add_physics", text="原生软体", icon='MOD_SOFT').kind = 'SOFT_BODY'
        elif not has_sim:
            ui.label(text="缓存回放中，模拟请选择源网格", icon='INFO')
        else:
            row = ui.row(align=True)
            row.operator("screen.frame_jump", text="回到首帧", icon='REW').end = False
            playing = context.screen.is_animation_playing
            row.operator("screen.animation_play", text="暂停" if playing else "播放",
                         icon='PAUSE' if playing else 'PLAY')
        for kind, title, _ in KINDS:
            md = modifier(obj, kind)
            if not md:
                if kind == 'COLLISION':
                    ui.operator("fluxsim.add_physics", text="添加碰撞体", icon='MOD_PHYSICS').kind = kind
                continue
            if kind == 'COLLISION':
                ui.prop(obj.collision, 'use', text="作为碰撞体")
                continue
            box = ui.box()
            box.label(text=title + (" · Soft Body" if kind == 'SOFT_BODY' else " · Cloth"))
            col = box.column()
            col.enabled = not cache_locked(md.point_cache)
            (draw_cloth if kind == 'CLOTH' else draw_skin)(col, obj, md)
            draw_cache(ui, md)
        ui.separator()
        ui.label(text="编辑模式选点可圆润曲面", icon='EDITMODE_HLT')
        for md in obj.modifiers:
            if md.type != 'NODES' or not md.node_group or not md.node_group.get('_fluxsim_round'):
                continue
            box = ui.box()
            box.prop(md, 'show_viewport', text=md.name)
            for item in md.node_group.interface.items_tree:
                if item.item_type == 'SOCKET' and item.in_out == 'INPUT':
                    socket = getattr(md.properties.inputs, item.identifier, None)
                    if hasattr(socket, 'value'):
                        box.prop(socket, 'value', text=item.name)


CLASSES = (FLUXSIM_OT_Properties, FLUXSIM_PT_Main)
