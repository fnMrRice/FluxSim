"""Configure native modifiers. Blender owns integration, deformation and point caches."""
import bpy
from bpy.props import EnumProperty

SIMULATIONS = (
    ('CLOTH', "布料", "使用 Blender 布料和原生预设"),
    ('SOFT_BODY', "皮肤模拟", "使用 Blender 软体跟随骨骼或形态键"),
)
KINDS = (*SIMULATIONS, ('COLLISION', "碰撞体", "供布料和软体碰撞"))
NAMES = {key: label for key, label, _ in KINDS}


def modifier(obj, kind):
    return next((m for m in obj.modifiers if m.type == kind), None)


def mesh_ready(context):
    obj = context.active_object
    return bool(context.mode == 'OBJECT' and obj and obj.type == 'MESH'
                and obj.is_editable and not obj.get('_flux_baked_from'))


def cache_locked(cache):
    return cache.is_baked or cache.is_baking or cache.use_external


class FLUXSIM_OT_AddPhysics(bpy.types.Operator):
    bl_idname = 'fluxsim.add_physics'
    bl_label = "添加原生物理"
    bl_description = "在骨架之后、末尾细分与实体化之前添加修改器，已有设置保持不变"
    bl_options = {'UNDO'}
    kind: EnumProperty(items=KINDS)

    @classmethod
    def poll(cls, context):
        return mesh_ready(context)

    def execute(self, context):
        obj = context.active_object
        if modifier(obj, self.kind):
            self.report({'INFO'}, "已使用现有" + NAMES[self.kind])
            return {'FINISHED'}
        if self.kind != 'COLLISION' and any(m.type in {'CLOTH', 'SOFT_BODY'} for m in obj.modifiers):
            self.report({'WARNING'}, "请使用独立网格，避免同一表面重复解算")
            return {'CANCELLED'}
        stack = obj.modifiers
        index = len(stack)
        while index and stack[index - 1].type in {'SUBSURF', 'SOLIDIFY'}:
            index -= 1
        mod = stack.new(name=NAMES[self.kind], type=self.kind)
        if mod is None:
            self.report({'ERROR'}, "添加修改器失败")
            return {'CANCELLED'}
        try:
            if index != len(stack) - 1:
                result = bpy.ops.object.modifier_move_to_index(
                    modifier=mod.name, index=index, use_selected_objects=False)
                if 'FINISHED' not in result:
                    raise RuntimeError("请检查修改器顺序")
            if self.kind == 'COLLISION':
                obj.collision.use = True
            else:
                cache = mod.point_cache
                cache.frame_end = context.scene.frame_end
                cache.frame_start = context.scene.frame_start
                if self.kind == 'SOFT_BODY':
                    soft = mod.settings
                    soft.use_goal = soft.use_edges = True
                    soft.goal_default = .85
                    soft.goal_spring = .65
                    soft.goal_friction = 6.
                    soft.damping = 3.
                    soft.use_stiff_quads = True
        except Exception:
            stack.remove(mod)
            raise
        return {'FINISHED'}


def change_cache(op, context, free):
    obj = context.active_object
    md = modifier(obj, op.kind)
    if not md:
        op.report({'WARNING'}, "请先添加" + NAMES[op.kind])
        return {'CANCELLED'}
    cache = md.point_cache
    if cache.is_baking or cache.use_external or cache.is_baked != free:
        op.report({'WARNING'}, "请检查当前缓存状态")
        return {'CANCELLED'}
    if not free and (not md.show_viewport or cache.frame_end <= cache.frame_start):
        op.report({'WARNING'}, "请启用修改器的视图显示并设置有效帧范围")
        return {'CANCELLED'}
    if not free and cache.use_disk_cache and not bpy.data.is_saved:
        op.report({'WARNING'}, "磁盘缓存需要先保存工程")
        return {'CANCELLED'}
    action = bpy.ops.ptcache.free_bake if free else bpy.ops.ptcache.bake
    with context.temp_override(point_cache=cache):
        if not action.poll():
            op.report({'WARNING'}, "请检查原生物理缓存设置")
            return {'CANCELLED'}
        result = action() if free else action(bake=True)
    if 'FINISHED' not in result or cache.is_baked == free:
        op.report({'WARNING'}, "缓存操作未完成")
        return {'CANCELLED'}
    return {'FINISHED'}


class FLUXSIM_OT_Bake(bpy.types.Operator):
    bl_idname = 'fluxsim.bake'
    bl_label = "烘焙当前模拟"
    bl_description = "仅烘焙当前物体的原生点缓存"
    kind: EnumProperty(items=SIMULATIONS)

    @classmethod
    def poll(cls, context):
        return mesh_ready(context)

    def execute(self, context):
        return change_cache(self, context, False)


class FLUXSIM_OT_FreeBake(bpy.types.Operator):
    bl_idname = 'fluxsim.free_bake'
    bl_label = "删除当前烘焙"
    bl_description = "仅清除当前物体的这一份原生点缓存"
    kind: EnumProperty(items=SIMULATIONS)

    @classmethod
    def poll(cls, context):
        return mesh_ready(context)

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        return change_cache(self, context, True)


CLASSES = (FLUXSIM_OT_AddPhysics, FLUXSIM_OT_Bake, FLUXSIM_OT_FreeBake)
