"""Configure native modifiers. Blender owns integration, deformation and point caches."""
import bmesh
import bpy
from bpy.props import EnumProperty, FloatProperty, IntProperty

SIMULATIONS = (
    ('CLOTH', "布料", "使用 Blender 布料和原生预设"),
    ('SOFT_BODY', "原生软体", "使用 Blender 软体跟随骨骼或形态键"),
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
        if self.kind != 'COLLISION' and (obj.fluxsim_skin.enabled or
                                        any(m.type in {'CLOTH', 'SOFT_BODY'} for m in obj.modifiers)):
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


class FLUXSIM_OT_SkinRegion(bpy.types.Operator):
    bl_idname = 'fluxsim.skin_region'
    bl_label = "设置软体区域"
    bl_description = "将选区写入独立的软体目标组，未指定区域跟随动画。保留骨骼权重"
    bl_options = {'REGISTER', 'UNDO'}
    follow: FloatProperty(name="选区跟随", default=.70, min=0., max=1.,
                          description="越低越柔软，1 完全跟随动画")
    rings: IntProperty(name="过渡环数", default=3, min=0, max=20,
                       description="沿网格向选区外平滑过渡到完全跟随")

    @classmethod
    def poll(cls, context):
        obj = context.edit_object
        if context.mode != 'EDIT_MESH' or not obj or not obj.is_editable or not obj.data.is_editable:
            return False
        md = modifier(obj, 'SOFT_BODY')
        return bool(md and not cache_locked(md.point_cache))

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        obj = context.edit_object
        if obj.data.users != 1 or len(context.objects_in_mode) != 1:
            self.report({'WARNING'}, "请单独编辑一个独享网格数据的物体")
            return {'CANCELLED'}
        bm = bmesh.from_edit_mesh(obj.data)
        selected = {v for v in bm.verts if v.select and not v.hide}
        if not selected:
            self.report({'WARNING'}, "请选择需要调整的顶点")
            return {'CANCELLED'}
        soft = modifier(obj, 'SOFT_BODY').settings
        group = obj.vertex_groups.get(obj.get('_fluxsim_skin_group', ''))
        if group and group.lock_weight:
            self.report({'WARNING'}, "跟随组已锁定")
            return {'CANCELLED'}
        # Never write to a pre-existing rig or user-specified goal group.
        new = group is None
        if new:
            group = obj.vertex_groups.new(name="FluxSim · 软体跟随")
            obj['_fluxsim_skin_group'] = group.name
        layer = bm.verts.layers.deform.verify()
        idx = group.index
        if new:
            for v in bm.verts:
                v[layer][idx] = 1.
        for v in selected:
            v[layer][idx] = self.follow
        seen, frontier = selected.copy(), selected
        for k in range(1, self.rings + 1):
            frontier = {e.other_vert(v) for v in frontier for e in v.link_edges
                        if not e.hide and not e.other_vert(v).hide} - seen
            if not frontier:
                break
            seen.update(frontier)
            t = k / (self.rings + 1)
            weight = self.follow + (1. - self.follow) * t*t*(3. - 2.*t)
            for v in frontier:
                v[layer][idx] = min(weight, v[layer].get(idx, 1.))
        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        soft.use_goal = True
        soft.vertex_group_goal = group.name
        soft.goal_min, soft.goal_max, soft.goal_default = 0., 1., 1.
        self.report({'INFO'}, f"已设置 {len(selected)} 个顶点，过渡 {len(seen)-len(selected)} 个")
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


class FLUXSIM_OT_WarmLoop(bpy.types.Operator):
    bl_idname = 'fluxsim.warm_loop'
    bl_label = "预热循环缓存"
    bl_description = "用 Blender 计算当前点缓存至播放末帧，返回原帧；保留编辑能力"
    kind: EnumProperty(items=SIMULATIONS)

    @classmethod
    def poll(cls, context):
        return mesh_ready(context) and not context.screen.is_animation_playing

    def execute(self, context):
        md = modifier(context.active_object, self.kind)
        if not md or not md.show_viewport or cache_locked(md.point_cache):
            self.report({'WARNING'}, "请启用未烘焙的原生模拟")
            return {'CANCELLED'}
        scene, cache = context.scene, md.point_cache
        start, end = ((scene.frame_preview_start, scene.frame_preview_end)
                      if scene.use_preview_range else (scene.frame_start, scene.frame_end))
        if cache.frame_start > start or cache.frame_end < end or end <= start:
            self.report({'WARNING'}, f"请让缓存覆盖播放范围 {start} – {end}")
            return {'CANCELLED'}
        original = scene.frame_current, scene.frame_subframe
        try:
            # Blender's "Calculate to Frame" is scoped to this point cache.
            # Unlike playback, it does not skip frames to maintain audio sync.
            scene.frame_current = end
            with context.temp_override(point_cache=cache):
                if not bpy.ops.ptcache.bake.poll():
                    self.report({'WARNING'}, "当前点缓存不可计算")
                    return {'CANCELLED'}
                result = bpy.ops.ptcache.bake(bake=False)
        finally:
            scene.frame_set(original[0], subframe=original[1])
        if 'FINISHED' not in result or cache.is_outdated or not cache.info:
            self.report({'WARNING'}, "缓存未就绪，请检查上游动画或直接烘焙")
            return {'CANCELLED'}
        self.report({'INFO'}, cache.info)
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


CLASSES = (FLUXSIM_OT_AddPhysics, FLUXSIM_OT_SkinRegion, FLUXSIM_OT_WarmLoop,
           FLUXSIM_OT_Bake, FLUXSIM_OT_FreeBake)
