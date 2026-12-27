"""Per-object tetrahedral tissue settings and opt-in operators."""
import bmesh
import bpy
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, IntProperty,
                       PointerProperty, StringProperty)

from .physics import mesh_ready, modifier
from . import live
from .tissue_cache import attach, bake, cache_modifier, load_header, _tail


def disk_visibility(obj, enabled):
    """Mute only a visible FluxSim playback modifier; never touch render flags."""
    s = obj.fluxsim_skin
    md = cache_modifier(obj)
    if enabled:
        if md and s.muted_uid and md.persistent_uid == s.muted_uid:
            md.show_viewport = True
        if s.muted_uid:
            s.muted_uid = 0
    elif md and md.show_viewport:
        s.muted_uid = md.persistent_uid
        md.show_viewport = False


def change_mode(self, context):
    obj = self.id_data
    live.end_other_mode(obj, self.playback_mode)
    disk_visibility(obj, self.playback_mode == 'DISK')


def sync_visibility(unloading=False):
    for obj in getattr(bpy.data, 'objects', ()):
        if (obj.type == 'MESH' and obj.is_editable and obj.is_property_set("fluxsim_skin")
                and obj.fluxsim_skin.enabled and obj.fluxsim_skin.cache_uid):
            disk_visibility(obj, unloading or obj.fluxsim_skin.playback_mode == 'DISK')


class FLUXSIM_PG_Tissue(bpy.types.PropertyGroup):
    enabled: BoolProperty(default=False, options=set())
    soft_uid: IntProperty(options={'HIDDEN'})
    playback_mode: EnumProperty(
        name="播放方式", default='MEMORY', options=set(), update=change_mode,
        items=[('LIVE', "实时解算", "播放时逐帧计算，适合调试参数"),
               ('MEMORY', "内存缓存", "先计算整个区间，跳帧和循环时直接读取内存"),
               ('DISK', "硬盘缓存", "烘焙或载入外部 PC2，支持渲染和重新打开工程")])
    memory_limit: IntProperty(name="缓存上限 (MiB)", default=512, min=1, max=32768,
                              description="单次预览的顶点缓存上限，不含解算工作空间", options=set())
    muted_uid: IntProperty(options={'HIDDEN'})
    group_name: StringProperty(name="活动区域", description="权重 1 为完全参与，0 跟随原动画", options=set())
    hardness_group: StringProperty(name="刚度组", options=set())
    hardness: FloatProperty(name="组内刚度倍率", default=2., min=.1, max=4., options=set())
    depth: FloatProperty(name="组织厚度 (m)", default=.055, min=.001, max=1., precision=4, options=set())
    density: FloatProperty(name="密度 (kg/m³)", default=1000., min=1., max=10000., options=set())
    mu: FloatProperty(name="剪切模量 (Pa)", default=1450., min=10., max=1.e7, options=set())
    bulk: FloatProperty(name="体积模量 (Pa)", default=275000., min=100., max=1.e9, options=set(),
                        description="越高越抵抗体积变化；高刚度可配合更多子步和迭代")
    surface: FloatProperty(name="表层刚度倍率", default=1.95, min=.1, max=10., options=set())
    foundation: FloatProperty(name="深层刚度倍率", default=1.55, min=.1, max=10., options=set())
    drag: FloatProperty(name="速度阻尼 (1/s)", default=14., min=0., max=200., options=set())
    gravity: FloatProperty(name="重力倍率", default=1., min=0., max=2., options=set())
    inertia: FloatProperty(name="惯性倍率", default=1., min=0., max=4., options=set())
    collider: PointerProperty(name="接触网格", type=bpy.types.Object,
                             poll=lambda self, ob: ob.type == 'MESH' and ob != self.id_data,
                             description="选择用于压入的网格，例如有动画的手或压板", options=set())
    margin: FloatProperty(name="接触间距 (m)", default=.002, min=0., max=.03, precision=4, options=set())
    pressure: FloatProperty(name="接触刚度 (N/m³)", default=3000000., min=100., max=1.e8, options=set())
    time_scale: FloatProperty(name="时间倍率", default=1., min=.1, max=4., options=set())
    handle: PointerProperty(name="牵引物体", type=bpy.types.Object, options=set(),
                            description="首帧将物体原点放在受力点，移动物体可推压或牵拉")
    radius: FloatProperty(name="作用半径 (m)", min=.001, max=1., default=.025, precision=4, options=set())
    grip: FloatProperty(name="牵引刚度 (N/m³)", default=1500000., min=0., max=1.e8,
                        description="可设关键帧，降至 0 松开牵引")
    resolution: EnumProperty(name="横向分辨率", default='11', options=set(),
                             items=[(str(i), f"{i} × {i}", "") for i in range(7, 18, 2)])
    layers: IntProperty(name="深度层数", default=3, min=2, max=5, options=set())
    substeps: IntProperty(name="每帧子步", default=8, min=1, max=48, options=set())
    iterations: IntProperty(name="约束迭代", default=6, min=1, max=32, options=set())
    scene_range: BoolProperty(name="跟随场景范围", default=True, options=set())
    frame_start: IntProperty(name="起始", default=1, min=-1048574, max=1048574, options=set())
    frame_end: IntProperty(name="结束", default=250, min=-1048574, max=1048574, options=set())
    directory: StringProperty(name="目录", subtype='DIR_PATH', default="//FluxSim-Vertices/", options=set())
    cache_name: StringProperty(name="缓存名称", options=set())
    cache_uid: IntProperty(options={'HIDDEN'})
    stats: StringProperty(options={'HIDDEN'})


def conflict(obj):
    return any(md.type in {'CLOTH', 'MESH_SEQUENCE_CACHE'} for md in obj.modifiers)


class FLUXSIM_OT_EnableTissue(bpy.types.Operator):
    bl_idname = 'fluxsim.skin_enable'
    bl_label = "软组织"
    bl_description = "在源网格上设置 XPBD + 四面体 FEM 模拟"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        return mesh_ready(context) and not context.active_object.fluxsim_skin.enabled

    def execute(self, context):
        obj = context.active_object
        if conflict(obj):
            self.report({'WARNING'}, "请选择未添加布料或序列缓存的源网格")
            return {'CANCELLED'}
        s = obj.fluxsim_skin
        existing = modifier(obj, 'SOFT_BODY')
        s.soft_uid = existing.persistent_uid if existing else 0
        s.enabled = True
        if not s.cache_name:
            s.cache_name = bpy.path.clean_name(obj.name)
            s.frame_start, s.frame_end = context.scene.frame_start, context.scene.frame_end
        return {'FINISHED'}


class TissueOperator:
    @classmethod
    def poll(cls, context):
        return not live.status() and mesh_ready(context) and context.active_object.fluxsim_skin.enabled


class FLUXSIM_OT_SoftLayerAdd(TissueOperator, bpy.types.Operator):
    bl_idname = 'fluxsim.soft_layer_add'
    bl_label = "添加原生软体层"
    bl_description = "让 Blender 软体先解算，XPBD + FEM 再处理局部区域；保留已有软体参数"
    bl_options = {'UNDO'}

    def execute(self, context):
        obj = context.active_object
        if conflict(obj) or context.screen.is_animation_playing:
            self.report({'WARNING'}, "请暂停播放，并选择未添加布料或序列缓存的网格")
            return {'CANCELLED'}
        md = modifier(obj, 'SOFT_BODY')
        if not md:
            stack, cache = obj.modifiers, cache_modifier(obj)
            idx = len(stack)
            while idx and (stack[idx-1] == cache or _tail(stack[idx-1])):
                idx -= 1
            md = stack.new("软组织 · 原生软体", 'SOFT_BODY')
            if not md:
                self.report({'WARNING'}, "请检查网格是否允许添加软体")
                return {'CANCELLED'}
            try:
                # Blender can insert Soft Body before topology-changing modifiers
                # automatically. Never move a different modifier in its place.
                pos = stack.find(md.name)
                if pos > idx:
                    stack.move(pos, idx)
                md.point_cache.frame_end = context.scene.frame_end
                md.point_cache.frame_start = context.scene.frame_start
            except Exception:
                stack.remove(md)
                raise
        obj.fluxsim_skin.soft_uid = md.persistent_uid
        self.report({'INFO'}, "在「软体」面板调整参数，修改后请重新生成软组织缓存")
        return {'FINISHED'}


class FLUXSIM_OT_DisableTissue(TissueOperator, bpy.types.Operator):
    bl_idname = 'fluxsim.skin_disable'
    bl_label = "移除软组织"
    bl_description = "移除软组织面板和缓存引用，保留顶点组与磁盘文件"
    bl_options = {'UNDO'}

    def execute(self, context):
        obj = context.active_object
        if cache_modifier(obj):
            unlink(obj)
        obj.fluxsim_skin.soft_uid = 0
        obj.fluxsim_skin.enabled = False
        return {'FINISHED'}


class FLUXSIM_OT_TissueRegion(bpy.types.Operator):
    bl_idname = 'fluxsim.fem_region'
    bl_label = "设置软组织区域"
    bl_description = "从所选顶点新建独立权重组，支持多个分开的局部区域"
    bl_options = {'UNDO', 'REGISTER'}
    rings: IntProperty(name="过渡环数", default=2, min=0, max=20)
    weight: FloatProperty(name="活动权重", default=1., min=.01, max=1.)

    @classmethod
    def poll(cls, context):
        obj = context.edit_object
        return (context.mode == 'EDIT_MESH' and obj and obj.is_editable
                and obj.data.is_editable and obj.fluxsim_skin.enabled)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        obj = context.edit_object
        if len(context.objects_in_mode) != 1 or obj.data.users != 1:
            self.report({'WARNING'}, "请单独编辑一个独享网格数据的物体")
            return {'CANCELLED'}
        bm = bmesh.from_edit_mesh(obj.data)
        bm.verts.index_update()
        front = {v for v in bm.verts if v.select and not v.hide}
        if len(front) < 3:
            self.report({'WARNING'}, "请选中一片局部表面")
            return {'CANCELLED'}
        values = {v.index: self.weight for v in front}
        for k in range(1, self.rings + 1):
            front = {w for v in front for e in v.link_edges if not e.hide
                     for w in (e.other_vert(v),) if not w.hide and w.index not in values}
            t = k / (self.rings + 1)
            values.update((v.index, self.weight*(1.-t*t*(3.-2.*t))) for v in front)
        group = obj.vertex_groups.new(name="FluxSim · 软组织")
        layer = bm.verts.layers.deform.verify()
        bm.verts.ensure_lookup_table()
        for idx, weight in values.items():
            bm.verts[idx][layer][group.index] = weight
        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        obj.fluxsim_skin.group_name = group.name
        return {'FINISHED'}


def unlink(obj):
    obj.modifiers.remove(cache_modifier(obj))
    obj.fluxsim_skin.cache_uid = 0
    obj.fluxsim_skin.muted_uid = 0
    obj.fluxsim_skin.stats = ""


class FLUXSIM_OT_UnlinkTissue(TissueOperator, bpy.types.Operator):
    bl_idname = 'fluxsim.fem_unlink'
    bl_label = "解除缓存"
    bl_description = "移除本次回放修改器，保留磁盘上的 PC2"
    bl_options = {'UNDO'}

    def execute(self, context):
        obj = context.active_object
        if not cache_modifier(obj):
            return {'CANCELLED'}
        unlink(obj)
        return {'FINISHED'}


class FLUXSIM_OT_LoadTissue(TissueOperator, bpy.types.Operator):
    bl_idname = 'fluxsim.fem_load'
    bl_label = "载入缓存"
    bl_description = "载入同一网格、相同顶点顺序的 PC2"
    bl_options = {'UNDO'}
    filepath: StringProperty(subtype='FILE_PATH')
    filter_glob: StringProperty(default="*.pc2", options={'HIDDEN'})

    def invoke(self, context, event):
        self.filepath = bpy.path.abspath(context.active_object.fluxsim_skin.directory)
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        obj = context.active_object
        try:
            if conflict(obj):
                raise ValueError("请先移除其他模拟或网格缓存")
            path, start, frames = load_header(self.filepath, len(obj.data.vertices))
            attach(obj, path, start)
            obj.fluxsim_skin.playback_mode = 'DISK'
            obj.fluxsim_skin.stats = f"已载入 {frames} 帧"
        except (OSError, ValueError, RuntimeError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class FLUXSIM_OT_BakeTissue(TissueOperator, bpy.types.Operator):
    bl_idname = 'fluxsim.fem_bake'
    bl_label = "烘焙软组织"
    bl_description = "采样骨骼和形态键，解算 XPBD + 四面体 FEM 并生成独立 PC2"
    bl_options = {'UNDO'}

    def execute(self, context):
        obj = context.active_object
        if conflict(obj) or context.screen.is_animation_playing:
            self.report({'WARNING'}, "请暂停播放，并选择没有其他模拟或缓存的源网格")
            return {'CANCELLED'}
        try:
            bake(context, obj)
            obj.fluxsim_skin.playback_mode = 'DISK'
        except (ValueError, RuntimeError, OSError, MemoryError, ArithmeticError) as exc:
            self.report({'WARNING'}, str(exc) or "请缩小帧范围或选区后重试")
            return {'CANCELLED'}
        self.report({'INFO'}, obj.fluxsim_skin.stats)
        return {'FINISHED'}


CLASSES = (FLUXSIM_PG_Tissue, FLUXSIM_OT_EnableTissue, FLUXSIM_OT_SoftLayerAdd, FLUXSIM_OT_DisableTissue,
           FLUXSIM_OT_TissueRegion, FLUXSIM_OT_UnlinkTissue, FLUXSIM_OT_LoadTissue,
           FLUXSIM_OT_BakeTissue)
