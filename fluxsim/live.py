"""One temporary viewport session: live integration or random-access RAM playback."""
from time import perf_counter

import bpy
from bpy.app.handlers import persistent
import numpy as np

from . import tissue_cache
from .dynamics import Simulation

_session = None
_last_error = ""


class Preview:
    def __init__(self, context, source):
        self.source = source
        self.scene = context.scene
        self.layer = context.view_layer
        self.was_selected = source.select_get()
        self.preview = self.mesh = None
        self.last = None
        self.contacts = 0
        self.ms = 0.
        if source.hide_get() or not source.visible_get():
            raise ValueError("请先显示源网格")
        if any(m.type in {'SOFT_BODY', 'CLOTH', 'MESH_SEQUENCE_CACHE'} for m in source.modifiers):
            raise ValueError("请选择未叠加其他模拟的源网格")

    def prepare(self, context):
        obj = self.source
        self.sample(context)
        graph = context.evaluated_depsgraph_get()
        src = obj.evaluated_get(graph)
        if len(src.data.vertices) != len(obj.data.vertices):
            raise ValueError("预览需要保持顶点顺序，请先关闭细分、实体化等拓扑修改器")
        self.mesh = bpy.data.meshes.new_from_object(src, depsgraph=graph, preserve_all_data_layers=True)
        self.preview = bpy.data.objects.new(obj.name+" · 软组织预览", self.mesh)
        self.preview['_fluxsim_contact_preview'] = True
        self.preview.hide_render = True
        self.preview.hide_select = True
        self.preview.color = obj.color
        self.scene.collection.objects.link(self.preview)
        if context.space_data and context.space_data.type == 'VIEW_3D' and context.space_data.local_view:
            self.preview.local_view_set(context.space_data, True)
        for original, slot in zip(obj.material_slots, self.preview.material_slots):
            if original.link == 'OBJECT':
                slot.link = 'OBJECT'
                slot.material = original.material
        self.update(self.scene, context.evaluated_depsgraph_get())
        obj.hide_set(True, view_layer=self.layer)

    def update(self, scene, graph):
        frame = scene.frame_current
        if frame == self.last:
            return
        begin = perf_counter()
        source = self.source.evaluated_get(graph)
        xyz = self.positions(source, graph, frame)
        if len(xyz) != len(self.mesh.vertices):
            raise ValueError("预览期间网格拓扑发生变化")
        self.preview.matrix_world = source.matrix_world
        self.mesh.vertices.foreach_set('co', xyz.ravel())
        self.mesh.update()
        self.last = frame
        self.ms = (perf_counter()-begin)*1000.

    def close(self):
        try:
            if self.source and self.source.name in self.layer.objects:
                self.source.hide_set(False, view_layer=self.layer)
                if self.was_selected:
                    self.source.select_set(True, view_layer=self.layer)
                if self.layer.objects.active is None:
                    self.layer.objects.active = self.source
        except (ReferenceError, RuntimeError):
            pass
        try:
            if self.preview and self.preview.get('_fluxsim_contact_preview'):
                bpy.data.objects.remove(self.preview, do_unlink=True)
        except ReferenceError:
            pass
        try:
            if self.mesh and not self.mesh.users:
                bpy.data.meshes.remove(self.mesh)
        except ReferenceError:
            pass


class MemoryPreview(Preview):
    mode = 'MEMORY'

    def sample(self, context):
        self.start, self.data, self.info = tissue_cache.memory_bake(context, self.source)
        self.data.flags.writeable = False

    def positions(self, source, graph, frame):
        # Time seeking and a loop wrap are identical: no solver state or cache writes.
        i = min(max(frame-self.start, 0), len(self.data)-1)
        return self.data[i]


class LivePreview(Preview):
    mode = 'LIVE'

    def sample(self, context):
        obj = self.source
        weight = tissue_cache.weights(obj, obj.fluxsim_skin.group_name)
        islands = list(tissue_cache.patches(obj.data, weight))
        if not islands:
            raise ValueError("请先设置软组织区域")
        self.sim = Simulation(context, obj, weight, islands)
        # A grasp binds in an earlier contact frame. Reconstruct that state if
        # the user starts preview while the fingers are already pulling away.
        warm = self.sim.colliders and obj.fluxsim_skin.grasp > 0.
        if self.sim.reference or warm:
            original = self.scene.frame_current, self.scene.frame_subframe
            try:
                self.sim.capture_reference(context)
                if warm:
                    for f in range(max(self.scene.frame_start, original[0]-120), original[0]):
                        self.scene.frame_set(f)
                        graph = context.evaluated_depsgraph_get()
                        self.sim.positions(obj.evaluated_get(graph), graph, f)
            finally:
                self.scene.frame_set(original[0], subframe=original[1])

    def positions(self, source, graph, frame):
        xyz = self.sim.positions(source, graph, frame)
        self.contacts = self.sim.contacts
        return xyz


def status():
    if isinstance(_session, MemoryPreview):
        return f"内存 · {len(_session.data)} 帧 · {_session.data.nbytes/tissue_cache.MIB:.2f} MiB"
    if _session:
        state = "抓握中" if _session.sim.grasps else f"接触 {_session.contacts} 点"
        return f"实时 · {state} · {_session.ms:.1f} ms"
    return ""


def end_other_mode(obj, mode):
    if _session and _session.source == obj and mode != _session.mode:
        stop()


@persistent
def stop(*args):
    global _session
    old, _session = _session, None
    for name, func in HANDLERS:
        handlers = getattr(bpy.app.handlers, name)
        if func in handlers:
            handlers.remove(func)
    if old:
        old.close()


@persistent
def frame_changed(scene, graph):
    global _last_error
    if not _session or not graph or graph.mode != 'VIEWPORT' or scene != _session.scene:
        return
    if bpy.app.is_job_running('RENDER'):
        return
    try:
        _session.update(scene, graph)
    except Exception as exc:
        _last_error = str(exc)
        print("FluxSim 接触预览已停止:", exc)
        stop()


class StartPreview:
    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return bool(not _session and context.mode == 'OBJECT' and obj and obj.type == 'MESH'
                    and obj.fluxsim_skin.enabled and not bpy.app.is_job_running('RENDER'))

    def execute(self, context):
        global _session, _last_error
        preview = None
        obj = context.active_object
        s = obj.fluxsim_skin
        old = s.playback_mode
        if self.preview_type is MemoryPreview and context.screen.is_animation_playing:
            self.report({'WARNING'}, "请先暂停播放再生成内存缓存")
            return {'CANCELLED'}
        try:
            s.playback_mode = self.preview_type.mode
            preview = self.preview_type(context, obj)
            preview.prepare(context)
        except Exception as exc:
            if preview:
                preview.close()
            s.playback_mode = old
            self.report({'WARNING'}, str(exc) or "请缩短缓存区间后重试")
            return {'CANCELLED'}
        _session = preview
        for name, func in HANDLERS:
            getattr(bpy.app.handlers, name).append(func)
        _last_error = ""
        return {'FINISHED'}


class FLUXSIM_OT_LiveStart(StartPreview, bpy.types.Operator):
    bl_idname = "fluxsim.live_start"
    bl_label = "开始实时解算"
    bl_description = "播放时逐帧计算，倒放或回绕时重新初始化"
    preview_type = LivePreview


class FLUXSIM_OT_MemoryStart(StartPreview, bpy.types.Operator):
    bl_idname = "fluxsim.memory_start"
    bl_label = "生成内存缓存"
    bl_description = "解算完整区间并在内存中回放，支持循环和任意跳帧，不写入文件"
    preview_type = MemoryPreview


class FLUXSIM_OT_MemoryToDisk(bpy.types.Operator):
    bl_idname = 'fluxsim.memory_to_disk'
    bl_label = "转存硬盘"
    bl_description = "将当前内存帧直接保存为 PC2 并切换到硬盘缓存，供渲染使用"

    @classmethod
    def poll(cls, context):
        return isinstance(_session, MemoryPreview) and not bpy.app.is_job_running('RENDER')

    def execute(self, context):
        playback = _session
        try:
            tissue_cache.store_memory(playback.source, playback.start, playback.data, playback.info)
        except (RuntimeError, ValueError, OSError, MemoryError) as exc:
            self.report({'WARNING'}, str(exc) or "转存失败，内存缓存已保留")
            return {'CANCELLED'}
        stop()
        playback.source.fluxsim_skin.playback_mode = 'DISK'
        self.report({'INFO'}, f"已转存 {len(playback.data)} 帧")
        return {'FINISHED'}


class FLUXSIM_OT_LiveStop(bpy.types.Operator):
    bl_idname = "fluxsim.live_stop"
    bl_label = "停止预览"

    @classmethod
    def poll(cls, context):
        return _session is not None

    def execute(self, context):
        stop()
        return {'FINISHED'}


def draw_modes(layout, settings):
    """Use the same cache section before and during a preview."""
    header, body = layout.panel("fluxsim_tissue_cache", default_closed=False)
    header.label(text="缓存")
    if not body:
        if _session:
            header.operator("fluxsim.live_stop", text="", icon='PAUSE')
        return None
    body.use_property_split = True
    body.use_property_decorate = False
    row = body.row(align=True)
    row.use_property_split = False
    row.prop(settings, 'playback_mode', expand=True)
    return body


def draw_status(layout):
    if _session:
        s = _session.source.fluxsim_skin
        layout = draw_modes(layout, s)
        if not layout:
            return True
        layout.label(text=status(), icon='TIME')
        extra = (_session.info.splitlines()[1:] if isinstance(_session, MemoryPreview)
                 else _session.sim.diagnostics())
        for line in extra:
            layout.label(text=line)
        if isinstance(_session, MemoryPreview):
            layout.label(text="切换、保存或停止会释放内存", icon='INFO')
            layout.prop(s, 'directory')
            layout.prop(s, 'cache_name')
            row = layout.row(align=True)
            row.operator("fluxsim.memory_to_disk", icon='FILE_TICK')
            row.operator("fluxsim.live_stop", text="释放内存", icon='X')
        else:
            layout.operator("fluxsim.live_stop", icon='PAUSE')
        return True
    if _last_error:
        layout.label(text=_last_error[:90], icon='ERROR')
    return False


HANDLERS = (('frame_change_post', frame_changed), ('save_pre', stop), ('load_pre', stop),
            ('undo_pre', stop), ('redo_pre', stop))
CLASSES = (FLUXSIM_OT_LiveStart, FLUXSIM_OT_MemoryStart, FLUXSIM_OT_MemoryToDisk, FLUXSIM_OT_LiveStop)
