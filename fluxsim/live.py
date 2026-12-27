"""One temporary viewport session: live integration or random-access RAM playback."""
from time import perf_counter

import bpy
from bpy.app.handlers import persistent
import numpy as np

from . import tissue_cache
from .controls import PROPERTIES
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
    companions = ()

    def close(self):
        for other in self.companions:
            other.close()
        self.companions = ()
        super().close()

    def sample(self, context):
        s = self.source.fluxsim_skin
        self.step = s.frame_step
        self.end = tissue_cache.frame_range(self.scene, s)[1]
        self.start, self.data, self.info = tissue_cache.memory_bake(context, self.source)
        self.data.flags.writeable = False

    def positions(self, source, graph, frame):
        # Time seeking and a loop wrap are identical: no solver state or cache writes.
        return tissue_cache.memory_frame(self.data, self.start, self.end, self.step, frame)


class LivePreview(Preview):
    mode = 'LIVE'

    # Grip, grasp and force fields are read directly on every step. In
    # particular a grasp key must never reset its own material-point binding.
    _geometry = ('group_name', 'depth', 'resolution', 'layers', 'hardness_group',
                 'hardness', 'handle', 'radius', 'collider', 'collision_collection',
                 'use_edge_collision', 'use_face_collision')
    _tuning = ('time_scale', 'density', 'drag', 'mu', 'bulk', 'surface', 'foundation',
               'gravity', 'inertia', 'substeps', 'iterations', 'margin', 'pressure')

    def _settings(self):
        s = self.source.fluxsim_skin
        scene = self.scene
        geometry = tuple(getattr(s, k) for k in self._geometry) + (scene.unit_settings.scale_length,)
        tuning = tuple(getattr(s, k) for k in self._tuning)
        tuning += tuple(getattr(s, k) for k in PROPERTIES
                        if k != 'grasp' and not k.startswith('field_') and k not in self._geometry)
        return geometry, tuning + (tuple(scene.gravity), scene.use_gravity,
                                   scene.render.fps, scene.render.fps_base)

    def _simulation(self):
        obj = self.source
        weight = tissue_cache.weights(obj, obj.fluxsim_skin.group_name)
        islands = list(tissue_cache.patches(obj.data, weight))
        if not islands:
            raise ValueError("请先设置软组织区域")
        return Simulation(self, obj, weight, islands)

    def sample(self, context):
        self.view_layer = self.layer
        self.settings = self._settings()
        self.sim = self._simulation()
        obj = self.source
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
        settings = self._settings()
        if settings != self.settings:
            old = self.sim
            if settings[0] == self.settings[0]:
                sim = Simulation(self, self.source, old.weight, old.islands)
                sim.rest, sim.seam, sim.last = old.rest, old.seam, old.last
                if old.last is not None:
                    sim.solvers = old.solvers
                    for patch, ids in zip(sim.solvers, sim.islands):
                        patch.retune(dict(sim.cfg, weights=sim.fields[ids]), **sim.params)
            else:
                sim = self._simulation()
                if sim.reference:
                    sim.set_reference(old.rest)
            self.sim, self.settings = sim, settings
        xyz = self.sim.positions(source, graph, frame)
        self.contacts = self.sim.contacts
        return xyz


def status():
    if isinstance(_session, MemoryPreview):
        if _session.companions:
            size = sum(p.data.nbytes for p in (_session, *_session.companions))
            return f"内存 · {1+len(_session.companions)} 个物体 · {size/tissue_cache.MIB:.2f} MiB"
        return f"内存 · {_session.end-_session.start+1} 帧 · {_session.data.nbytes/tissue_cache.MIB:.2f} MiB"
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
        if isinstance(_session, MemoryPreview):
            for other in _session.companions:
                other.update(scene, graph)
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
        items = (playback, *playback.companions)
        try:
            for item in items:
                tissue_cache.store_memory(item.source, item.start, item.data, item.info,
                                          step=item.step, end=item.end)
        except (RuntimeError, ValueError, OSError, MemoryError) as exc:
            self.report({'WARNING'}, str(exc) or "转存失败，内存缓存已保留")
            return {'CANCELLED'}
        stop()
        for item in items:
            item.source.fluxsim_skin.playback_mode = 'DISK'
        self.report({'INFO'}, f"已转存 {playback.end-playback.start+1} 帧")
        return {'FINISHED'}


class FLUXSIM_OT_LiveStop(bpy.types.Operator):
    bl_idname = "fluxsim.live_stop"
    bl_label = "停止预览"

    @classmethod
    def poll(cls, context):
        return _session is not None

    def execute(self, context):
        source = _session.source if isinstance(_session, LivePreview) else None
        stop()
        if source:
            source.fluxsim_skin.use_realtime = False
        return {'FINISHED'}


class FLUXSIM_OT_TissueAll(bpy.types.Operator):
    bl_idname = 'fluxsim.tissue_all'
    bl_label = "批量处理软组织缓存"
    bl_description = "处理当前视图层可见的 FluxSim 软组织；解除烘焙保留文件，跳过实时物体"
    action: bpy.props.EnumProperty(items=[('BAKE', "烘焙", ""), ('FREE', "解除", ""),
                                         ('UPDATE', "计算至帧", "")])

    @classmethod
    def poll(cls, context):
        return bool(not _session and context.mode == 'OBJECT' and context.screen and
                    not context.screen.is_animation_playing and not bpy.app.is_job_running('RENDER')
                    and context.active_object and not context.active_object.fluxsim_skin.use_realtime)

    def execute(self, context):
        from .skin import conflict, unlink
        global _session, _last_error
        targets = [o for o in context.view_layer.objects if o.type == 'MESH' and o.is_editable
                   and o.fluxsim_skin.enabled and not o.fluxsim_skin.use_realtime
                   and o.visible_get() and not conflict(o)]
        targets.sort(key=lambda o: o != context.active_object)
        memory, done = [], 0
        try:
            for obj in targets:
                s = obj.fluxsim_skin
                linked = tissue_cache.cache_modifier(obj)
                if self.action == 'FREE':
                    if linked:
                        unlink(obj)
                        done += 1
                    continue
                if linked and s.use_disk_cache:
                    continue
                start, end = tissue_cache.frame_range(context.scene, s)
                if self.action == 'UPDATE':
                    end = min(context.scene.frame_current, end)
                    if end <= start:
                        continue
                if s.use_disk_cache and self.action == 'BAKE':
                    tissue_cache.bake(context, obj)
                else:
                    previous = s.scene_range, s.frame_start, s.frame_end
                    try:
                        s.scene_range, s.frame_start, s.frame_end = False, start, end
                        preview = MemoryPreview(context, obj)
                        memory.append(preview)
                        preview.prepare(context)
                    finally:
                        s.scene_range, s.frame_start, s.frame_end = previous
                done += 1
            if memory:
                _session = memory[0]
                _session.companions = tuple(memory[1:])
                for name, func in HANDLERS:
                    getattr(bpy.app.handlers, name).append(func)
                _last_error = ""
        except Exception as exc:
            for item in memory:
                item.close()
            self.report({'WARNING'}, f"{obj.name}：{exc}")
            return {'CANCELLED'}
        self.report({'INFO'}, f"已处理 {done} 个软组织物体")
        return {'FINISHED'}


def draw_status(layout, obj):
    """Resolve preview selection without replacing the source's settings form."""
    if not _session:
        if _last_error:
            layout.label(text=_last_error[:90], icon='ERROR')
        return None
    # Hiding the source can leave no active object. A batch can also have
    # several proxies; bind each to its own source, not always the first one.
    if obj is None or obj == _session.source or obj == _session.preview:
        return _session
    if isinstance(_session, MemoryPreview):
        for other in _session.companions:
            if obj == other.source or obj == other.preview:
                return other
    # Leave an unrelated selection's own controls accessible.
    row = layout.row(align=True)
    row.label(text="正在预览 · " + _session.source.name, icon='TIME')
    row.operator("fluxsim.live_stop", icon='PAUSE')
    return None


HANDLERS = (('frame_change_post', frame_changed), ('save_pre', stop), ('load_pre', stop),
            ('undo_pre', stop), ('redo_pre', stop))
CLASSES = (FLUXSIM_OT_LiveStart, FLUXSIM_OT_MemoryStart, FLUXSIM_OT_MemoryToDisk,
           FLUXSIM_OT_LiveStop, FLUXSIM_OT_TissueAll)
