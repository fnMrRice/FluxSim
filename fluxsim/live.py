"""One view-only contact session. Never write to the source mesh or a point cache."""
from time import perf_counter

import bpy
from bpy.app.handlers import persistent
import numpy as np

from . import tissue, tissue_cache

_session = None
_last_error = ""


def _coords(mesh, field='co'):
    data = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get(field, data.ravel())
    return data


def _world(obj, unit):
    matrix = np.array(obj.matrix_world)
    return matrix[:3, :3]*unit, matrix[:3, 3]*unit


def _surface(obj, graph, unit):
    evaluated = obj.evaluated_get(graph)
    mesh = evaluated.data
    xyz = _coords(mesh)
    if not len(mesh.loop_triangles):
        raise ValueError("接触物体需要有面")
    tri = np.empty((len(mesh.loop_triangles), 3), np.int32)
    mesh.loop_triangles.foreach_get('vertices', tri.ravel())
    linear, center = _world(evaluated, unit)
    return xyz @ linear.T + center, tri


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
        s = source.fluxsim_skin
        self.collider = s.collider
        if not self.collider or self.collider.type != 'MESH' or self.collider == source:
            raise ValueError("请选择另一个网格作为接触物体")
        if source.hide_get() or not source.visible_get() or self.collider.name not in self.layer.objects:
            raise ValueError("请检查源网格与接触物体在当前视图层中的可见性")
        if tissue_cache.cache_modifier(source):
            raise ValueError("请先解除软组织烘焙，再开始预览")
        if any(m.type in {'SOFT_BODY','CLOTH','MESH_SEQUENCE_CACHE'} for m in source.modifiers):
            raise ValueError("请选择未叠加其他模拟的源网格")
        self.unit = self.scene.unit_settings.scale_length
        self.weight = tissue_cache.weights(source, s.group_name)
        self.islands = list(tissue_cache.patches(source.data, self.weight))
        if not self.islands:
            raise ValueError("请先设置软组织区域")
        self.rigidity = None
        if s.hardness_group:
            w = tissue_cache.weights(source, s.hardness_group)
            self.rigidity = np.clip(1.+w*(s.hardness-1.), .1, 4.)
        self.params = tissue_cache.parameters(self.scene, s)
        self.margin, self.pressure = s.margin, s.pressure
        self.reference = any(m.type == 'MESH_CACHE' and m.show_viewport for m in source.modifiers)
        self.rest = None

    def prepare(self, context):
        obj = self.source
        if self.reference:
            # A pre-baked contact is not a stress-free pose. Take the reference
            # frame once and replace (not add to) motion in the masked region.
            original = self.scene.frame_current, self.scene.frame_subframe
            try:
                self.scene.frame_set(self.scene.frame_start)
                src = obj.evaluated_get(context.evaluated_depsgraph_get())
                self.rest = _coords(src.data), _coords(src.data, 'normal')
            finally:
                self.scene.frame_set(original[0], subframe=original[1])
        graph = context.evaluated_depsgraph_get()
        src = obj.evaluated_get(graph)
        if len(src.data.vertices) != len(obj.data.vertices):
            raise ValueError("预览需要保持顶点顺序，请先关闭细分、实体化等拓扑修改器")
        self.mesh = bpy.data.meshes.new_from_object(src, depsgraph=graph, preserve_all_data_layers=True)
        self.preview = bpy.data.objects.new(obj.name+" · 接触预览", self.mesh)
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
        reset = self.last is None or frame <= self.last or frame-self.last > 4
        source = self.source.evaluated_get(graph)
        xyz = _coords(source.data)
        if len(xyz) != len(self.mesh.vertices):
            raise ValueError("预览期间网格拓扑发生变化")
        linear, center = _world(source, self.unit)
        inverse = np.linalg.inv(linear)
        base = self.rest[0] if self.reference else xyz
        collider, triangles = _surface(self.collider, graph, self.unit)
        if reset:
            self.solvers = []
            normals = self.rest[1] if self.reference else _coords(source.data, 'normal')
        contacts = 0
        for k, ids in enumerate(self.islands):
            points = base[ids] @ linear.T + center
            if reset:
                rigidity = self.rigidity[ids] if self.rigidity is not None else None
                self.solvers.append(tissue.LivePatch(points, self.weight[ids], normals[ids] @ inverse,
                                                      rigidity=rigidity, **self.params))
            solver = self.solvers[k]
            if self.reference:
                xyz[ids] += (base[ids]-xyz[ids])*self.weight[ids, None]
            if not reset:
                for i in range(frame-self.last):
                    delta = solver.step(points, collider, triangles, margin=self.margin,
                                        pressure=self.pressure)
                xyz[ids] += delta @ inverse.T
                contacts += solver.contacts
        if not np.isfinite(xyz).all():
            raise ValueError("形变出现无效坐标")
        self.preview.matrix_world = source.matrix_world
        self.mesh.vertices.foreach_set('co', xyz.ravel())
        self.mesh.update()
        self.last, self.contacts = frame, contacts
        self.ms = (perf_counter()-begin)*1000.

    def close(self):
        try:
            if self.source and self.source.name in self.layer.objects:
                self.source.hide_set(False, view_layer=self.layer)
                if self.was_selected:
                    self.source.select_set(True, view_layer=self.layer)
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


def status():
    if _session:
        return f"接触 {_session.contacts} 点 · {_session.ms:.1f} ms"
    return ""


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


class FLUXSIM_OT_LiveStart(bpy.types.Operator):
    bl_idname = "fluxsim.live_start"
    bl_label = "开始实时接触"
    bl_description = "播放时间线，逐帧计算接触力与回弹。仅视口预览，保存、撤销或切换工程时自动结束"

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return bool(not _session and context.mode == 'OBJECT' and obj and obj.type == 'MESH'
                    and obj.fluxsim_skin.enabled)

    def execute(self, context):
        global _session, _last_error
        preview = None
        try:
            preview = Preview(context, context.active_object)
            preview.prepare(context)
        except Exception as exc:
            if preview:
                preview.close()
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        _session = preview
        for name, func in HANDLERS:
            getattr(bpy.app.handlers, name).append(func)
        _last_error = ""
        return {'FINISHED'}


class FLUXSIM_OT_LiveStop(bpy.types.Operator):
    bl_idname = "fluxsim.live_stop"
    bl_label = "停止实时接触"

    @classmethod
    def poll(cls, context):
        return _session is not None

    def execute(self, context):
        stop()
        return {'FINISHED'}


def draw_status(layout):
    if _session:
        layout.label(text=status(), icon='TIME')
        layout.operator("fluxsim.live_stop", icon='PAUSE')
        return True
    if _last_error:
        layout.label(text=_last_error[:90], icon='ERROR')
    return False


HANDLERS = (('frame_change_post', frame_changed), ('save_pre', stop), ('load_pre', stop),
            ('undo_pre', stop), ('redo_pre', stop))
CLASSES = (FLUXSIM_OT_LiveStart, FLUXSIM_OT_LiveStop)
