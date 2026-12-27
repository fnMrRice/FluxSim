"""Soft Body-style cache controls for FluxSim's RAM and PC2 playback."""
import bpy
from bpy.props import BoolProperty, CollectionProperty, IntProperty, StringProperty


_pending = None


def cancel_pending():
    global _pending
    _pending = None
    if bpy.app.timers.is_registered(_start_preview):
        bpy.app.timers.unregister(_start_preview)


def _start_preview():
    global _pending
    uid, _pending = _pending, None
    obj = bpy.context.active_object
    if (obj and obj.session_uid == uid and hasattr(obj, "fluxsim_skin")
            and obj.fluxsim_skin.use_realtime and bpy.ops.fluxsim.live_start.poll()):
        bpy.ops.fluxsim.live_start()


def _realtime(s, value):
    global _pending
    if value == (s.playback_mode == 'LIVE'):
        return
    cancel_pending()
    if not value:
        s.playback_mode = 'DISK' if s.use_disk_cache else 'MEMORY'
        return
    s["_disk"] = s.playback_mode == 'DISK'
    s.playback_mode = 'LIVE'
    # Creating the viewport mesh inside the RNA property setter is unsafe.
    if not bpy.app.background:
        _pending = s.id_data.session_uid
        bpy.app.timers.register(_start_preview, first_interval=0.)


def _disk(s):
    return bool(s.get("_disk", False)) if s.use_realtime else s.playback_mode == 'DISK'


def _set_disk(s, value):
    s["_disk"] = value
    if not s.use_realtime:
        s.playback_mode = 'DISK' if value else 'MEMORY'


def _set_frame(s, prop, value):
    if s.scene_range:
        scene = bpy.context.scene
        s.frame_start, s.frame_end = scene.frame_start, scene.frame_end
        s.scene_range = False
    setattr(s, prop, value)


def _frame(prop):
    return IntProperty(min=-1048574, max=1048574, options=set(),
                       get=lambda s: getattr(bpy.context.scene if s.scene_range else s, prop),
                       set=lambda s, value: _set_frame(s, prop, value))


class FLUXSIM_PG_CacheSlot(bpy.types.PropertyGroup):
    name: StringProperty(name="缓存", default="缓存", options=set())
    filepath: StringProperty(subtype='FILE_PATH', options=set())
    info: StringProperty(options=set())


def ensure_slots(s):
    if not s.cache_slots:
        s.cache_slots.add().name = s.cache_name or "缓存"


_SLOT_FIELDS = ('scene_range', 'frame_start', 'frame_end', 'frame_step',
                'use_library_path', 'memory_limit', 'directory')


def _index(s):
    return min(int(s.get("_slot", 0)), max(0, len(s.cache_slots)-1))


def _switch(s, value):
    """Keep a single active modifier; inactive slots retain only file references."""
    from . import live, skin, tissue_cache
    if (not 0 <= value < len(s.cache_slots) or value == _index(s)
            or s.use_realtime or live.status()):
        return
    obj = s.id_data
    old, new = s.cache_slots[_index(s)], s.cache_slots[value]
    md = tissue_cache.cache_modifier(obj)
    old.filepath = md.filepath if md else ""
    old.info = s.stats
    old["disk"] = s.use_disk_cache
    for field in _SLOT_FIELDS:
        old[field] = getattr(s, field)
    if new.filepath:
        path, start, _ = tissue_cache.load_header(new.filepath, len(obj.data.vertices))
        tissue_cache.attach(obj, path, start, new.info)
    elif md:
        skin.unlink(obj)
    for field in _SLOT_FIELDS:
        if field in new:
            setattr(s, field, new[field])
    s.cache_name = new.name
    s["_slot"] = value
    s.use_disk_cache = bool(new.get("disk", s.use_disk_cache))


def _set_index(s, value):
    try:
        _switch(s, value)
        s["_cache_error"] = ""
    except (ValueError, OSError, RuntimeError) as exc:
        s["_cache_error"] = str(exc)


PROPERTIES = {
    "use_realtime": BoolProperty(name="启用实时解算", options=set(),
                                 get=lambda s: s.playback_mode == 'LIVE', set=_realtime),
    "use_disk_cache": BoolProperty(name="磁盘缓存", options=set(), get=_disk, set=_set_disk),
    "use_library_path": BoolProperty(name="使用库路径", options=set(),
                                     description="相对路径使用链接库所在的目录"),
    "frame_step": IntProperty(name="缓存步长", min=1, max=20, default=1, options=set()),
    "cache_start": _frame("frame_start"),
    "cache_end": _frame("frame_end"),
    "cache_slots": CollectionProperty(type=FLUXSIM_PG_CacheSlot),
    "cache_index": IntProperty(min=0, get=_index, set=_set_index, options=set()),
}


class CacheOperator:
    @classmethod
    def poll(cls, context):
        from . import live
        obj = context.active_object
        return bool(obj and obj.type == 'MESH' and obj.is_editable and context.mode == 'OBJECT'
                    and obj.fluxsim_skin.enabled and not obj.fluxsim_skin.use_realtime
                    and not live.status() and not bpy.app.is_job_running('RENDER'))


class FLUXSIM_OT_CacheAdd(CacheOperator, bpy.types.Operator):
    bl_idname = "fluxsim.cache_add"
    bl_label = "添加缓存"
    bl_options = {'UNDO'}

    def execute(self, context):
        s = context.active_object.fluxsim_skin
        ensure_slots(s)
        number = len(s.cache_slots)+1
        while f"缓存 {number}" in s.cache_slots:
            number += 1
        s.cache_slots.add().name = f"缓存 {number}"
        s.cache_index = len(s.cache_slots)-1
        return {'FINISHED'}


class FLUXSIM_OT_CacheRemove(CacheOperator, bpy.types.Operator):
    bl_idname = "fluxsim.cache_remove"
    bl_label = "移除缓存"
    bl_description = "移除当前缓存槽，保留磁盘文件"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        return super().poll(context) and len(context.active_object.fluxsim_skin.cache_slots) > 1

    def execute(self, context):
        s = context.active_object.fluxsim_skin
        index = s.cache_index
        s.cache_index = index-1 if index else 1
        if s.cache_index == index:
            self.report({'WARNING'}, s.get("_cache_error") or "请先选择可用的缓存")
            return {'CANCELLED'}
        s.cache_slots.remove(index)
        s["_slot"] = max(0, index-1)
        return {'FINISHED'}


class FLUXSIM_OT_CacheCalculate(CacheOperator, bpy.types.Operator):
    bl_idname = "fluxsim.cache_calculate"
    bl_label = "计算至帧"
    bl_description = "从模拟起始帧算到当前帧，可将结果转存为 PC2"

    def execute(self, context):
        from . import tissue_cache
        s = context.active_object.fluxsim_skin
        start, end = tissue_cache.frame_range(context.scene, s)
        end = min(context.scene.frame_current, end)
        if end <= start:
            self.report({'WARNING'}, "请移到模拟起始帧之后")
            return {'CANCELLED'}
        previous = s.scene_range, s.frame_start, s.frame_end
        try:
            s.scene_range, s.frame_start, s.frame_end = False, start, end
            return bpy.ops.fluxsim.memory_start()
        finally:
            s.scene_range, s.frame_start, s.frame_end = previous


def draw_cache(layout, context, obj, s, session=None):
    from . import live, tissue_cache
    header, body = layout.panel("fluxsim_tissue_cache", default_closed=False)
    header.label(text="缓存")
    if not body:
        if session:
            header.operator("fluxsim.live_stop", text="", icon='PAUSE')
        return
    body.use_property_split = True
    body.use_property_decorate = False
    body.prop(s, "use_realtime")
    if s.use_realtime:
        if session:
            body.label(text=live.status(), icon='TIME')
            for line in session.sim.diagnostics():
                body.label(text=line)
        else:
            body.operator("fluxsim.live_start", icon='PLAY')

    # Mirror point_cache_ui(SOFTBODY), but point the local actions at FluxSim.
    ui = body.column()
    ui.enabled = not s.use_realtime
    md = tissue_cache.cache_modifier(obj)
    memory = bool(session and not s.use_realtime)
    disk = bool(md and s.use_disk_cache)
    editable = not memory and not disk
    row = ui.row()
    row.enabled = not memory
    row.template_list("UI_UL_list", "fluxsim_caches", s, "cache_slots", s, "cache_index", rows=1)
    col = row.column(align=True)
    col.operator("fluxsim.cache_add", icon='ADD', text="")
    col.operator("fluxsim.cache_remove", icon='REMOVE', text="")
    if s.get("_cache_error"):
        ui.label(text=s["_cache_error"], icon='ERROR')
    col = ui.column(align=True)
    col.enabled = editable
    col.prop(s, "cache_start", text="模拟起始帧")
    col.prop(s, "cache_end", text="结束帧")
    col.prop(s, "frame_step")
    info = live.status() if memory else s.stats if disk else ""
    if info:
        col = ui.column(align=True)
        col.alignment = 'RIGHT'
        for line in info.splitlines():
            col.label(text=line)
        if memory:
            for line in session.info.splitlines()[1:]:
                col.label(text=line)
    if not bpy.data.is_saved:
        col = ui.column(align=True)
        col.alignment = 'RIGHT'
        col.label(text="保存文件后可用磁盘缓存")
    flow = ui.grid_flow(row_major=True, columns=0, even_columns=True, even_rows=False, align=True)
    flow.enabled = editable and bpy.data.is_saved
    col = flow.column(align=True)
    col.prop(s, "use_disk_cache")
    sub = col.column()
    sub.active = s.use_disk_cache
    sub.prop(s, "use_library_path")

    flow = ui.grid_flow(row_major=True, columns=0, even_columns=True, even_rows=False, align=False)
    col = flow.column()
    if memory:
        col.operator("fluxsim.live_stop", text="删除烘焙")
    elif disk:
        col.operator("fluxsim.fem_unlink", text="删除烘焙")
    else:
        op = "fluxsim.fem_bake" if s.use_disk_cache else "fluxsim.memory_start"
        col.operator(op, text="烘焙")
    sub = col.row()
    sub.enabled = editable
    sub.operator("fluxsim.cache_calculate", text="计算至帧")
    sub = col.column()
    sub.enabled = memory and (bpy.data.is_saved or not s.directory.startswith("//"))
    sub.operator("fluxsim.memory_to_disk", text="当前缓存转为烘焙")
    col = flow.column()
    col.enabled = not memory
    col.operator("fluxsim.tissue_all", text="烘焙全部物理").action = 'BAKE'
    col.operator("fluxsim.tissue_all", text="删除全部烘焙").action = 'FREE'
    col.operator("fluxsim.tissue_all", text="全部更新至当前帧").action = 'UPDATE'


CLASSES = (FLUXSIM_PG_CacheSlot, FLUXSIM_OT_CacheAdd, FLUXSIM_OT_CacheRemove,
           FLUXSIM_OT_CacheCalculate)
