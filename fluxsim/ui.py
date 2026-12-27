"""Shared FluxSim controls for the Physics properties and 3D View sidebar."""
import time
import traceback
import bpy
import bmesh
from bpy.props import StringProperty, EnumProperty, BoolProperty
from .settings import apply_preset, PRESETS, FEM_ALGORITHMS, IMPLICIT_ALGORITHMS
from . import bake_library, runtime
from .runtime import manager as live
from .demos import create_demo


def _solver_rows(layout, settings):
    col = layout.column(align=True)
    for field, label in (('algorithm', '实现算法：'), ('backend', '计算后端：')):
        row = col.split(factor=.36, align=True)
        row.label(text=label)
        row.prop(settings, field, text='')


def driver(ctx):
    if live.current:
        return live.current.source
    obj = ctx.active_object
    if obj and obj.type == 'MESH' and not obj.get('_flux_preview'):
        return obj
    return None


def sources(context, multi):
    obj = context.active_object
    if not obj or obj.type != 'MESH':
        raise ValueError("请先选择一个网格")
    result = [obj]
    if multi:
        result.extend(o for o in context.selected_objects if o != obj and o.type == 'MESH')
    if any(o.get('_flux_baked_from') for o in result):
        raise ValueError("请先返回原件，再选择要解算的网格")
    return result


def fail(op, exc):
    traceback.print_exc()
    op.report({'ERROR'}, (str(exc) or type(exc).__name__)[:220])
    return {'CANCELLED'}


class FLUXSIM_OT_Start(bpy.types.Operator):
    bl_idname = 'fluxsim.start'
    bl_label = '开始实时预览'
    bl_description = '创建独立预览网格，暂时隐藏源物体；停止时自动还原'
    multi: BoolProperty(default=False)

    def execute(self, context):
        try:
            live.start(context, sources(context, self.multi))
            runtime.redraw()
        except Exception as exc:
            return fail(self, exc)
        return {'FINISHED'}


class FLUXSIM_OT_Control(bpy.types.Operator):
    bl_idname = 'fluxsim.control'
    bl_label = '预览控制'
    action: StringProperty()

    @classmethod
    def poll(cls, context):
        return bool(live.bodies)

    def execute(self, context):
        try:
            a = self.action
            if a == 'STOP':
                live.stop()
            elif a == 'PAUSE':
                live.paused = not live.paused
                live.last = time.perf_counter()
            elif a in {'STEP', 'RESET'}:
                if a == 'STEP':
                    live.paused = True
                p = context.scene.fluxsim_play
                live.step(context, p.speed / p.fps, reset=(a == 'RESET'))
            elif a == 'PUSH':
                body = live.current
                body.solver.kick(body.source.fluxsim.impulse)
                if live.paused or context.scene.fluxsim_play.sync:
                    p = context.scene.fluxsim_play
                    live.step(context, p.speed / p.fps)
            elif a in {'PREV', 'NEXT'}:
                live.index = (live.index + (1 if a == 'NEXT' else -1)) % len(live.bodies)
            runtime.redraw()
        except Exception as exc:
            live.stop()
            return fail(self, exc)
        return {'FINISHED'}


class FLUXSIM_OT_Preset(bpy.types.Operator):
    bl_idname = 'fluxsim.preset'
    bl_label = '应用材质预设'
    bl_description = '调整材质、跟随和重力，不改变后端、顶点组或碰撞体'
    preset: StringProperty()

    def execute(self, context):
        apply_preset(driver(context).fluxsim, self.preset)
        return {'FINISHED'}


class FLUXSIM_OT_Assign(bpy.types.Operator):
    bl_idname = 'fluxsim.assign'
    bl_label = '赋权给选中顶点'
    bl_description = '写入指定组。未指定组则新建；新建软硬组的其他顶点为 0.5'
    bl_options = {'UNDO'}
    target: EnumProperty(items=[('PIN', '固定', ''), ('HARD', '软硬', '')])

    @classmethod
    def poll(cls, context):
        return not live.bodies and context.mode == 'EDIT_MESH' and context.active_object is not None

    def execute(self, context):
        obj = context.active_object
        s = obj.fluxsim
        hard = self.target == 'HARD'
        prop = 'hardness_group' if hard else 'pin_group'
        bm = bmesh.from_edit_mesh(obj.data)
        if not any(v.select for v in bm.verts):
            self.report({'WARNING'}, "请先选中顶点")
            return {'CANCELLED'}
        g = obj.vertex_groups.get(getattr(s, prop))
        if g and g.lock_weight:
            self.report({'ERROR'}, "顶点组已锁定")
            return {'CANCELLED'}
        new = not g
        if new:
            g = obj.vertex_groups.new(name="Flux · 软硬" if hard else "Flux · 固定")
            setattr(s, prop, g.name)
        layer = bm.verts.layers.deform.verify()
        for v in bm.verts:
            if v.select:
                v[layer][g.index] = s.paint_weight
            elif hard and new:
                v[layer][g.index] = .5
        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        obj.vertex_groups.active_index = g.index
        self.report({'INFO'}, f"{g.name} ← {s.paint_weight:.2f}")
        return {'FINISHED'}


class FLUXSIM_OT_Mark(bpy.types.Operator):
    bl_idname = 'fluxsim.mark'
    bl_label = '设置可撕边'
    bl_description = '修改所选边的可撕标记，不更改 UV 接缝'
    bl_options = {'UNDO'}
    clear: BoolProperty(default=False)

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH' and not live.bodies

    def execute(self, context):
        obj = context.active_object
        bm = bmesh.from_edit_mesh(obj.data)
        if not any(e.select and not e.hide and (self.clear or e.is_manifold) for e in bm.edges):
            self.report({'WARNING'}, "请选中一条连续的网格内部边线")
            return {'CANCELLED'}
        layers = bm.edges.layers.bool
        layer = layers.get('flux_tear') or layers.new('flux_tear')
        marked = [e for e in bm.edges if e.select and not e.hide and (self.clear or e.is_manifold)]
        for edge in marked:
            edge[layer] = not self.clear
        obj.fluxsim.tear_scope = 'MARKED' if any(e[layer] for e in bm.edges) else 'OFF'
        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        self.report({'INFO'}, f"已更新 {len(marked)} 条边")
        return {'FINISHED'}


class FLUXSIM_OT_Demo(bpy.types.Operator):
    bl_idname = 'fluxsim.demo'
    bl_label = '新建示例'
    bl_options = {'UNDO'}
    kind: EnumProperty(items=[('CLOTH','落布',''), ('FOLLOW','裙摆',''), ('SKIN','软垫',''),
                              ('PAIR','互撞','布料落向动态 FEM 软垫'),
                              ('TEAR','撕裂','拉开布料，观察缝线逐步断开')])

    @classmethod
    def poll(cls, context):
        return not live.bodies and context.mode == 'OBJECT'

    def execute(self, context):
        try:
            if self.kind == 'PAIR':
                from .interaction_demo import create_interaction
                create_interaction(context)
            elif self.kind == 'TEAR':
                from .tear_demo import create_demo as create_tear
                create_tear(context)
            else:
                create_demo(context, self.kind)
            if context.area and context.area.type == 'VIEW_3D':
                region = next(r for r in context.area.regions if r.type == 'WINDOW')
                with context.temp_override(region=region):
                    if bpy.ops.view3d.view_selected.poll():
                        bpy.ops.view3d.view_selected()
            label = "点「全部所选」，按空格播放" if self.kind == 'PAIR' else "点击「开始预览」"
            if self.kind in {'SKIN', 'FOLLOW', 'TEAR'}:
                label += "，再按空格播放动画"
            self.report({'INFO'}, label)
        except Exception as exc:
            return fail(self, exc)
        return {'FINISHED'}


class FLUXSIM_OT_Bake(bpy.types.Operator):
    bl_idname = 'fluxsim.bake'
    bl_label = '烘焙到新副本'
    bl_description = '从所选区间首帧重算，输出绝对形态键；暂时隐藏源物体的视图显示'
    bl_options = {'UNDO'}
    multi: BoolProperty(default=False)

    @classmethod
    def poll(cls, context):
        return not live.bodies and context.mode == 'OBJECT' and driver(context) is not None

    def execute(self, context):
        try:
            selected = sources(context, self.multi)
            p = context.scene.fluxsim_play
            if p.external_bake:
                bake_library.directory()
            outputs = runtime.bake(context, selected)
            for src, baked in zip(selected, outputs):
                src.hide_set(True)
                baked.select_set(True)
            context.view_layer.objects.active = outputs[0]
            if p.external_bake:
                try:
                    bake_library.externalize(context, outputs, p.compact_skin)
                except Exception as exc:
                    traceback.print_exc()
                    self.report({'WARNING'}, f"已保留本地副本，写入动作库失败：{exc}")
                    return {'FINISHED'}
            self.report({'INFO'}, "副本已生成；默认仍渲染原件，可在面板中切换")
        except Exception as exc:
            return fail(self, exc)
        return {'FINISHED'}


class FLUXSIM_OT_Externalize(bpy.types.Operator):
    bl_idname = 'fluxsim.externalize'
    bl_label = '将所选烘焙移到动作库'
    bl_description = '将所选本地烘焙写入新的外部库；保存主工程后生效。撤销不会删除库文件'
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        return not live.bodies and context.mode == 'OBJECT'

    def execute(self, context):
        objects = [o for o in context.selected_objects if o.type == 'MESH'
                   and o.get('_flux_baked_from') and not bake_library.cache(o).data.library]
        if not objects:
            self.report({'WARNING'}, "请选择本地烘焙副本")
            return {'CANCELLED'}
        if not bpy.data.filepath:
            self.report({'WARNING'}, "请先保存工程，再写入外部动作库")
            return {'CANCELLED'}
        try:
            path = bake_library.externalize(context, objects, context.scene.fluxsim_play.compact_skin)
        except Exception as exc:
            return fail(self, exc)
        self.report({'INFO'}, f"已外链 {len(objects)} 个副本：{path.name}，请保存主工程")
        return {'FINISHED'}


class FLUXSIM_OT_Baked(bpy.types.Operator):
    bl_idname = 'fluxsim.baked'
    bl_label = '切换烘焙显示'
    bl_options = {'UNDO'}
    render: BoolProperty()

    def execute(self, context):
        obj = context.active_object
        src = obj.get('_flux_baked_from')
        if not src or context.view_layer.objects.get(src.name) != src:
            return {'CANCELLED'}
        if self.render:
            obj.hide_render = not obj.hide_render
            src.hide_render = not obj.hide_render
        else:
            obj.hide_set(True)
            src.hide_set(False)
            src.select_set(True)
            context.view_layer.objects.active = src
        return {'FINISHED'}


def section(layout, ident, title, closed=True):
    head, body = layout.panel("FLUXSIM_PT_" + ident, default_closed=closed)
    head.label(text=title)
    return body


def button(row, action, text, icon='NONE'):
    row.operator("fluxsim.control", text=text, icon=icon).action = action


class _FluxSimControls:
    bl_label = "FluxSim  ·  实时物理"
    show_examples = False

    def draw(self, context):
        ui = self.layout
        ui.use_property_decorate = False
        obj = driver(context)
        p = context.scene.fluxsim_play
        if not live.bodies and live.message:
            box = ui.box()
            box.alert = True
            for i in range(0, min(100, len(live.message)), 22):
                box.label(text=live.message[i:i+22])
        if self.show_examples and not live.bodies:
            row = ui.row(align=True)
            row.enabled = context.mode == 'OBJECT'
            for k, label in (('CLOTH', '落布'), ('FOLLOW', '裙摆'), ('SKIN', '软垫')):
                row.operator("fluxsim.demo", text=label, icon='ADD').kind = k
            r = ui.row(align=True)
            r.operator("fluxsim.demo", text="布料 × FEM", icon='ADD').kind = 'PAIR'
            r.operator("fluxsim.demo", text="撕裂", icon='ADD').kind = 'TEAR'
        if not obj:
            ui.label(text="选择网格，或创建上方示例" if self.show_examples else "选择网格", icon='INFO')
            return
        s = obj.fluxsim
        if not live.bodies and obj.get('_flux_baked_from'):
            ui.label(text=obj.name, icon='SHAPEKEY_DATA')
            ui.label(text="渲染：原件" if obj.hide_render else "渲染：烘焙副本")
            ui.operator("fluxsim.baked", text="切换渲染对象").render = True
            ui.operator("fluxsim.baked", text="返回原件").render = False
            cache = bake_library.cache(obj)
            if cache.data.library:
                ui.label(text=cache.data.library.filepath, icon='LINKED')
                if cache != obj:
                    ui.label(text=f"缓存点数：{len(cache.data.vertices)} / {len(obj.data.vertices)}")
            else:
                ui.prop(context.scene.fluxsim_play, 'compact_skin')
                ui.operator("fluxsim.externalize", icon='FILE_FOLDER')
            return
        if live.current:
            b = live.current
            r = ui.row(align=True)
            if len(live.bodies) > 1:
                button(r, 'PREV', '', 'TRIA_LEFT')
                r.label(text=f"{live.index+1}/{len(live.bodies)}  {obj.name}")
                button(r, 'NEXT', '', 'TRIA_RIGHT')
            else:
                r.label(text=obj.name, icon='MESH_DATA')
            box = ui.box()
            rate = "已暂停" if live.paused else f"{live.fps:.0f} Hz"
            box.label(text=f"{len(b.solver.x):,} 点   ·   {live.simulation.ms:.2f} ms   ·   {rate}")
            if b.solver.backend:
                box.label(text=b.solver.backend.name, icon='CHECKMARK')
            if b.solver.volume:
                v = b.solver.volume
                box.label(text=f"{v.kernel.name}  ·  {len(v.grid.tets):,} 四面体", icon='CHECKMARK')
            if b.solver.seam:
                seam = b.solver.seam
                box.label(text=f"已断 {seam.count} / {len(seam.sources)}   ·   拉伸 {seam.peak:.1%}")
            if live.simulation.device:
                box.label(text="接触 · " + live.simulation.device.upper())
            r = box.row(align=True)
            r.scale_y = 1.25
            button(r, 'PAUSE', '继续' if live.paused else '暂停', 'PLAY' if live.paused else 'PAUSE')
            button(r, 'STOP', '停止还原', 'CANCEL')
            r = box.row(align=True)
            button(r, 'STEP', '单步')
            button(r, 'RESET', '重置')
            button(r, 'PUSH', '轻推')
            if p.sync:
                box.label(text="按空格播放时间轴", icon='TIME')
        else:
            ui.label(text=obj.name, icon='MESH_DATA')
            if context.mode == 'OBJECT':
                r = ui.row(align=True)
                r.scale_y = 1.4
                r.operator("fluxsim.start", text='开始预览', icon='PLAY')
                if sum(o.type == 'MESH' for o in context.selected_objects) > 1:
                    r.operator("fluxsim.start", text='全部所选').multi = True
            elif context.mode == 'EDIT_MESH':
                box = ui.box()
                box.label(text="选中顶点 · 设权重", icon='GROUP_VERTEX')
                box.prop(s, 'paint_weight', slider=True)
                r = box.row(align=True)
                r.operator('fluxsim.assign', text="写入固定组").target = 'PIN'
                r.operator('fluxsim.assign', text="写入软硬组").target = 'HARD'
                if s.mode == 'CLOTH':
                    r = box.row(align=True)
                    r.operator('fluxsim.mark', text="标记可撕边")
                    r.operator('fluxsim.mark', text="清除所选标记").clear = True
            else:
                ui.label(text="预览需切回物体模式")
        modes = ui.row()
        modes.enabled = not (live.current and live.current.solver.seam)
        modes.prop(s, 'mode', expand=True)
        r = ui.row(align=True)
        for ident, preset in PRESETS.items():
            if preset[1] == s.mode:
                r.operator("fluxsim.preset", text=preset[0]).preset = ident
        _solver_rows(ui, s)
        if s.algorithm in IMPLICIT_ALGORITHMS:
            ui.label(text="此算法使用原生 CPU", icon='INFO')
        volume = s.algorithm in FEM_ALGORITHMS
        surface = s.algorithm != 'FEM'
        ui.prop(p, 'sync')
        ui.prop(s, 'self_collision')
        ui.prop(p, 'mutual')
        if p.mutual and not live.bodies:
            ui.label(text="多选模拟网格，点「全部所选」")
        if volume:
            box = section(ui, 'fem', '三维体积 FEM', False)
            if box:
                box.label(text="使用封闭网格", icon='MESH_DATA')
                for k in ('young', 'poisson', 'density', 'resolution', 'fem_iterations'):
                    box.prop(s, k)
        box = section(ui, 'material', '材质与回弹', not self.show_examples)
        if box:
            if surface:
                box.prop(s, 'stretch', slider=True)
                if s.algorithm != 'VERLET':
                    box.prop(s, 'shear', slider=True)
                    box.prop(s, 'bend', slider=True)
                    if s.algorithm == 'MASS_SPRING':
                        box.prop(s, 'axial_damping', slider=True)
                else:
                    box.label(text="轻量模式只约束网格边长")
            if s.mode == 'CLOTH':
                r = box.row()
                r.enabled = not live.bodies
                r.prop(s, 'tear_scope')
                if s.tear_scope != 'OFF':
                    box.prop(s, 'max_strain')
                    box.prop(s, 'tear_delay')
                    if s.tear_scope == 'MARKED' and not live.bodies:
                        box.label(text="编辑模式下选边，再标记可撕边")
            for k in ('follow_hz','damping','max_offset'):
                box.prop(s, k)
            if surface:
                box.prop(s, 'pose_rest', slider=True)
        box = section(ui, 'maps', '动画跟随与局部软硬', not self.show_examples)
        if box:
            box.prop_search(s, 'pin_group', obj, 'vertex_groups')
            if s.pin_group:
                box.prop(s, 'pin_strength', slider=True)
                box.prop(s, 'invert_pin')
            box.prop_search(s, 'hardness_group', obj, 'vertex_groups')
            if s.hardness_group:
                box.prop(s, 'soft_scale')
                box.prop(s, 'hard_scale')
            if not live.bodies:
                box.label(text="编辑模式选点赋值，或权重绘制")
            box.label(text="固定：1 跟随   ·   软硬：1 偏硬")
        box = section(ui, 'gravity', '重力与外力')
        if box:
            box.prop(s, 'use_scene_gravity')
            if not s.use_scene_gravity:
                box.prop(s, 'gravity')
            elif not context.scene.use_gravity:
                box.label(text="场景重力已关闭", icon='INFO')
            box.prop(s, 'gravity_scale')
            box.prop(s, 'wind')
            box.prop(s, 'impulse')
        box = section(ui, 'contact', '接触与碰撞')
        if box:
            box.prop(p, 'compute')
            if s.self_collision or p.mutual:
                box.prop(s, 'contact_radius')
                if p.mutual:
                    box.prop(s, 'contact_mass')
                box.prop(p, 'contact_iterations')
            box.prop(s, 'floor_enabled')
            if s.floor_enabled:
                box.prop(s, 'floor_z')
            box.prop(s, 'collider')
            if s.collider:
                box.prop(s, 'collision_mode')
            if s.floor_enabled or s.collider:
                box.prop(s, 'margin')
            if s.floor_enabled or s.collider or s.self_collision or p.mutual:
                box.prop(s, 'friction', slider=True)
        box = section(ui, 'quality', '精度与速度')
        if box:
            if surface and s.backend == 'CPU' and s.algorithm not in IMPLICIT_ALGORITHMS:
                box.prop(s, 'cpu_isa')
                from .cpu import select_isa
                actual = select_isa(s.cpu_isa)
                if s.cpu_isa not in ('AUTO', actual):
                    box.label(text="本机将使用 " + actual, icon='INFO')
            r = box.row(align=True)
            r.prop(s, 'substeps')
            if s.algorithm in IMPLICIT_ALGORITHMS:
                if s.algorithm == 'PD':
                    r.prop(s, 'pd_iterations')
                box.prop(s, 'cg_steps')
            elif surface:
                r.prop(s, 'verlet_iterations' if s.algorithm == 'VERLET' else 'iterations')
            if not p.sync:
                box.prop(p, 'fps')
            box.prop(p, 'speed')
        box = section(ui, 'bake', '烘焙 · 形态键副本')
        if box:
            if live.bodies:
                box.label(text="请先停止预览，再从首帧重算")
            r = box.row(align=True)
            r.prop(p, 'bake_start')
            r.prop(p, 'bake_end')
            box.prop(p, 'settle_frames')
            box.label(text="逐帧采样 · 首尾两个关键帧")
            box.prop(p, 'external_bake')
            if p.external_bake:
                box.prop(p, 'compact_skin')
                box.label(text=f"//{bake_library.FOLDER}/" if bpy.data.filepath else "请先保存工程",
                          icon='FILE_FOLDER')
            if not live.bodies and sum(o.type == 'MESH' for o in context.selected_objects) > 1:
                box.operator("fluxsim.bake", text="联合烘焙所选网格", icon='SHAPEKEY_DATA').multi = True
            box.operator("fluxsim.bake", text="仅烘焙当前网格")


class FLUXSIM_PT_Main(_FluxSimControls, bpy.types.Panel):
    bl_idname = "FLUXSIM_PT_main"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'FluxSim'
    show_examples = True


class FLUXSIM_PT_Physics(_FluxSimControls, bpy.types.Panel):
    bl_idname = "FLUXSIM_PT_physics"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = 'physics'

    @classmethod
    def poll(cls, context):
        if live.current:
            return context.scene == live.scene and context.view_layer == live.layer
        obj = context.object
        return bool(obj and obj.type == 'MESH' and not obj.get('_flux_preview'))

    def draw(self, context):
        # Blender can pin the Properties editor to a different object. Preview,
        # edit-mode commands and baking all operate on the active selection.
        if not live.current and context.object != context.view_layer.objects.active:
            self.layout.label(text="请取消固定，或将此网格设为活动物体", icon='PINNED')
            return
        super().draw(context)


CLASSES = (FLUXSIM_OT_Start, FLUXSIM_OT_Control, FLUXSIM_OT_Preset, FLUXSIM_OT_Assign, FLUXSIM_OT_Mark,
           FLUXSIM_OT_Demo, FLUXSIM_OT_Bake, FLUXSIM_OT_Externalize, FLUXSIM_OT_Baked,
           FLUXSIM_PT_Main, FLUXSIM_PT_Physics)
