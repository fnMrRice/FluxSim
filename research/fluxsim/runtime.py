"""Blender bridge: evaluate source -> project in world space -> write to a separate mesh."""
import time
import math
import traceback
import bpy
import numpy as np
from bpy.app.handlers import persistent
from .solver import Solver
from .settings import FEM_ALGORITHMS
from .topology import build_constraints
from .collisions import make_contact
from .bake_keys import animate


def coords(obj):
    v = obj.data.vertices
    local = np.empty((len(v), 3), dtype=np.float32)
    v.foreach_get("co", local.ravel())
    M = np.asarray(obj.matrix_world, dtype=np.float32)
    world = local @ M[:3, :3].T + M[:3, 3]
    if not np.isfinite(world).all():
        raise ValueError("请检查输入网格：坐标非有限值")
    return world


def indices(collection, prop, width):
    a = np.empty((len(collection), width), dtype=np.int32)
    if len(collection):
        collection.foreach_get(prop, a.ravel())
    return a


def face_data(mesh):
    counts = indices(mesh.polygons, 'loop_total', 1).ravel()
    start = indices(mesh.polygons, 'loop_start', 1).ravel()[counts == 4]
    loops = indices(mesh.loops, 'vertex_index', 1).ravel()
    quads = loops[start[:, None] + np.arange(4)]
    return quads, loops, counts


def topology(mesh, edges, tris):
    return build_constraints(len(mesh.vertices), edges, tris, face_data(mesh)[0])


def weights(obj, name, default):
    verts = obj.data.vertices
    if not name:
        return np.full(len(verts), default, np.float32)
    group = obj.vertex_groups.get(name)
    if group is None:
        raise ValueError("找不到顶点组：" + name)
    idx = group.index
    return np.fromiter((next((g.weight for g in v.groups if g.group == idx), 0.)
                        for v in verts), dtype=np.float32, count=len(verts))


def write(mesh, x):
    mesh.vertices.foreach_set('co', x.ravel())
    mesh.update()


def remove_copy(obj):
    if obj is None:
        return
    try:
        mesh = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if mesh is not None and mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    except ReferenceError:
        pass


def clone(ctx, src, suffix):
    dg = ctx.evaluated_depsgraph_get()
    evaluated = src.evaluated_get(dg)
    mesh = bpy.data.meshes.new_from_object(evaluated, depsgraph=dg, preserve_all_data_layers=True)
    mesh.name = src.data.name + suffix
    obj = bpy.data.objects.new(src.name + suffix, mesh)
    try:
        obj.color = src.color
        obj.hide_render = True
        ctx.scene.collection.objects.link(obj)
        # Match object-level material overrides without altering the source's slots.
        for a, b in zip(src.material_slots, obj.material_slots):
            if a.link == 'OBJECT':
                b.link, b.material = 'OBJECT', a.material
        if ctx.space_data and ctx.space_data.type == 'VIEW_3D' and ctx.space_data.local_view:
            obj.local_view_set(ctx.space_data, True)
        return obj
    except Exception:
        remove_copy(obj)
        raise


class Body:
    def __init__(self, source, dg):
        self.source = source
        obj = source.evaluated_get(dg)
        mesh = obj.data
        if not mesh.vertices or not mesh.edges:
            raise ValueError("网格需要有顶点和边")
        if len(mesh.vertices) > 250000:
            raise ValueError("求值后超过 25 万顶点，请先关闭细分或使用低模代理")
        self.original_edges = indices(mesh.edges, 'vertices', 2)
        self.counts = (len(mesh.vertices), len(mesh.edges), len(mesh.polygons), len(mesh.loops))
        initial = coords(obj)
        self.edges = self.original_edges
        self.triangles = indices(mesh.loop_triangles, 'vertices', 3)
        self.solver = Solver(initial, topology(mesh, self.edges, self.triangles))
        s = source.fluxsim
        self.scope = s.tear_scope if s.mode == 'CLOTH' else 'OFF'
        if self.scope != 'OFF':
            from .tear_mesh import split
            from .tearing import Seam
            temp = bpy.data.meshes.new_from_object(obj, depsgraph=dg, preserve_all_data_layers=True)
            try:
                auto = self.scope == 'ALL'
                mapping = split(temp, all_internal=auto)
                quads, loops, counts = face_data(temp)
                self.display_topology = (indices(temp.edges, 'vertices', 2),
                                         indices(temp.loop_triangles, 'vertices', 3), quads)
                self.solver.seam = Seam(mapping, initial, loops, counts, auto)
                self.strength_key = None
                self.solver.seam.bind(self.solver)
            finally:
                bpy.data.meshes.remove(temp)
        self.groups = None
        self.prepare(obj)
        self.preview = None

    def prepare(self, obj):
        s = self.source.fluxsim
        if (s.tear_scope if s.mode == 'CLOTH' else 'OFF') != self.scope:
            raise ValueError("撕裂设置已变化，请重新开始预览")
        if self.solver.seam:
            strength_key = (s.strength_group, s.strength_scale)
            if strength_key != self.strength_key:
                factor = weights(obj, s.strength_group, 0.)
                self.solver.seam.set_strength(1. + factor * (s.strength_scale - 1.))
                self.strength_key = strength_key
        key = (s.pin_group, s.pin_strength, s.invert_pin, s.hardness_group)
        if key != self.groups:
            pin = weights(obj, s.pin_group, 0.)
            if s.pin_group and s.invert_pin:
                pin = 1. - pin
            hardness = weights(obj, s.hardness_group, .5)
            if self.solver.seam:
                origin = self.solver.seam.origin
                pin, hardness = pin[origin], hardness[origin]
            self.solver.set_weights(pin * s.pin_strength, hardness)
            self.groups = key
        self.solver.configure(s)
        solver = self.solver
        if s.algorithm in FEM_ALGORITHMS:
            from .volume import Volume
            device = compute_device(s.backend)
            if solver.volume is None or solver.volume.resolution != s.resolution:
                solver.volume = Volume(solver.initial, self.triangles, s.resolution, solver, device)
            else:
                solver.volume.configure(solver, device)
        else:
            solver.volume = None

    @property
    def display_size(self):
        seam = self.solver.seam
        return len(seam.mapping) if seam else len(self.solver.x)

    def display_coords(self):
        seam = self.solver.seam
        return self.solver.x[seam.ids] if seam else self.solver.x

    def update_fracture(self, reset):
        seam = self.solver.seam
        if not seam:
            return
        parents = seam.commit(reset)
        if parents is not None:
            self.edges, self.triangles, quads = (seam.ids[a] for a in self.display_topology)
            constraints = build_constraints(len(parents), self.edges, self.triangles, quads)
            self.solver.remesh(parents, constraints, self.source.fluxsim)

    def initialize_copy(self, obj):
        seam = self.solver.seam
        if seam:
            from .tear_mesh import split
            if not np.array_equal(split(obj.data, all_internal=seam.automatic), seam.mapping):
                raise ValueError("撕裂拓扑与求解网格不匹配")
        write(obj.data, self.display_coords())

    def attach(self, ctx):
        self.layer = ctx.view_layer
        self.was_selected = self.source.select_get(view_layer=self.layer)
        self.was_active = self.layer.objects.active == self.source
        self.preview = clone(ctx, self.source, " · Flux 预览")
        self.preview['_flux_preview'] = True
        self.preview['_flux_driver'] = self.source
        self.preview.hide_select = True
        self.initialize_copy(self.preview)
        self.source.hide_set(True, view_layer=self.layer)

    def detach(self):
        remove_copy(self.preview)
        self.preview = None
        try:
            src = self.source
            if self.layer.objects.get(src.name) == src:
                src.hide_set(False, view_layer=self.layer)
                if self.was_selected:
                    src.select_set(True, view_layer=self.layer)
                if self.was_active:
                    self.layer.objects.active = src
        except (ReferenceError, RuntimeError, AttributeError):
            pass

    def begin(self, scene, dg, dt, steps, reset):
        src = self.source
        if src.mode != 'OBJECT':
            raise ValueError("请先结束模拟再编辑网格")
        obj = src.evaluated_get(dg)
        mesh = obj.data
        if (self.counts != (len(mesh.vertices), len(mesh.edges), len(mesh.polygons), len(mesh.loops))
                or not np.array_equal(self.original_edges, indices(mesh.edges, 'vertices', 2))):
            raise ValueError(src.name + " 拓扑已变化，请确保顶点及边顺序固定")
        s = src.fluxsim
        self.prepare(obj)
        goal = coords(obj)
        if self.solver.seam:
            goal = goal[self.solver.seam.origin]
        if reset:
            self.solver.reset(goal)
            return None
        gravity = ((scene.gravity if scene.use_gravity else (0., 0., 0.))
                   if s.use_scene_gravity else s.gravity)
        acc = np.asarray(gravity, np.float32) * s.gravity_scale + np.asarray(s.wind, np.float32)
        if s.collider == src or (s.collider and s.collider.get('_flux_preview')):
            raise ValueError("请选其他物体作为碰撞体")
        self.contact = make_contact(s, dg) if s.collider or s.floor_enabled else None
        return self.solver.integrate(s, goal, dt, acc, self.contact, steps)

    def finish(self):
        if self.preview is not None:
            if not self.preview.get('_flux_preview') or self.preview.mode != 'OBJECT':
                raise ValueError("预览副本状态已改变")
            write(self.preview.data, self.display_coords())


def compute_device(backend):
    from . import compute
    if backend.startswith('WARP_'):
        return 'warp:cuda:0' if backend == 'WARP_CUDA' else 'warp:cpu'
    if backend == 'CUDA':
        compute.driver()
        return 'cuda:0'
    if backend == 'AUTO':
        return 'cuda:0' if compute.available() else 'cpu'
    if backend == 'CPU':
        return 'cpu'
    raise ValueError("请选择可用于体积或碰撞的后端")


class Simulation:
    """Advance all coupled objects to the same time before resolving mutual contacts."""
    def __init__(self):
        self.contacts = self.key = None
        self.device = ''
        self.ms = 0.

    def advance(self, bodies, scene, dg, dt, reset=False):
        start = time.perf_counter()
        p = scene.fluxsim_play
        configs = [b.source.fluxsim for b in bodies]
        mutual = len(bodies) > 1 and p.mutual
        enabled = mutual or any(s.self_collision for s in configs)
        minimum = max(1, math.ceil(dt * 60. - 1e-6))
        counts = [max(minimum, s.substeps) for s in configs]
        if enabled:
            counts = [max(counts)] * len(bodies)
            self.device = compute_device(p.compute)
            key = (self.device, tuple((id(b), b.solver.seam.version if b.solver.seam else 0)
                                      for b in bodies))
            if self.key != key:
                if self.device.startswith('warp:'):
                    from .surface_contacts import SurfaceContacts
                else:
                    from .native_contacts import SurfaceContacts
                edges = [b.edges for b in bodies]
                self.contacts = SurfaceContacts([b.triangles for b in bodies], edges,
                                                self.device.removeprefix('warp:'))
                self.key = key
        else:
            self.device = ''
            self.contacts = self.key = None
        streams = [b.begin(scene, dg, dt, steps, reset) for b, steps in zip(bodies, counts)]
        if not reset and enabled:
            xs = [b.solver.x for b in bodies]
            weights = [b.solver.mobility / s.contact_mass for b, s in zip(bodies, configs)]
            args = (weights, [s.self_collision for s in configs], [mutual] * len(bodies),
                    [s.contact_radius for s in configs], [s.friction for s in configs],
                    p.contact_iterations)
            for _ in range(counts[0]):
                old = [next(stream) for stream in streams]
                self.contacts.project(xs, old, *args)
                for b, prev, s in zip(bodies, old, configs):
                    if b.contact is not None:
                        b.contact.project(b.solver.x, prev, b.solver.free, s.friction)
            # Resume the final yield to reconstruct the last velocities and target pose.
            for stream in streams:
                if next(stream, None) is not None:
                    raise RuntimeError("子步同步错误")
        elif not reset:
            for stream in streams:
                for _ in stream:
                    pass
        for b in bodies:
            b.update_fracture(reset)
            b.finish()
        elapsed = (time.perf_counter() - start) * 1000.
        self.ms = self.ms * .85 + elapsed * .15 if self.ms else elapsed


class Manager:
    def __init__(self):
        self.bodies = []
        self.paused = False
        self.index = 0
        self.message = ''
        self.fps = 0.

    def start(self, ctx, sources):
        if self.bodies:
            raise ValueError("已有活动预览")
        if not sources or ctx.mode != 'OBJECT':
            raise ValueError("请在物体模式下选择网格")
        self.scene, self.layer = ctx.scene, ctx.view_layer
        self.simulation = Simulation()
        self.index = 0
        self.message = ''
        self.paused = False
        self.fps = 0.
        try:
            for obj in sources:
                if obj.type != 'MESH' or obj.hide_get() or obj.get('_flux_preview'):
                    raise ValueError("请选择可见的源网格")
                body = Body(obj, ctx.evaluated_depsgraph_get())
                self.bodies.append(body)
                body.attach(ctx)
            self.frame = self.scene.frame_current
            self.last = time.perf_counter()
            if not bpy.app.timers.is_registered(tick):
                bpy.app.timers.register(tick, first_interval=1./self.scene.fluxsim_play.fps)
        except Exception:
            self.stop()
            raise

    def step(self, ctx, dt, reset=False):
        dg = ctx.evaluated_depsgraph_get()
        self.simulation.advance(self.bodies, self.scene, dg, dt, reset)
        self.frame = self.scene.frame_current

    def stop(self, from_tick=False):
        if not from_tick and bpy.app.timers.is_registered(tick):
            bpy.app.timers.unregister(tick)
        for body in reversed(self.bodies):
            body.detach()
        self.bodies.clear()
        self.simulation = None
        self.scene = self.layer = None
        self.index = 0

    @property
    def current(self):
        return self.bodies[self.index] if self.bodies else None


manager = Manager()


def redraw():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def tick():
    m = manager
    ctx = bpy.context
    start = time.perf_counter()
    try:
        if not m.bodies or ctx.scene != m.scene or ctx.view_layer != m.layer:
            m.stop(True)
            return None
        p = m.scene.fluxsim_play
        if m.paused or bpy.app.is_job_running('RENDER'):
            m.last = start
            return .05
        diff = start - m.last
        if p.sync:
            frames = m.scene.frame_current - m.frame
            if not frames:
                return .005
            dt = frames * m.scene.render.fps_base / m.scene.render.fps
            m.step(ctx, dt * p.speed, reset=(frames < 0 or dt > .2))
        else:
            m.step(ctx, min(.05, max(.0005, diff)) * p.speed)
        m.last = start
        if diff > 0:
            if diff > .3:
                m.fps = 0.
            m.fps = m.fps * .9 + .1 / diff if m.fps else 1. / diff
        redraw()
        return max(.001, (1./p.fps if not p.sync else .003) - (time.perf_counter()-start))
    except Exception as exc:
        traceback.print_exc()
        m.message = str(exc)[:180] or "预览已中断"
        m.stop(True)
        redraw()
        return None


@persistent
def cleanup(*args):
    if manager.bodies:
        manager.stop()


@persistent
def recover(*args):
    # Undo may restore the transient object even though its Python timer is gone.
    for ob in tuple(bpy.data.objects):
        if ob.get('_flux_preview') and ob.get('_flux_driver') is not None and not ob.library:
            driver = ob.get('_flux_driver')
            if isinstance(driver, bpy.types.Object) and driver.type == 'MESH':
                if bpy.context.view_layer.objects.get(driver.name) == driver:
                    driver.hide_set(False)
                remove_copy(ob)


HANDLERS = (('save_pre', cleanup), ('load_pre', cleanup), ('undo_pre', cleanup),
            ('redo_pre', cleanup), ('undo_post', recover), ('redo_post', recover))


def bake(ctx, sources):
    """Bake a coordinated trajectory; each output has its own two-key playback curve."""
    if manager.bodies:
        raise ValueError("请先停止预览")
    if not sources or len(set(sources)) != len(sources) or any(
            o.type != 'MESH' or o.get('_flux_baked_from') or o.get('_flux_preview') for o in sources):
        raise ValueError("请选择要烘焙的源网格")
    scene, p = ctx.scene, ctx.scene.fluxsim_play
    lo, hi = p.bake_start, p.bake_end
    if not 1 <= hi-lo <= 599:
        raise ValueError("烘焙范围为 2 到 600 帧")
    old, sub = scene.frame_current, scene.frame_subframe
    outputs = []
    wm = ctx.window_manager
    wm.progress_begin(lo - p.settle_frames, hi+1)
    try:
        scene.frame_set(lo)
        dg = ctx.evaluated_depsgraph_get()
        bodies = [Body(src, dg) for src in sources]
        sim = Simulation()
        if sum(b.display_size for b in bodies) * (hi-lo+1) > 16000000:
            raise ValueError("形态键缓存过大，请缩短区间或减少顶点")
        dt = scene.render.fps_base / scene.render.fps * p.speed
        # Settle from the authored rest shape, with the rig held at the first
        # pose. Keep velocities, rest constraints and contacts for playback.
        for i in range(p.settle_frames):
            sim.advance(bodies, scene, dg, dt)
            wm.progress_update(lo - p.settle_frames + i + 1)
        for b in bodies:
            obj = clone(ctx, b.source, " · Flux 烘焙")
            outputs.append(obj)
            obj['_flux_baked_from'] = b.source
            b.initialize_copy(obj)
            basis = obj.shape_key_add(name="起始姿态", from_mix=False)
            obj.data.shape_keys.use_relative = False
            basis.interpolation = 'KEY_LINEAR'
        for f in range(lo+1, hi+1):
            scene.frame_set(f)
            sim.advance(bodies, scene, ctx.evaluated_depsgraph_get(), dt)
            for obj, b in zip(outputs,bodies):
                key = obj.shape_key_add(name=f"Flux {f}", from_mix=False)
                key.interpolation = 'KEY_LINEAR'
                key.data.foreach_set('co', b.display_coords().ravel())
            wm.progress_update(f)
        for obj in outputs:
            animate(obj, lo, hi)
        return outputs
    except Exception:
        for obj in outputs:
            remove_copy(obj)
        raise
    finally:
        scene.frame_set(old, subframe=sub)
        wm.progress_end()
