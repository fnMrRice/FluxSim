"""Scene sampling and solver controls shared by all XPBD playback modes."""
import numpy as np
from . import effectors, tissue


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


def _colliders(s, obj, layer):
    pool = [s.collider] if s.collider else []
    if s.collision_collection:
        pool.extend(o for o in s.collision_collection.all_objects if o != obj and o.type == 'MESH')
    if not pool and s.collision_collection:
        raise ValueError("碰撞集合中需要其他网格")
    for driver in pool + ([s.handle] if s.handle else []):
        if driver == obj or driver.name not in layer.objects:
            raise ValueError("请使用当前视图层中的其他物体作为驱动")
    if s.handle and pool:
        raise ValueError("接触网格与牵引物体请仅指定一个")
    return tuple(dict.fromkeys(pool))


def _obstacle(objects, graph, unit):
    if not objects:
        return None, None
    if len(objects) == 1:
        return _surface(objects[0], graph, unit)
    points, triangles, offset = [], [], 0
    for obj in objects:
        xyz, tri = _surface(obj, graph, unit)
        points.append(xyz)
        triangles.append(tri+offset)
        offset += len(xyz)
    return np.concatenate(points), np.concatenate(triangles)


def _controls(obj, s, read):
    if s.use_auto_step and s.step_min > s.step_max:
        raise ValueError("最小子步应小于或等于最大子步")
    opt = np.zeros(24)
    kind = ('MANUAL', 'AVERAGE', 'MINIMAL', 'MAXIMAL', 'MINMAX').index(s.collision_type)
    # Mirrors the named indices in native/tissue_xpbd.cpp.
    opt[:17] = (s.goal_spring, s.goal_friction, s.use_edges, s.pull, s.push,
                s.damping, s.plastic, s.bend, s.spring_length, s.use_stiff_quads,
                s.shear, s.use_self_collision, kind, s.ball_size, s.ball_stiff,
                s.ball_damp, s.choke)
    opt[17:19] = s.static_friction, s.sliding_friction
    fields = np.ones((len(obj.data.vertices), 3))
    fields[:, 0] = s.mass
    if s.vertex_group_mass:
        fields[:, 0] *= np.maximum(.01, read(obj, s.vertex_group_mass))
    fields[:, 1] = 0.
    if s.use_goal:
        if s.goal_max < s.goal_min:
            raise ValueError("目标最小值应小于或等于最大值")
        goal = read(obj, s.vertex_group_goal) if s.vertex_group_goal else s.goal_default
        fields[:, 1] = s.goal_min + (s.goal_max-s.goal_min)*goal
    if s.use_edges and s.vertex_group_spring:
        fields[:, 2] = read(obj, s.vertex_group_spring)
    return dict(options=opt, edge_hits=s.use_edge_collision, face_hits=s.use_face_collision,
                grasp_radius=s.grasp_radius, grasp_stiffness=s.grasp_stiffness,
                auto=s.use_auto_step, minimum=s.step_min, maximum=s.step_max,
                tolerance=s.error_threshold, fuzzy=s.fuzzy), fields


class _CacheSeam:
    """Join a local re-solve to a moving PC2 without smoothing the model itself."""

    def __init__(self, mesh, rest, weight, islands):
        edges = np.empty((len(mesh.edges), 2), dtype=np.int32)
        mesh.edges.foreach_get('vertices', edges.ravel())
        a, b = edges.T
        i, j = np.r_[a, b], np.r_[b, a]
        inside = weight[i] > 0.
        i, j = i[inside], j[inside]

        # Five inward edge rings, with the deepest ring of each small island
        # pinned too. Only actual neighbors participate, never a nearby fold.
        ring = np.where(weight > 0., 6, 0)
        for _ in range(5):
            np.minimum.at(ring, i, ring[j]+1)
        width = np.zeros_like(ring)
        for ids in islands:
            width[ids] = ring[ids].max()-1
        moving = (ring > 0) & (ring <= width)
        self.band = np.flatnonzero(moving)
        if not len(self.band):
            return
        mask = moving[i]
        i, j = i[mask], j[mask]
        # Compact rows and a one-ring halo keep the frame cost local.
        self.vertices = np.union1d(j, self.band)
        self.col = np.searchsorted(self.vertices, j)
        self.row = np.searchsorted(self.band, i)
        self.update = np.searchsorted(self.vertices, self.band)
        length = np.linalg.norm(rest[i]-rest[j], axis=1)
        h = 1./np.maximum(length, 1.e-9)
        self.coef = h/np.bincount(self.row, h)[self.row]
        self.rate = np.where(ring[self.band] == width[self.band], .3, .6)[:, None]

    def join(self, xyz, original):
        # Relax only the *correction* relative to this frame's animated
        # surface. Exterior corrections stay zero, the FEM core stays exact.
        residual = xyz[self.vertices].astype(np.float64) - original
        for _ in range(12):
            mean = np.stack([np.bincount(self.row, self.coef*v[self.col])
                             for v in residual.T], axis=1)
            residual[self.update] += self.rate*(mean-residual[self.update])
        xyz[self.band] = original[self.update] + residual[self.update]


class Simulation:
    """Identical XPBD steps for real time, random-access memory and external PC2."""

    def __init__(self, context, source, weight, islands):
        from . import tissue_cache as cache
        s = source.fluxsim_skin
        self.source = source
        self.scene = context.scene
        self.colliders = _colliders(s, source, context.view_layer)
        self.handle = s.handle
        self.unit = self.scene.unit_settings.scale_length
        self.weight, self.islands = weight, islands
        self.cfg, self.fields = _controls(source, s, cache.weights)
        self.rigidity = None
        if s.hardness_group:
            w = cache.weights(source, s.hardness_group)
            self.rigidity = np.clip(1.+w*(s.hardness-1.), .1, 4.)
        self.params = cache.parameters(self.scene, s)
        self.margin, self.pressure = s.margin, s.pressure
        self.reference = cache.use_rest_frame(source)
        if self.reference and not self.colliders:
            raise ValueError("已有网格缓存，请指定接触网格以重算局部区域")
        self.rest = self.last = self.seam = None
        self.contacts = self.peak_contacts = self.grasps = 0
        self.drift = self.max_error = 0.
        self.max_steps = 0
        self.diagnose, self.matrix = s.use_diagnose, s.use_estimate_matrix

    def capture_reference(self, context):
        if self.reference:
            # Replace the masked part of an existing PC2, not a second simulation.
            self.scene.frame_set(self.scene.frame_start)
            src = self.source.evaluated_get(context.evaluated_depsgraph_get())
            self.set_reference((_coords(src.data), _coords(src.data, 'normal')))

    def set_reference(self, rest):
        if rest is None or len(rest[0]) != len(self.weight):
            raise ValueError("参考帧顶点数不同，请检查拓扑")
        self.rest = rest
        seam = _CacheSeam(self.source.data, rest[0], self.weight, self.islands)
        self.seam = seam if len(seam.band) else None

    def positions(self, source, graph, frame):
        reset = self.last is None or frame <= self.last or frame-self.last > 4
        xyz = _coords(source.data)
        if len(xyz) != len(self.weight) or not np.isfinite(xyz).all():
            raise ValueError("检查拓扑和顶点坐标，将细分和实体化移到末尾")
        linear, center = _world(source, self.unit)
        if not np.isfinite(linear).all() or abs(np.linalg.det(linear)) < 1.e-20:
            raise ValueError("请检查零缩放与物体变换")
        inverse = np.linalg.inv(linear)
        base = self.rest[0] if self.reference else xyz
        if self.seam:
            original = xyz[self.seam.vertices]
        collider, triangles = _obstacle(self.colliders, graph, self.unit)
        handle, grip = None, 0.
        if self.handle:
            handle = np.asarray(self.handle.evaluated_get(graph).matrix_world.translation)*self.unit
            grip = source.fluxsim_skin.grip
        force = effectors.sample(self.scene, graph, self.source.fluxsim_skin, self.unit, self.source)
        if reset:
            self.solvers = []
            normals = self.rest[1] if self.reference else _coords(source.data, 'normal')
        contacts = 0
        for k, ids in enumerate(self.islands):
            points = base[ids] @ linear.T + center
            if reset:
                rigidity = self.rigidity[ids] if self.rigidity is not None else None
                self.solvers.append(tissue.LivePatch(
                    points, self.weight[ids], normals[ids] @ inverse, rigidity=rigidity,
                    handle=handle, radius=source.fluxsim_skin.radius, grip=grip,
                    controls=dict(self.cfg, weights=self.fields[ids]), **self.params))
            solver = self.solvers[k]
            if self.reference:
                xyz[ids] += (base[ids]-xyz[ids])*self.weight[ids, None]
            if not reset:
                for i in range(self.last+1, frame+1):
                    delta = solver.step(points, collider, triangles, margin=self.margin,
                                        pressure=self.pressure, handle=handle, grip=grip,
                                        grasp=source.fluxsim_skin.grasp if self.colliders else 0.,
                                        force=force, time=i/self.params['fps'])
                    self.drift = max(self.drift, abs(solver.stats[-1, 2]-1.))
                    self.max_steps = max(self.max_steps, solver.steps)
                    self.max_error = max(self.max_error, solver.error_mm)
                xyz[ids] += delta @ inverse.T
                contacts += solver.contacts
        if self.seam:
            self.seam.join(xyz, original)
        if not np.isfinite(xyz).all():
            raise ValueError("形变出现无效坐标")
        self.contacts = contacts
        self.grasps = sum(p.grasped for p in self.solvers)
        self.peak_contacts = max(contacts, self.peak_contacts)
        self.last = frame
        return xyz

    def diagnostics(self):
        lines = []
        if self.diagnose:
            lines.append(f"峰值子步 {self.max_steps} · 接触 {self.peak_contacts} 点")
            if self.cfg['auto'] and self.cfg['minimum'] < self.cfg['maximum']:
                lines.append(f"步长误差峰值 {self.max_error:.4g} mm")
            low = min(p.stats[-1, 0] for p in self.solvers)
            high = max(p.stats[-1, 1] for p in self.solvers)
            lines.append(f"帧 {self.last} · J {low:.3f} – {high:.3f}")
        if self.matrix:
            lines.append(f"帧 {self.last} · 区域 1 变换 [R | t (m)]")
            for row in self.solvers[0].estimate():
                lines.append("  ".join(f"{v:.4f}" for v in row))
        return lines

    def info(self, frames):
        report = f"{frames} 帧 · {len(self.islands)} 个区域 · 代理体积最大偏差 {self.drift:.2%}"
        return "\n".join([report, *self.diagnostics()])
