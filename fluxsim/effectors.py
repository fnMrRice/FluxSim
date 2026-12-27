"""FluxSim surface forces, sampled from evaluated Blender effectors.

These are acceleration models for the tissue proxy, not Blender particle physics.
Inputs and results use SI; Blender's distances and falloff use scene units.
"""
import numpy as np


WEIGHTS = {
    'FORCE': 'force', 'VORTEX': 'vortex', 'MAGNET': 'magnetic',
    'HARMONIC': 'harmonic', 'CHARGE': 'charge', 'LENNARDJ': 'lennardjones',
    'WIND': 'wind', 'GUIDE': 'curve_guide', 'TEXTURE': 'texture',
    'FLUID_FLOW': 'smokeflow', 'TURBULENCE': 'turbulence', 'DRAG': 'drag',
    'BOID': 'boid',
}


def _length(a):
    return np.linalg.norm(a, axis=-1, keepdims=True)


def _direction(a):
    return a / np.maximum(1.e-10, _length(a))


def _falloff(f, distance, z, radial):
    d = np.abs(z) if f.falloff_type == 'TUBE' else distance
    minimum = f.distance_min if f.use_min_distance else 0.
    scale = (1. + np.maximum(d-minimum, 0.))**(-f.falloff_power)
    if f.use_max_distance:
        scale *= d <= f.distance_max
    if f.z_direction != 'BOTH':
        scale *= z >= 0. if f.z_direction == 'POSITIVE' else z <= 0.
    if f.falloff_type != 'SPHERE':
        if f.falloff_type == 'CONE':
            radial = np.degrees(np.arctan2(radial, np.abs(z)))
        minimum = f.radial_min if f.use_radial_min else 0.
        scale *= (1. + np.maximum(radial-minimum, 0.))**(-f.radial_falloff)
        if f.use_radial_max:
            scale *= radial <= f.radial_max
    return scale


def _texture(f, coords):
    def read(p):
        return np.asarray([f.texture.evaluate(x) for x in p])

    rgb = read(coords)[:, :3]
    if f.texture_mode == 'RGB' and np.any(rgb):
        return rgb*2.-1.
    h = max(.001, f.texture_nabla)
    diffs = [(read(coords+d)-read(coords-d))/(2.*h) for d in np.eye(3)*h]
    if f.texture_mode == 'CURL' and np.any(rgb):
        x, y, z = diffs
        return np.column_stack((y[:, 2]-z[:, 1], z[:, 0]-x[:, 2], x[:, 1]-y[:, 0]))
    return np.column_stack([d[:, 3] for d in diffs])


def _guide(obj, unit):
    # Freeze evaluated segments now, not a reference to a temporary mesh.
    mesh = obj.to_mesh()
    try:
        if mesh is None or not mesh.edges:
            return None
        vertices = np.empty((len(mesh.vertices), 3), np.float32)
        edges = np.empty((len(mesh.edges), 2), np.int32)
        mesh.vertices.foreach_get('co', vertices.ravel())
        mesh.edges.foreach_get('vertices', edges.ravel())
        m = np.asarray(obj.matrix_world)
        world = (vertices @ m[:3, :3].T + m[:3, 3])*unit
        return world[edges[:, 0]], world[edges[:, 1]]-world[edges[:, 0]]
    finally:
        obj.to_mesh_clear()


def _nearest(segments, points):
    # Bounded tiles: no full proxy × curve tensor for high resolution paths.
    start, delta = segments
    offset = np.zeros_like(points)
    best = np.full(len(points), np.inf)
    rows = np.arange(len(points))
    for i in range(0, len(start), 256):
        d = delta[i:i+256]
        a = points[:, None, :] - start[i:i+256]
        t = np.einsum('ijk,jk->ij', a, d) / np.maximum((d*d).sum(axis=1), 1.e-16)
        a -= np.clip(t, 0., 1.)[..., None]*d
        dist = np.einsum('ijk,ijk->ij', a, a)
        idx = dist.argmin(axis=1)
        near = dist[rows, idx] < best
        offset[near] = a[rows[near], idx[near]]
        best[near] = dist[rows[near], idx[near]]
    return offset


def _fluid(f, graph, unit):
    if not f.source_object:
        return None
    domain = f.source_object.evaluated_get(graph)
    ds = next((m.domain_settings for m in domain.modifiers
               if m.type == 'FLUID' and m.fluid_type == 'DOMAIN'), None)
    if not ds:
        return None
    res = np.asarray(ds.domain_resolution, np.int64)
    size = int(np.prod(res))
    if size <= 0 or len(ds.velocity_grid) != 3*size:
        return None
    if size > 256**3:
        raise ValueError("流体力场超过 256³ 个采样，请降低分辨率或关闭流体权重")
    velocity = np.empty((size, 3), np.float32)
    ds.velocity_grid.foreach_get(velocity.ravel())
    if f.use_smoke_density and len(ds.density_grid) == size:
        density = np.empty(size, np.float32)
        ds.density_grid.foreach_get(density)
        velocity *= density[:, None]
    bounds = np.asarray(domain.bound_box)
    inv = np.asarray(domain.matrix_world.inverted_safe())
    rotation = np.asarray(domain.matrix_world.to_quaternion().to_matrix())

    def lookup(points):
        local = (points/unit) @ inv[:3, :3].T + inv[:3, 3]
        uvw = (local-bounds.min(axis=0))/np.maximum(np.ptp(bounds, axis=0), 1.e-10)
        inside = ((uvw >= 0.) & (uvw < 1.)).all(axis=1)
        x, y, z = np.floor(uvw[inside]*res).astype(np.int64).T
        out = np.zeros_like(points)
        out[inside] = velocity[x+res[0]*(y+res[1]*z)] @ rotation.T * unit
        return out, inside[:, None]
    return lookup


def _evaluate(obj, aux, weight, p, v, normals, time, unit, airflow):
    f, m = obj.field, obj.matrix_world
    kind = f.type
    axis = np.asarray(m.to_quaternion().to_matrix())[:, 2]
    offset = _nearest(aux, p) if kind == 'GUIDE' else p-np.asarray(m.translation)*unit
    z = offset @ axis[:, None]
    lateral = offset-z*axis
    r = _length(offset)
    scale = weight*_falloff(f, r/unit, z/unit, _length(lateral)/unit)
    if f.shape == 'PLANE' and kind == 'FORCE':
        offset = z*axis
    elif f.shape == 'LINE':
        offset = lateral
    direction = _direction(offset)
    k = f.strength
    if f.noise:
        k += f.noise*np.sin(7.*time + f.seed + p @ np.array([[5.], [9.], [3.]]))
    if kind == 'DRAG':
        return -scale * (f.linear_drag + f.quadratic_drag*_length(v))*v
    if kind == 'WIND':
        force = k*axis
        airflow += scale*force
        scale *= 1.-f.wind_factor*(1.-np.abs(normals @ axis[:, None]))
    elif kind == 'VORTEX':
        radial = _direction(lateral)
        force = k*np.cross(axis, radial)-f.inflow*radial
    elif kind == 'MAGNET':
        force = k*np.cross(v, axis)
    elif kind == 'HARMONIC':
        return scale * (-k*(_length(offset)-f.rest_length*unit)*direction-f.harmonic_damping*v)
    elif kind == 'BOID':
        # A tissue node has no flock; the boid target attracts it.
        force = -k*direction
    elif kind == 'GUIDE':
        force = -k*offset/max(.001, f.guide_minimum*unit)
    elif kind == 'FLUID_FLOW':
        flow, inside = aux(p)
        return scale*k*(flow-v)*inside
    elif kind == 'LENNARDJ':
        radius = max(.001, .1*unit*obj.empty_display_size)
        ratio = np.clip(radius/np.maximum(r, 1.e-9), 0., 1.35)**6
        force = k*direction*ratio*(ratio-1.)
    elif kind == 'TEXTURE':
        coords = p/unit
        if f.use_object_coords:
            inv = np.asarray(m.inverted_safe())
            coords = coords @ inv[:3, :3].T + inv[:3, 3]
        force = k*_texture(f, coords)
        if f.use_2d_force:
            force -= (force @ axis[:, None])*axis
    elif kind == 'TURBULENCE':
        coords = p if f.use_global_coords else offset
        phase = coords/(unit*max(.01, f.size or 1.)) + time*2. + f.seed
        force = k*np.sin(np.roll(phase, 1, axis=1) + np.cos(np.roll(phase, 2, axis=1)*1.7))
    else:  # FORCE or a unit positive test CHARGE
        force = k*direction
        if kind == 'CHARGE' or f.use_gravity_falloff:
            force /= np.maximum(r/unit, .1)**2
    return scale*(force-f.flow*v)


def sample(scene, graph, s, unit, source):
    """Return a frame-local proxy acceleration evaluator or None for a no-op.

    Call before advancing the depsgraph: fields can be animated. External forces
    are capped for explicit integration, not fed back into the field objects.
    """
    fields = []
    if s.field_all:
        collection = s.field_collection
        for obj in graph.objects:
            f = obj.field
            if (not f or f.type not in WEIGHTS or not f.apply_to_location or
                    obj.original == source.original or
                    (collection and obj.name not in collection.all_objects)):
                continue
            weight = s.field_all*getattr(s, "field_"+WEIGHTS[f.type])
            if not weight or (f.type == 'TEXTURE' and not f.texture):
                continue
            aux = None
            if f.type in {'GUIDE', 'FLUID_FLOW'}:
                aux = _guide(obj, unit) if f.type == 'GUIDE' else _fluid(f, graph, unit)
                if aux is None:
                    continue
            fields.append((obj, aux, weight))

    aero = s.aero if s.use_edges else 0.
    if not fields and not aero:
        return None

    def acceleration(positions, velocities, normals, time):
        p, v = np.asarray(positions, float), np.asarray(velocities, float)
        normal = _direction(np.asarray(normals, float))
        result = np.zeros_like(p)
        airflow = np.zeros_like(p)
        for obj, aux, weight in fields:
            result += _evaluate(obj, aux, weight, p, v, normal, time, unit, airflow)
        if aero:
            relative = airflow-v
            speed = _length(relative)
            dot = np.sum(relative*normal, axis=1, keepdims=True)
            # Dynamic pressure / surface nodal mass per area (half a layer).
            factor = 1.225*aero*s.layers/max(.001, s.depth*s.density*s.mass)
            if s.aerodynamics_type == 'LIFT_FORCE':
                result += factor*dot*speed*normal
            else:
                result += factor*np.abs(dot)*relative
        if not np.isfinite(result).all():
            raise ValueError("力场采样出现无效值，请检查强度、缩放和距离")
        return result / np.maximum(1., _length(result)/500.)
    return acceleration
