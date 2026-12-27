"""Layered tetrahedral patches for the reference Sequence-Tuned interaction.

Coordinates are SI units. This offline animation experiment is intentionally
independent of the shipping extension and of Blender's Soft Body modifier.
"""
import argparse
import ctypes as ct
import itertools
from pathlib import Path
import sys
import time

import numpy as np


def solve(lib, rest, tets, shear, bulk, fixed, targets, stiffness, *,
          steps=112, drag=21., viscosity=.00048, fps=30., density=1000.):
    """Call the CPU kernel with owned, validated, tightly packed buffers."""
    n, nt, frames = len(rest), len(tets), len(targets)
    values = [rest, tets, shear, bulk, fixed, targets, stiffness]
    shapes = [(n, 3), (nt, 4), (nt,), (nt,), (n,), (frames, n, 3), (frames, n)]
    types = [np.float64, np.int32, np.float64, np.float64, np.int32, np.float64, np.float64]
    buffers = []
    for x, s, dtype in zip(values, shapes, types):
        a = np.ascontiguousarray(x, dtype)
        if a.shape != s or not np.isfinite(a).all():
            raise ValueError(f"Bad kernel input, expected {s} of finite {dtype}.")
        buffers.append(a)
    out = np.empty_like(buffers[5])
    stats = np.empty((frames, 3), np.float64)
    fn = lib.tissue_solve
    fn.argtypes = [ct.c_int]*4 + [ct.c_double]*4 + [ct.c_void_p]*9
    fn.restype = ct.c_int
    status = fn(n, nt, frames, steps, 1./fps, density, drag, viscosity,
                *(b.ctypes.data for b in buffers + [out, stats]))
    if status < 0:
        raise ValueError(f"Rejected kernel input: {status}")
    if status:
        raise RuntimeError(f"Invalid state at frame {status}: {stats[status-1]}")
    return out, stats


def smooth(t):
    x = np.clip(t, 0., 1.)
    return x*x*(3.-2.*x)


def patch(surface, spacing, half, depth, layers):
    """Fit a compliant 3D pad behind the contact point, not a hollow shell.

    Local axes: lateral, vertical, outward. A regular parameter grid is
    sheared to approximate the reference curvature near the contact area.
    """
    n = 2*half+1
    line = np.arange(-half, half+1)*spacing
    xy = np.stack(np.meshgrid(line, line, indexing='ij'), axis=-1).reshape(-1, 2)
    # Fit a gently curved front; discard the opposite side of the body.
    front = surface[(np.abs(surface[:, :2]) < .12).all(axis=1) & (surface[:, 2] > -.057)]
    delta = xy[:, None] - front[None, :, :2]
    w = np.exp(-np.sum(delta**2, axis=2)/(2*.016**2))
    h = (w @ front[:, 2]) / (w.sum(axis=1) + 1e-9)
    h = .70*(h - h[len(h)//2])
    rest = np.concatenate([np.column_stack((xy, h*(1.-.4*t) - t*depth))
                           for t in np.linspace(0., 1., layers+1)])
    ids = np.arange(len(rest)).reshape(layers+1, n, n)
    fixed = np.zeros_like(ids, dtype=np.int32)
    fixed[-1] = fixed[:, (0, -1), :] = fixed[:, :, (0, -1)] = 1
    # Freudenthal triangulation: six tets share each cell's body diagonal.
    corner = ids[:-1, :-1, :-1].reshape(-1, 1)
    offsets = np.array([[0, a, a+b, a+b+c]
                        for a, b, c in itertools.permutations((1, n, n*n))])
    tets = (corner[:, None] + offsets).reshape(-1, 4)
    return rest, tets, fixed.ravel(), xy


def contact(rest, xy, hand, frame, step, grip, width, surface, foundation):
    """Finite-area compliant actuators instead of kinematic vertex hooks.

    A pair of soft pads share material between them. Finger separation drives
    lateral compression. Axial motion and pressure come from the actual poses.
    There is no adhesion on release and no constraint on the sensor itself
    beyond the same distributed loading as its neighbours.
    """
    target = np.broadcast_to(rest, (len(frame), *rest.shape)).copy()
    k = np.zeros(target.shape[:2])
    tips = hand[:, [234, 285]]
    aperture = .5*np.abs(tips[:, 0, 0]-tips[:, 1, 0])
    axial = tips[:, :, 2].mean(axis=1)
    x, z = xy.T
    # Opposing pads sit on a sloping surface. Estimate the two rest depths
    # from neighbouring vertices, not just the height at the centre probe.
    local = surface[surface[:, 2] > -.042]
    heights = []
    for start_x in (.023, -.023):
        weight = np.exp(-np.sum((local[:, :2]-[start_x, 0.])**2, axis=1)/(2*.004**2))
        heights.append(np.average(local[:, 2], weights=weight))
    area = step**2
    for j, f in enumerate(frame):
        if 91 <= f <= 116:
            # Approximate the open palm by a distributed moving platen.
            palm = hand[j]
            contact_zone = (np.abs(palm[:, :2]) < .035).all(axis=1)
            if not np.any(contact_zone):
                continue
            reach = palm[contact_zone, 2].min()
            if reach > .004:
                continue
            gap = reach - rest[:len(x), 2]
            weight = np.exp(-.5*((x/.029)**2 + (z/.035)**2))
            k[j, :len(x)] = 3.0e6*area*weight*smooth(-gap/.004)
            target[j, :len(x), 2] += np.minimum(gap, 0.)
            continue
        hold = (smooth((f-23)/5)*smooth((68-f)/9)
                + smooth((f-146)/5)*smooth((197-f)/2))
        if not hold:
            continue
        d = np.minimum(aperture[j], .026)
        # Spread each pad force smoothly, even when their footprints overlap.
        w = np.exp(-.5*((x-.021)**2 + .48*z*z)/width**2)
        v = np.exp(-.5*((x+.021)**2 + .48*z*z)/width**2)
        k[j, :len(x)] = area*grip*hold*(w+v)
        target[j, :len(x), 0] -= .76*(.026-d)*(w-v)/(w+v+1.e-14)
        face = (w*heights[0]+v*heights[1])/(w+v+1.e-14)
        # Compliance take-up for the two pad thicknesses. No target is
        # applied once the hold is released, including the finger targets.
        takeup = (.078, .13)[foundation] * max(0., axial[j])
        target[j, :len(x), 2] += axial[j] + .0008 + takeup - (.78, .93)[foundation]*face
    return target, k


def embed(q, disp, spacing, half):
    """Interpolate surface motion with a compact quadratic grid basis.

    This mapping is constant across frames. It never modifies the FEM state.
    """
    pixel = q[:, :2]/spacing + half
    idx = np.floor(pixel+.5).astype(int)
    d = pixel-idx
    ws = np.stack((.5*(.5-d)**2, .75-d*d, .5*(.5+d)**2))
    n = 2*half+1
    gate = smooth((.087+q[:, 2])/.048)
    gate *= smooth((half - np.max(abs(pixel-half), axis=1))/1.6)
    use = np.flatnonzero(gate > 0.)
    out = np.zeros((len(disp), len(q), 3))
    for a, b in itertools.product(range(3), repeat=2):
        ij = np.clip(idx[use]+[a-1, b-1], 0, n-1)
        weight = gate[use]*ws[a, use, 0]*ws[b, use, 1]
        out[:, use] += disp[:, ij[:, 0]*n+ij[:, 1]]*weight[None, :, None]
    return out


def run(args):
    lib = ct.CDLL(str(args.dll.resolve()))
    start = time.perf_counter()
    with np.load(args.source) as source:
        old = source['old']
        old_hands = source['old_hands']
        ids = source['ids']
        triangles = source['triangles']
    if old.shape != (240, 4400, 3) or old_hands.shape != (240, 2, 723, 3):
        raise ValueError('Expected original adult study meshes, see extract.py.')
    frames = np.arange(args.first, args.last+1)
    rest = old[0].astype(float)
    new = np.broadcast_to(rest, (len(frames), *rest.shape)).copy()
    hands = old_hands[frames-1].astype(float)
    volume_stats = []
    for side, (sensor, sign) in enumerate(zip(ids, (-1, 1))):
        origin = rest[sensor]
        basis = np.eye(3)[[0, 2, 1]] * [[1], [1], [sign]]
        q = (rest-origin) @ basis.T
        local_hand = (hands[:, side]-origin) @ basis.T
        spacing, half, layers = .011, 8, 5
        nodes, tets, fixed, xy = patch(q, spacing, half, (.054, .062)[side], layers)
        layer = tets[:, 0] // len(xy)
        # Outer membrane-equivalent layer, soft core, stiffer deep attachment.
        shear = args.mu * (1., 1.22)[side] * np.choose(layer, [1.95, 1., 1., 1.12, 1.55])
        bulk = np.full(len(tets), args.bulk)
        goals, k = contact(nodes, xy, local_hand, frames, spacing, args.grip, args.width, q, side)
        sol, stats = solve(lib, nodes, tets, shear, bulk, fixed, goals, k,
                           steps=args.steps, drag=args.drag, viscosity=args.viscosity)
        volume_stats.append(stats)
        delta = embed(q, sol-nodes, spacing, half)
        new += delta @ basis
        print('Patch', side, 'nodes', len(nodes), 'tetrahedra', len(tets), 'seconds',
              round(time.perf_counter()-start, 2), 'min J, max J, volume drift %',
              stats[:, 0].min(), stats[:, 1].max(), 100*abs(stats[:, 2]-1.).max(), flush=True)
        for j, f in enumerate(frames):
            if f in (47, 103, 184, 196, 198, 204, 240):
                a = delta[j, :, 2]*1000.
                print(f, 'center/max/min mm', *(round(v, 3) for v in [a[sensor], a.max(), a.min()]))
    np.savez(args.output, old=old[frames-1], old_hands=old_hands[frames-1],
             new=new.astype(np.float32), hands=hands.astype(np.float32), ids=ids,
             triangles=triangles, stats=np.stack(volume_stats), frames=frames)


def options():
    p = argparse.ArgumentParser()
    p.add_argument('source', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--dll', type=Path, default=Path('build/tissue/solid.dll'))
    p.add_argument('--steps', type=int, default=222)
    p.add_argument('--mu', type=float, default=1450.)
    p.add_argument('--bulk', type=float, default=275000.)
    p.add_argument('--drag', type=float, default=14.)
    p.add_argument('--viscosity', type=float, default=.00032)
    p.add_argument('--grip', type=float, default=2.1e6)
    p.add_argument('--width', type=float, default=.0145)
    p.add_argument('--first', type=int, default=1)
    p.add_argument('--last', type=int, default=240)
    args = p.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else None)
    if not 1 <= args.first < args.last <= 240:
        p.error('Invalid frame interval')
    if not (.003 <= args.width <= .04) or not 0 < args.grip < 1.e8:
        p.error('Invalid pad size or stiffness')
    return args


if __name__ == "__main__":
    run(options())
