"""Warp CPU / CUDA self-contact and coupled cloth-skin regression."""
from pathlib import Path
import os
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('WARP_CACHE_PATH', str(ROOT / 'build' / 'warp_contact_cache'))
if '--native' in sys.argv:
    sys.path.insert(0, str(ROOT))
    from fluxsim.native_contacts import SurfaceContacts
    from fluxsim.compute import available
else:
    sys.path[:0] = [str(ROOT / 'build' / 'deps'), str(ROOT / 'fluxsim')]
    from warp import is_cuda_available as available
    from surface_contacts import SurfaceContacts

FACET = np.array([[0, 1, 2]], np.int32)
XYZ = np.array([[-1., -1., 0.], [1., -1., 0.], [0., 2., 0.]], np.float32)
EMPTY = np.empty((0, 2), np.int32)


def run(device):
    contact = SurfaceContacts([FACET, FACET], [EMPTY, EMPTY], device)
    results = []

    def collide(lower, upper, old=None, w=(1., 1.), both=True, friction=0., steps=3):
        xs = [lower.copy(), upper.copy()]
        prev = (lower, upper) if old is None else old
        weights = [np.full(3, weight, np.float32) for weight in w]
        contact.project(xs, prev, weights, [False, False], [both, True], [.04, .06],
                        [friction, friction], steps)
        results.extend(xs)
        assert np.isfinite(xs).all()
        return xs

    # A vertex at the centroid of a large face; the other vertices are out
    # of reach. Includes non-uniform inverse mass and equal-opposite impulse.
    upper = np.array([[0., 0., .02], [5., 0., 1.], [0., 5., 1.]], np.float32)
    a, b = collide(XYZ, upper, w=(3., 1.))
    np.testing.assert_allclose(a[:, 2], -.04, atol=1.e-6)
    np.testing.assert_allclose(b[0, 2], .06, atol=1.e-6)
    np.testing.assert_allclose((a - XYZ).sum(axis=0) / 3. + (b - upper).sum(axis=0),
                               0., atol=1.e-6)
    a, b = collide(XYZ, upper, w=(0., 1.))
    np.testing.assert_array_equal(a, XYZ)
    np.testing.assert_allclose(b[0, 2], .1, atol=1.e-6)
    a, b = collide(XYZ, upper, w=(1., 0.))
    np.testing.assert_array_equal(b, upper)
    np.testing.assert_allclose(a[:, 2], -.08, atol=1.e-6)
    for a, b in (collide(XYZ, upper, both=False), collide(XYZ, upper, w=(0., 0.))):
        np.testing.assert_array_equal(a, XYZ)
        np.testing.assert_array_equal(b, upper)

    # Refresh the same BVH after moving both bodies; test both winding sides,
    # long-distance crossings, an off-triangle miss and relative friction.
    shift = np.array([30., 10., 1.], np.float32)
    moving = XYZ + shift
    upper = upper + shift
    for sign in (-1., 1.):
        old, new = upper.copy(), upper.copy()
        old[0, 2] = 1. + sign * .3
        new[0, 2] = 1. - sign * .3
        _, b = collide(moving, new, old=(moving, old), w=(0., 1.))
        np.testing.assert_allclose(b[0, 2], 1. + sign * .1, atol=5.e-6)
    old[0, 0] += 1.5
    new[0, 0] += 1.5
    _, b = collide(moving, new, old=(moving, old), w=(0., 1.))
    np.testing.assert_array_equal(b, new)
    old = upper.copy()
    old[0, 0] -= .25
    _, b = collide(moving, upper, old=(moving, old), w=(0., 1.), friction=.5)
    np.testing.assert_allclose(b[0], [29.96, 10., 1.1], atol=6.e-6)

    # Same mesh: no force on incident or adjacent topology, but a separate
    # fold within the same surface is resolved. Reversed winding is equivalent.
    folded = np.concatenate([moving, upper])
    for connected in (True, False):
        edges = np.array([[0, 3]], np.int32) if connected else EMPTY
        faces = np.concatenate([FACET, FACET + 3])[:, ::-1].copy()
        fold = SurfaceContacts([faces], [edges], device)
        for enable in (False, True):
            x = folded.copy()
            fold.project([x], [folded], [np.ones(6, np.float32)],
                         [enable], [False], [.05], [0.], 3)
            if connected or not enable:
                np.testing.assert_array_equal(x, folded)
            else:
                np.testing.assert_allclose(x[:, 2], [0.98, 0.98, 0.98, 1.08, 2., 2.], atol=5.e-6)
            results.append(x)
    # Fast moving face and isolated stationary point: both time slices count.
    mixed = SurfaceContacts([FACET, []], [EMPTY, EMPTY], device)
    point = np.zeros((1, 3), np.float32)
    face = XYZ + np.array([0., 0., .4], np.float32)
    mixed.project([face, point], [XYZ - np.array([0., 0., .4], np.float32), point.copy()],
                  [np.zeros(3, np.float32), np.ones(1, np.float32)],
                  [False, False], [True, True], [.05, .05], [.1, .1], 2)
    np.testing.assert_allclose(point[0], [0., 0., .5], atol=5.e-6)
    results.append(point)

    # Layered grids share many contacts per vertex, stressing scatter/reduction.
    side = 37  # non-binary spacing stresses FMA rounding near shared edges
    u, v = np.meshgrid(np.linspace(-1., 1., side), np.linspace(-1., 1., side))
    grid = np.stack([u.ravel(), v.ravel(), np.zeros(u.size)], axis=1).astype(np.float32)
    base = np.arange(grid.shape[0]).reshape(side, side)[:-1, :-1].ravel()
    faces = np.vstack([base[:, None] + np.array(tri) for tri in
                       ((0, 1, side + 1), (0, side + 1, side))]).astype(np.int32)
    cloth = grid.copy()
    cloth[:, 2] = .005
    skin = grid.copy()
    grids = SurfaceContacts([faces, faces], [EMPTY, EMPTY], device)
    for offset, iterations in ((.005, 4), (0., 3), (.003, 3)):
        skin[:] = cloth[:] = grid
        cloth[:, 2] = offset
        grids.project([skin, cloth], [grid, cloth.copy()], [np.ones(len(grid), np.float32)] * 2,
                      [True, True], [True, True], [.01, .01], [.3, .3], iterations)
        assert np.isfinite([skin, cloth]).all()
        np.testing.assert_allclose(cloth[:, 2] - skin[:, 2], .02, atol=1.e-5)
        np.testing.assert_allclose(cloth[:, 2] + skin[:, 2], offset, atol=1.e-5)
        results.extend((skin.copy(), cloth.copy()))
    print(f'CONTACTS_OK {device} impulses pins swept friction exclusion coupled_grid={2*len(grid)}')
    return np.concatenate(results)


if __name__ == '__main__':
    ref = run('cpu')
    if available():
        gpu = run('cuda:0')
        np.testing.assert_allclose(gpu, ref, atol=1.e-5, rtol=0.)
        print(f'CONTACTS_CUDA_OK max_abs_error={np.max(np.abs(gpu - ref)):.7g}')
