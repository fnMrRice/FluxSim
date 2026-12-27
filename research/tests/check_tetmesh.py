"""blender -b --factory-startup --python-exit-code 1 -P tests/check_tetmesh.py"""
from pathlib import Path
import sys

import bpy
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fluxsim'))
from tetmesh import TetMesh
sys.path.pop(0)


def surface():
    mesh = bpy.context.active_object.data
    x = np.array([p.co[:] for p in mesh.vertices], dtype=np.float32)
    tri = np.array([t.vertices[:] for t in mesh.loop_triangles], dtype=np.int32)
    return x, tri


def check(x, tri, resolution):
    tet = TetMesh(x, tri, resolution)
    assert tet.rest.dtype == np.float32 and tet.rest.flags.c_contiguous
    assert tet.tets.dtype == np.int32 and tet.tets.flags.c_contiguous
    assert tet.boundary.dtype == bool and tet.boundary.shape == (len(tet.rest),)
    assert tet.boundary.any() and not tet.boundary.all()
    p = tet.rest[tet.tets]
    det = np.linalg.det(p[:, 1:] - p[:, :1])
    assert det.min() > 0
    np.testing.assert_allclose(det, det.mean(), rtol=1.e-5)
    np.testing.assert_allclose(tet.sample(x), tet.rest, atol=1.e-5)
    np.testing.assert_allclose(tet.scatter(tet.rest), x, atol=1.e-5)
    # Full affine reproduction (including rotation and nonuniform scaling).
    transform = np.array([[.2, -.8, 0.], [1.2, 0., .1], [0., .3, 1.]], dtype=np.float32)
    shift = np.array([1.5, -3., .7], dtype=np.float32)
    posed = x @ transform + shift
    target = tet.rest @ transform + shift
    mapped = tet.sample(posed)
    assert mapped.dtype == np.float32 and mapped.flags.c_contiguous
    np.testing.assert_allclose(mapped, target, atol=1.e-5)
    np.testing.assert_allclose(tet.scatter(target - tet.rest), posed - x, atol=1.e-5)
    scalar = tet.sample((x[:, 0] > 0.).astype(np.float32))
    assert scalar.min() >= 0. and scalar.max() <= 1.000001
    np.testing.assert_allclose(tet.sample(np.ones(len(x))), 1., atol=1.e-6)
    # Dynamic transfers use a weighted adjoint pair, unlike affine pose sampling.
    # Their round trip must not reverse the sign of work or amplify a local mode.
    rng = np.random.default_rng(42)
    dx = rng.normal(size=x.shape).astype(np.float32)
    force = rng.normal(size=tet.rest.shape).astype(np.float32)
    local = tet.boundary_motion(dx)
    result = tet.boundary_correction(local)
    assert not local[~tet.boundary].any()
    np.testing.assert_allclose(np.sum(dx * tet.boundary_correction(force)),
                               np.sum(local * force * tet._support[:, None]),
                               rtol=1.e-5, atol=1.e-5)
    assert np.sum(result * dx) >= -1.e-6
    assert np.linalg.norm(result) <= np.linalg.norm(dx) + 1.e-5
    return tet, float(det.sum() / 6.)


def main():
    if bpy.data.filepath or not bpy.app.background or "--factory-startup" not in sys.argv:
        raise RuntimeError("Use an isolated factory Blender process")
    x, tri = surface()
    cube, volume = check(x, tri, 8)
    assert len(cube.tets) == 6 * 8**3 and len(cube.rest) == 9**3
    assert (~cube.boundary).sum() == 7**3 and abs(volume-8.) < 1.e-5
    # Every interior face belongs to two tetrahedra, boundary faces exactly one.
    faces = cube.tets[:, [[0, 1, 2], [0, 2, 3], [1, 2, 3], [0, 1, 3]]].reshape(-1, 3)
    _, counts = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
    assert counts.max() == 2 and (counts == 1).sum() == 12 * 8**2
    # Direction-independent containment even if all normals are flipped.
    reversed_cube = TetMesh(x, tri[:, ::-1], 8)
    np.testing.assert_array_equal(cube.tets, reversed_cube.tets)
    invalid = [(x, tri[:-1], 8), (x, np.concatenate([tri, tri[:1]]), 8),
               (x, tri+1, 8), (x * [1., 1., 0.], tri, 8), (x, tri, 60)]
    for args in invalid:
        try:
            TetMesh(*args)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid volume accepted")

    # The outer tips of this simplex lie one cell beyond the last solid cell.
    simplex = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    faces = np.array([[0, 1, 2], [1, 2, 3], [3, 1, 0], [3, 0, 2]], np.int32)
    check(simplex, faces, 10)

    bpy.ops.mesh.primitive_torus_add(major_segments=48, minor_segments=24,
                                    major_radius=1., minor_radius=.31)
    ring, volume = check(*surface(), 18)
    assert np.linalg.norm(ring.rest[:, :2], axis=1).min() > .48  # central hole
    assert abs(volume / (2 * np.pi**2 * .31**2) - 1.) < .12
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=1.)
    x, tri = surface()
    dome, _ = check(x * np.array([.7, 1., .9], np.float32), tri, 12)
    print("TETMESH_OK conforming=3072 closed_check=5 affine_transfer "
          f"torus_tets={len(ring.tets)} sphere_tets={len(dome.tets)}")


if __name__ == "__main__":
    main()
