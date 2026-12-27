"""Validate tetra FEM independently using Blender's Python and build/deps."""
import itertools
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("WARP_CACHE_PATH", str(ROOT / 'build' / 'warp_test_cache'))
if '--native' in sys.argv:
    sys.path.insert(0, str(ROOT))
    from fluxsim.native_fem import FEM
    from fluxsim.compute import available
else:
    sys.path[:0] = [str(ROOT / "build" / "deps"), str(ROOT / "fluxsim")]
    from warp import is_cuda_available as available
    from fem import FEM
    del sys.path[:2]


P = np.array([[0., 0., 0.], [.15, 0., 0.], [.02, .15, 0.], [-.01, .01, .15]], np.float32)
TET = np.array([[0, 1, 2, 3]], np.int32)
EYE = np.eye(3)
H, E, NU, RHO = 1. / 72., 20_000., .42, 1_000.


def basis(p):
    return (p[1:] - p[0]).astype(np.float64).T


def jacobian(p, g=P):
    return np.linalg.det(basis(p)) / np.linalg.det(basis(g))


def energies(p, g=P):
    f = basis(p) @ np.linalg.inv(basis(g))
    strain = (f.T @ f - EYE) / 2.
    dev = strain - EYE * np.trace(strain) / 3.
    shear = E / (2. * (1. + NU)) * np.sum(dev**2)
    bulk = E / (6. * (1. - 2. * NU)) * (np.linalg.det(f) - 1.)**2
    return np.array([shear, bulk])


def check_force(engine):
    # At small h, projected displacement / h² converges to -grad(W)/mass.
    # Finite differences of the energy test both moduli and shape derivatives.
    x = P.copy()
    x[1] += (.011, .012, .032)
    x[3] += (.011, .014, -.021)
    expected = np.empty(x.shape)
    for i, j in np.ndindex(x.shape):
        perturb = np.zeros(x.shape)
        perturb[i, j] = 1.e-6
        gradient = (energies(x + perturb).sum() - energies(x - perturb).sum()) / 2.e-6
        expected[i, j] = -4. * gradient / RHO
    step = .00035
    out = x.copy()
    engine.project(out, P, step, E, NU, RHO, 1)
    a = (out - x) / (step * step)
    np.testing.assert_allclose(a, expected, rtol=.012, atol=.11)


def check_one(device):
    engine = FEM(P, TET, np.ones(4), np.ones(4), device)
    check_force(engine)

    def evolve(x, goal=P, young=E, nu=NU, rho=RHO, iters=5):
        out = x.copy()
        engine.project(out, goal, H, young, nu, rho, iters)
        assert np.isfinite(out).all()
        return out

    ref = P.copy()
    ref[2] += (.08, -.012, .025)
    np.testing.assert_array_equal(evolve(ref, ref), ref)
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], np.float32)
    moved = ref @ rotation + np.array([3.5, -1., .5], np.float32)
    np.testing.assert_allclose(evolve(moved, ref), moved, atol=1.e-6)
    compressed = P * .75
    result = evolve(compressed)
    assert jacobian(compressed) < jacobian(result) < 1.
    assert jacobian(evolve(compressed, young=2_000.)) < jacobian(result)
    assert jacobian(evolve(compressed, nu=.2)) < jacobian(result)
    assert jacobian(evolve(compressed, rho=4_000.)) < jacobian(result)
    np.testing.assert_allclose(result.mean(axis=0), compressed.mean(axis=0), atol=1.e-6)
    # Shearing a cell at constant volume must still produce a restoring force.
    shear = P.copy()
    shear[2, 0] += .06
    assert abs(jacobian(shear) - 1.) < 1.e-6
    assert energies(evolve(shear))[0] < energies(shear)[0] * .5
    flipped = P.copy()
    flipped[3, 2] *= -.15
    repaired = evolve(flipped)
    assert jacobian(repaired) > 0. and jacobian(evolve(np.zeros_like(P))) > 0.
    # Invalid animated references use the original basis rather than its inverse.
    np.testing.assert_array_equal(evolve(P, flipped), P)
    np.testing.assert_array_equal(evolve(P, np.zeros_like(P)), P)
    np.testing.assert_allclose(evolve(compressed), result, atol=1.e-6)
    print("FEM_CELL", device, "force gradient, animated pose, rotation, material, shear,"
          " volume J=%.5f->%.5f, inversion J=%.5f->%.5f" %
          (jacobian(compressed), jacobian(result), jacobian(flipped), jacobian(repaired)))
    return np.stack([result, repaired, evolve(shear)])


def lattice(side):
    # Six tetrahedra per cell, with both winding orders.
    p = np.indices((side, side, side)).reshape(3, -1).T.astype(np.float32) * .15
    roots = np.arange(len(p)).reshape((side,) * 3)[:-1, :-1, :-1].ravel()
    offsets = np.array([[0, a, a+b, a+b+c]
                        for a, b, c in itertools.permutations([1, side, side**2])])
    tets = np.vstack(roots[:, None, None] + offsets).astype(np.int32)
    return p, tets


def check_block(device):
    p, tets = lattice(12)
    fixed = p[:, 2] == 0.
    block = FEM(p, tets, (~fixed).astype(np.float32), np.ones(len(p)), device)
    x = p.copy()
    x[:, 2] *= .94
    x[:, 0] += x[:, 2] * .065
    before = x.copy()
    times = []
    for i in range(24):
        t = time.perf_counter()
        block.project(x, p, H, E, NU, RHO, 5)
        times.append(1000. * (time.perf_counter() - t))
        assert np.isfinite(x).all()
        np.testing.assert_array_equal(x[fixed], p[fixed])
    assert x[:, 2].max() > before[:, 2].max()
    assert np.linalg.norm(x-p) < np.linalg.norm(before-p)
    print("FEM_BLOCK", device, "points=%d tets=%d median_ms=%.3f" %
          (len(p), len(tets), np.median(times[4:])))
    return x


def check_local(device):
    p = np.vstack((P, P + np.array([.3, 0., 0.], np.float32)))
    softness = np.repeat([.25, 2.], 4)
    body = FEM(p, np.vstack((TET, TET + 4)), np.ones(8), softness, device)
    x = p.copy()
    x[:, 2] *= .65
    body.project(x, p, H, E, NU, RHO, 5)
    assert jacobian(x[:4]) < jacobian(x[4:])
    return x


if __name__ == "__main__":
    try:
        FEM(np.zeros_like(P), TET, np.ones(4), np.ones(4), 'cpu')
    except ValueError:
        pass
    else:
        raise AssertionError("accepted degenerate reference mesh")
    for test in (check_one, check_local, check_block):
        cpu = test('cpu')
        if available():
            gpu = test('cuda:0')
            np.testing.assert_allclose(cpu, gpu, rtol=1.e-5, atol=3.e-6)
            print("FEM_MATCH", test.__name__, "max_err=%.8f" % np.abs(cpu - gpu).max())
    print("FEM_OK")
