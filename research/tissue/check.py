"""Run with Blender -b --factory-startup -P research/tissue/check.py -- [study.npz]."""
import ctypes as ct
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulate import solve


def kernel_tests():
    lib = ct.CDLL(str(Path("build/tissue/solid.dll").resolve()))
    x = .01*np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    m = np.array([[0, 1, 2, 3]])
    targets = np.tile(x, (20, 1, 1))
    stiffness = np.zeros(targets.shape[:-1])

    def run(tets=m, goals=targets, k=stiffness):
        return solve(lib, x, tets, [1600.], [45000.], [1, 1, 1, 0], goals, k, steps=160)

    rest, stats = run()
    assert np.max(np.abs(rest-x)) < 1.e-10 and np.allclose(stats, 1.)
    targets[1:8, -1, -1] += .001
    stiffness[1:8, -1] = 10.
    disp, stats = run()
    assert np.max(np.abs(disp[:, :3] - x[:3])) == 0.
    assert disp[6, 3, 2] > x[3, 2] and np.min(stats[:, 0]) > 0.
    assert abs(disp[-1, 3, 2] - x[3, 2]) < 1.e-6
    reverse, _ = run(m[:, [0, 2, 1, 3]])
    assert np.allclose(reverse, disp)
    inactive = targets.copy()
    inactive[8:] += 1.
    assert np.allclose(run(goals=inactive)[0], disp)
    for bad in ([[0, 1, 2, 2]], [[0, 1, 2, 4]]):
        try:
            run(tets=bad)
        except ValueError:
            continue
        raise AssertionError("Invalid tetrahedron not rejected.")
    print("KERNEL_OK: rest, fixed nodes, traction, relaxation, orientation, release, invalid topology")


def study_tests(p):
    with np.load(p) as data:
        a, b = data['old'], data['new']
        ratios = data['stats']
        assert np.array_equal(data['frames'], np.arange(1, 241))
        assert b.shape == a.shape == (240, 4400, 3)
        assert ratios.shape == (2, 240, 3) and np.min(ratios[:, :, 0]) > 0.
        assert np.max(np.abs(ratios[:, :, 2]-1.)) < .02
        assert np.all(np.isfinite(b)) and np.array_equal(a[0], b[0])
        assert np.max(abs(b[-1]-b[0])) < .0001
        for index, (probe, sign) in enumerate(zip(data['ids'], (-1, 1))):
            near = np.linalg.norm(a[0]-a[0, probe], axis=1) < .074
            faces = data["triangles"]
            faces = faces[near[faces].all(1)]

            def normals(q):
                t = q[faces]
                return np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])

            before = normals(a[0])
            for mesh in b:
                assert np.min((before*normals(mesh)).sum(1)) > 0.
            for label, track in [('surface', a), ('volume', b)]:
                pull = sign*(track[183, :, 1] - a[0, :, 1])
                peak = pull[near].max()
                print(index, label, 'pull mm (center, peak)', round(1000*pull[probe], 2),
                      round(1000*peak, 2))
                if label == 'volume':
                    assert .012 < peak < .040 and pull[probe] > .7*peak
                    assert sign*(b[102, probe, 1]-b[0, probe, 1]) < -.002
        print("STUDY_OK: compression, coherent pull, release, local normals, positive J, volume drift")


if __name__ == "__main__":
    kernel_tests()
    if "--" in sys.argv and sys.argv[sys.argv.index("--")+1:]:
        study_tests(sys.argv[sys.argv.index("--")+1])
