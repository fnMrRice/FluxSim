"""Run directly with NumPy or Blender --background --python."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fluxsim"))
from topology import build_constraints
sys.path.pop(0)


def check(n, edges, tris, quads):
    groups = build_constraints(n, edges, tris, quads)
    seen = set()
    for a in groups:
        assert a.shape == (len(a), 2) and a.dtype == np.intp
        assert np.all(a[:, 0] < a[:, 1]) and np.all(a >= 0) and np.all(a < n)
        assert a.tolist() == sorted(a.tolist())
        before = len(seen)
        seen.update(map(tuple, a))
        assert len(seen) == before + len(a)
    return tuple(set(map(tuple, a)) for a in groups)


def boundary(faces):
    return [(f[i - 1], f[i]) for f in faces for i in range(len(f))]


def run():
    assert check(0, [], [], []) == (set(), set(), set())
    assert check(5, [(1, 1), (2, 3), (3, 2)], [(1, 2, 2)], []) == ({(2, 3)}, set(), set())

    quads = [(i, i + 1, i + 4, i + 3) for i in (0, 1, 3, 4)]
    tris = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
    stretch, shear, bend = check(9, boundary(quads), tris, quads)
    assert len(stretch) == 12 and len(shear) == 8
    assert bend == {(0, 2), (3, 5), (6, 8), (0, 6), (1, 7), (2, 8)}
    quads[1] = quads[1][::-1]
    other = [t for a, b, c, d in quads for t in ((a, b, d), (b, c, d))]
    assert check(9, boundary(quads), other[::-1], quads) == (stretch, shear, bend)

    tris = [(0, 1, 2), (1, 0, 3)]
    assert check(4, boundary(tris), tris, [])[2] == {(2, 3)}
    tris.append((1, 0, 4))
    assert not check(5, boundary(tris), tris, [])[2]  # Three faces share one edge.
    quad = [(0, 1, 2, 3)]
    tris = [(0, 1, 4), (0, 1, 2), (2, 3, 0)]
    assert check(5, boundary(quad + tris[:1]), tris, quad)[2] == {(2, 4), (3, 4)}
    pentagon = [(0, 1, 2, 3, 4)]
    tris = [(0, 1, 2), (0, 2, 3), (0, 3, 4)]
    assert check(5, boundary(pentagon), tris, [])[1:] == ({(0, 2), (0, 3)}, set())
    edges = np.array([(90000, 99999), (1, 2)], dtype=np.int32)
    assert check(100000, edges, [], [])[0] == {(90000, 99999), (1, 2)}
    print("PASS topology: empty, degenerate, quad grid, winding, mixed, triangle, non-manifold, n-gon, int64")


if __name__ == "__main__":
    run()
