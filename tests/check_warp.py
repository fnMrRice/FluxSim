"""Compare actual Warp CPU and available CUDA devices with a sequential reference."""

import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "build" / "warp_test_cache"
os.environ["WARP_CACHE_PATH"] = str(CACHE)
sys.path[:0] = [str(ROOT / "build" / "deps"), str(ROOT / "fluxsim")]
import warp as wp
from warp_backend import Backend
del sys.path[:2]

wp.config.kernel_cache_dir = str(CACHE)


def reference(x, pairs, weights, rest, coeff, iterations):
    x = x.copy()
    lam = np.zeros(len(pairs), np.float32)
    for _ in range(iterations):
        for e, (i, j) in enumerate(pairs):
            d = x[i] - x[j]
            length = np.linalg.norm(d)
            gain, alpha = coeff[e]
            if gain == 0 or length < 1.0e-8:
                continue
            dl = -(length - rest[e] + alpha * lam[e]) * gain
            lam[e] += dl
            delta = d * (dl / length)
            x[i] += weights[i] * delta
            x[j] -= weights[j] * delta
    return x


def check(device):
    rng = np.random.default_rng(872)
    n = 513
    # Multiple CUDA blocks, a trailing odd vertex, empty color and fixed points.
    first = np.arange(n - 1, dtype=np.int32)
    first = np.concatenate((first[::2], first[1::2]))
    pairs = np.column_stack((first, first + 1))
    offsets = np.array([0, 256, 256, n - 1], dtype=np.int32)
    weights = rng.random(n, dtype=np.float32)
    weights[::11] = 0
    engine = Backend(pairs, offsets, weights, device=device)
    for iters in (3, 3, 1, 5, 5, 0):
        pos = rng.random((n, 3), dtype=np.float32)
        pos[1] = pos[0]
        rest = rng.random(n - 1, dtype=np.float32)
        coeff = rng.random((n - 1, 2), dtype=np.float32)
        coeff[:, 0] *= .4
        coeff[1::7, 0] = 0
        expect = reference(pos, pairs, weights, rest, coeff, iters)
        initial = pos.copy()
        engine.solve(pos, rest, coeff, iters)
        np.testing.assert_allclose(pos, expect, rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(pos[weights == 0], initial[weights == 0])
        again = initial.copy()
        engine.solve(again, rest, coeff, iters)
        np.testing.assert_array_equal(again, pos)
    empty = Backend(pairs[:0], offsets[:1], weights, device=device)
    empty.solve(pos, rest[:0], coeff[:0], 2)
    np.testing.assert_array_equal(pos, initial)
    print(f"PASS {engine.name}: reference, new inputs, lambda reset, pins, empty graph")


if __name__ == "__main__":
    check("cpu")
    if wp.is_cuda_available():
        check("cuda:0")
