"""blender -b --factory-startup --python-exit-code 1 -P tests/check_webgpu.py"""

from pathlib import Path
import sys

import numpy as np

base = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(base / "build" / "deps"), str(base / "fluxsim")]
from webgpu_backend import Backend


def reference(x, rest, coeff, iterations):
    x = x.copy()
    lam = np.zeros_like(rest)
    for _ in range(iterations):
        for start, end in zip(offsets, offsets[1:]):
            for e in range(start, end):
                i, j = pairs[e]
                delta = x[i] - x[j]
                dist = np.linalg.norm(delta)
                gain, alpha = coeff[e]
                if dist < 1e-8 or gain == 0:
                    continue
                dl = -(dist - rest[e] + alpha * lam[e]) * gain
                lam[e] += dl
                v = delta * (dl / dist)
                x[i] += mobility[i] * v
                x[j] -= mobility[j] * v
    return x


rng = np.random.default_rng(183)
n = 517
src = rng.normal(size=(n, 3)).astype(np.float32)
src[0] = src[1]  # zero-length edge
mobility = rng.uniform(.3, 1, n).astype(np.float32)
mobility[::7] = 0
empty = Backend(np.empty((0, 2), np.int32), np.array([0], np.int32), mobility)
x = src.copy()
empty.solve(x, np.empty(0, np.float32), np.empty((0, 2), np.float32), 3)
np.testing.assert_array_equal(src, x)

segments = [np.arange(n - 1).reshape(-1, 2), np.arange(1, n).reshape(-1, 2),
            np.empty((0, 2)), rng.permutation(n)[:130].reshape(-1, 2)]
offsets = np.cumsum([0] + list(map(len, segments)), dtype=np.int32)
pairs = np.concatenate(segments).astype(np.int32)
gpu = Backend(pairs, offsets, mobility)
m = len(pairs)
errors = []
for alpha, iterations in ((0., 1), (.5, 5), (.5, 5), (0., 2)):
    rest = rng.uniform(.1, 2., m).astype(np.float32)
    coeff = np.zeros((m, 2), np.float32)
    coeff[:, 0] = .75 / np.maximum(.4, mobility[pairs].sum(axis=1) + alpha)
    coeff[:, 1] = alpha
    coeff[1::9, 0] = 0.
    expected = reference(src, rest, coeff, iterations)
    x = src.copy()
    gpu.solve(x, rest, coeff, iterations)
    np.testing.assert_allclose(x, expected, rtol=2e-5, atol=2e-5)
    np.testing.assert_array_equal(x[mobility == 0], src[mobility == 0])
    errors.append(float(np.abs(x - expected).max()))
print(f"WEBGPU_OK {gpu.name} vertices={n} edges={m} solves={len(errors)} max_error={max(errors):.3g}")
