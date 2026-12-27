"""Fracture by engineering strain in the current cloth solution, not by seam gaps."""
import numpy as np


class Seam:
    """Display corners have stable indices for baking. Physics vertices split on demand.

    Before the first failure this is exactly the original, connected cloth, including
    bend constraints and contacts. After failure, a split sector inherits the old
    position and velocity; the next step sees the new material connectivity.
    """
    def __init__(self, mapping, initial, loops, counts, automatic):
        self.automatic = automatic
        self.mapping = mapping                   # display -> original
        self.initial = initial
        self.n = len(initial)
        self.sources = np.flatnonzero(np.bincount(mapping, minlength=self.n) > 1)
        if not len(self.sources):
            raise ValueError("请检查可撕裂的内部边")
        self.broken = np.zeros(self.n, bool)
        self.exposure = np.zeros(self.n, np.float32)
        self.strength = np.ones(self.n, np.float32)
        self._strain = None
        self.axis = np.zeros((self.n, 3), np.float32)
        self.version = 0
        self.count = self.applied = 0
        self.peak = 0.
        self.ids = mapping.copy()                # display -> current physics
        self.origin = np.arange(self.n, dtype=np.int32)  # current physics -> original
        if automatic:
            # All corners are unique on this display copy. Use material space
            # to classify the surrounding faces even on folded, rotating cloth.
            starts = np.cumsum(counts) - counts
            centers = np.add.reduceat(initial[mapping[loops]], starts, axis=0) / counts[:,None]
            self.radial = np.empty((len(mapping), 3), np.float32)
            self.radial[loops] = np.repeat(centers, counts, axis=0) - initial[mapping[loops]]

    def set_strength(self, weights):
        """Scale permitted strain per original junction, never per split corner."""
        factors = np.asarray(weights, dtype=np.float32)
        if factors.shape != (self.n,) or not np.isfinite(factors).all() or np.any(factors <= 0.):
            raise ValueError("撕裂强度需要为每个原始顶点提供一个有限正倍率")
        # A changed limit starts a new exposure interval only at affected points.
        self.exposure[factors != self.strength] = 0.
        self.strength[:] = factors
        self._strain = None

    def bind(self, solver):
        # Index the exact colored stretch constraints used by the active backend.
        # Each intact candidate retains its original vertex ID until rupture.
        eligible = np.zeros(len(solver.x), bool)
        eligible[self.sources] = ~self.broken[self.sources]
        ids = np.flatnonzero(solver.types == 0)
        edges = solver.pairs[ids]
        rows, sides = np.nonzero(eligible[edges])
        vertices = edges[rows, sides]
        order = vertices.argsort(kind='stable')
        self.edge_ids = ids[rows[order]]
        self.src = vertices[order]
        self.dst = edges[rows[order], 1 - sides[order]]
        self.candidates, self.start = np.unique(self.src, return_index=True)
        self._strain = None

    def sample(self, x, rest, free, s, h):
        if not len(self.src):
            self.peak = 0.
            return
        # Measure the constrained, post-contact surface. Translation, rigid
        # rotation, pure bending and compression alone cannot break a stitch.
        delta = x[self.src] - x[self.dst]
        length = np.sqrt(np.einsum('ij,ij->i', delta, delta))
        base = rest[self.edge_ids]
        stretch = np.divide(length, base, out=np.ones_like(length), where=base > 1.e-8)
        ids = self.candidates
        tensile = np.maximum.reduceat(stretch, self.start)
        active = free[ids] & ~self.broken[ids]
        self.peak = max(0., float(np.max(tensile, where=active, initial=1.)) - 1.)
        if self._strain != s.max_strain:
            # Scale engineering strain, not the rest length. Keep the former
            # scalar threshold's single rounding to float32 at unit strength.
            local = self.strength[ids].astype(np.float64)
            self._limit = (1. + (.01 * s.max_strain) * local).astype(np.float32)
            self._strain = s.max_strain
        loaded = active & (tensile > self._limit)
        self.exposure[ids[~loaded]] = 0.
        self.exposure[ids[loaded]] += h
        failed = ids[loaded & (self.exposure[ids] + 1.e-7 >= s.tear_delay)]
        if not len(failed):
            return
        if self.automatic:
            # One dominant tensile axis per junction. A regular grid under
            # horizontal tension opens vertically rather than detaching every face.
            best = np.zeros(self.n, np.float32)
            best[failed] = tensile[np.searchsorted(ids, failed)]
            matches = (best[self.src] > 0.) & (stretch == best[self.src])
            rows = np.flatnonzero(matches)
            first = rows[np.r_[True, np.diff(self.src[rows]) != 0]]
            other = self.origin[self.dst[first]]
            self.axis[failed] = self.initial[other] - self.initial[failed]
        self.broken[failed] = True
        self.count += len(failed)

    def commit(self, reset=False):
        """Return new -> old physics IDs. Rebuild at most once per coupled tick."""
        if reset:
            self.exposure.fill(0.)
            self.broken.fill(False)
            self.peak = self.count = self.applied = 0
            if len(self.origin) == self.n:
                return None
            self.ids[:] = self.mapping
            self.origin = np.arange(self.n, dtype=np.int32)
            self.version += 1
            return self.origin
        if self.count == 0 or self.count == self.applied:
            return None
        old_size = len(self.origin)
        fresh = self.broken.copy()
        fresh[self.origin[self.n:]] = False
        if self.automatic:
            # Each new crack splits its face fan into two sides. Keep the first
            # sector on the original ID and give the opposite side one new ID.
            added = np.flatnonzero(fresh).astype(np.int32)
            corners = np.flatnonzero(fresh[self.mapping])
            v = self.mapping[corners]
            d = np.einsum('ij,ij->i', self.radial[corners], self.axis[v])
            lo, hi = np.full(self.n, np.inf), np.full(self.n, -np.inf)
            np.minimum.at(lo, v, d)
            np.maximum.at(hi, v, d)
            middle = (lo[added] + hi[added]) * .5
            side = d > middle[np.searchsorted(added, v)]
            opposite = side != side[np.searchsorted(corners, v)]
            # A perfectly symmetric fan can have zero projected width.
            opposite |= (lo[v] == hi[v]) & (corners != v)
            self.ids[corners[opposite]] = old_size + np.searchsorted(added, v[opposite])
        else:
            corners = self.n + np.flatnonzero(fresh[self.mapping[self.n:]])
            added = self.mapping[corners]
            self.ids[corners] = old_size + np.arange(len(added))
        self.origin = np.concatenate((self.origin, added))
        self.version += 1
        self.applied = self.count
        return np.concatenate((np.arange(old_size, dtype=np.int32), added))
