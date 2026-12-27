"""Reversible pre-split cloth, irreversible weld failures within one run."""
import numpy as np


class Seam:
    """Each split fan represents a stitch until all its sector copies separate.

    Measure the strain required to close the gap left by the predicted motion
    and contact solve, then enforce the surviving welds exactly. Copies of one
    source vertex inherit identical weights, so averaging conserves momentum.
    """
    def __init__(self, mapping, initial, edges):
        self.mapping = mapping
        n = int(mapping.max()) + 1
        count = np.bincount(mapping, minlength=n)
        self.sources = np.flatnonzero(count > 1)
        if not len(self.sources):
            raise ValueError("请标记一条连续的可撕边")
        self.indices = np.flatnonzero(count[mapping] > 1)
        self.indices = self.indices[np.argsort(mapping[self.indices], kind='stable')]
        self.sizes = count[self.sources]
        self.offsets = np.r_[0, np.cumsum(self.sizes)[:-1]]
        self.fan = np.repeat(np.arange(len(self.sources)), self.sizes)
        self.representatives = self.indices[self.offsets]
        # Physical scale is the average one-ring edge length of the original point.
        lengths = np.linalg.norm(initial[edges[:,0]] - initial[edges[:,1]], axis=1)
        per_vertex = np.bincount(edges.ravel(), np.repeat(lengths, 2), minlength=n)
        degree = np.bincount(edges.ravel(), minlength=n)
        self.scale = (per_vertex[self.sources] / np.maximum(1, degree[self.sources])).astype(np.float32)
        if (self.scale < 1.e-8).any():
            raise ValueError("可撕边包含零长度邻域，请先清理网格")
        if self.sizes.max() > 32:
            raise ValueError("单个顶点的撕裂分支过多，请简化标记")
        # Suppress contact across coincident, unbroken stitches. After breakage
        # the next frame refits a contact graph without those exclusions.
        pair_blocks, group_ids = [], []
        for size in np.unique(self.sizes):
            which = np.flatnonzero(self.sizes == size)
            a,b = np.triu_indices(int(size),1)
            pair_blocks.append(self.indices[(self.offsets[which,None,None] +
                                            np.stack((a,b),axis=-1))].reshape(-1,2))
            group_ids.append(np.repeat(which,len(a)))
        self.exclusions = np.concatenate(pair_blocks).astype(np.int32)
        self.owners = np.concatenate(group_ids)
        self.broken = np.zeros(len(self.sources),bool)
        self.exposure = np.zeros(len(self.sources),np.float32)
        self.version = 0
        self.count = 0
        self.peak = 0.

    def reset(self):
        self.broken.fill(False)
        self.exposure.fill(0.)
        self.count = 0
        self.peak = 0.
        self.version += 1

    def adjacency(self, edges):
        return np.concatenate((edges, self.exclusions[~self.broken[self.owners]]))

    def project(self, x, mobility, s, h):
        if self.count == len(self.sources):
            self.peak = 0.
            return
        points = x[self.indices]
        centers = np.add.reduceat(points,self.offsets,axis=0) / self.sizes[:,None]
        delta = points - centers[self.fan]
        deviation = np.sqrt(np.einsum('ij,ij->i',delta,delta))
        strain = 2. * np.maximum.reduceat(deviation,self.offsets) / self.scale
        free = mobility[self.representatives] > 0.
        loaded = (strain >= s.tear_threshold) & ~self.broken & free
        self.peak = float(np.max(np.where(self.broken, 0., strain)))
        self.exposure[~loaded] = 0.
        self.exposure[loaded] += h
        failed = loaded & (self.exposure + 1.e-7 >= s.tear_delay)
        if failed.any():
            self.broken[failed] = True
            self.count = int(self.broken.sum())
            self.version += 1
        closed = (free & ~self.broken)[self.fan]
        x[self.indices[closed]] = centers[self.fan[closed]]
