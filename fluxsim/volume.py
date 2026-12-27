"""Couple an animated surface to a tetrahedral solid with persistent interior DOFs."""
import numpy as np
from .tetmesh import TetMesh


class Volume:
    def __init__(self, initial, triangles, resolution, solver, device):
        self.grid = TetMesh(initial, triangles, resolution)
        self.resolution = resolution
        self.material_key = None
        self.configure(solver, device)
        self.reset(solver)

    def configure(self, solver, device):
        key = (device, id(solver.local), id(solver.mobility))
        if key == self.material_key:
            return
        g = self.grid
        if device.startswith('warp:'):
            from .fem import FEM
        else:
            from .native_fem import FEM
        self.mobility = np.clip(g.sample(solver.mobility), 0., 1.)
        self.fixed = self.mobility < 1.e-5
        self.kernel = FEM(g.rest, g.tets, self.mobility, g.sample(solver.local), device.removeprefix('warp:'))
        if device.startswith('warp:'):
            self.kernel.name = self.kernel.name.replace("· ", "· Warp ")
        self.frequency2 = g.sample(solver.frequency2[:, 0])[:, None]
        self.limit = g.sample(solver.limit)
        self.material_key = key

    def reset(self, solver):
        self.x = self.grid.sample(solver.x)
        self.vel = self.grid.sample(solver.vel)
        self.target = self.grid.sample(solver.target)

    def project(self, solver, s, goal, h, decay, acc):
        # Prescribe a moving reference via the same affine embedding as the boundary.
        # Interior nodes carry independent inertia; only the outer layer is resampled.
        g = self.grid
        target = g.sample(goal)
        old = self.x.copy()
        self.x += self.vel * (decay * h) + acc * (h*h)
        if s.follow_hz:
            self.x += (target - self.target) * (1.-decay)
        stiffness = self.frequency2 * (h*h)
        self.x += (target - self.x) * (stiffness / (1.+stiffness))
        # Separate rigid/animated motion from deformation. Reusing the same
        # boundary stencil in both directions prevents a local oscillation
        # from growing via two unrelated extrapolations on successive steps.
        motion = g.boundary_motion(solver.x - goal)
        self.x[g.boundary] = (target + motion)[g.boundary]
        self.x[self.fixed] = target[self.fixed]
        predicted = self.x.copy()
        self.kernel.project(self.x, target, h, s.young, s.poisson, s.density, s.fem_iterations)
        # Transfer only the FEM correction (not an interpolated surface position);
        # seams and surface features below the voxel pitch retain their detail.
        delta = g.boundary_correction(self.x - predicted)
        solver.x += delta * solver.mobility[:, None]
        if s.max_offset > 0.:
            diff = self.x - target
            d = np.sqrt(np.einsum('ij,ij->i', diff, diff))
            ids = d > self.limit
            self.x[ids] = target[ids] + diff[ids] * (self.limit[ids] / d[ids])[:, None]
        self.vel[:] = (self.x - old) / h
        self.target = target
