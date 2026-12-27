"""Shared integrator. Positions are world-space. All projections use the same edge coloring."""
import math
import numpy as np
from . import cpu
from .settings import IMPLICIT_ALGORITHMS


def make_backend(key, pairs, offsets, mobility, cpu_isa):
    if key in ('CUDA', 'WARP_CUDA', 'WGPU') and len(offsets) > 257:
        raise ValueError("顶点连接度过高，请改用 C++ CPU 或优化拓扑")
    if key == 'CPU':
        return cpu.Backend(pairs, offsets, mobility, cpu_isa)
    if key == 'WGPU':
        from . import webgpu_backend
        return webgpu_backend.Backend(pairs, offsets, mobility)
    if key == 'CUDA':
        from .compute import CudaEdges
        return CudaEdges(pairs, offsets, mobility)
    if key in ('WARP_CUDA', 'WARP_CPU'):
        from . import warp_backend
        return warp_backend.Backend(pairs, offsets, mobility, 'cuda:0' if key == 'WARP_CUDA' else 'cpu')
    raise ValueError("未知计算后端")


class Solver:
    def __init__(self, start, constraints):
        self.x = np.array(start, np.float32, order='C', copy=True)
        self.initial = self.x.copy()
        self.volume = None
        self.seam = None
        self.vel = np.zeros_like(self.x)
        self.target = self.x.copy()
        self._topology(constraints)

    def _topology(self, constraints):
        pairs = np.ascontiguousarray(np.concatenate(constraints), np.int32)
        order, self.offsets = cpu.ordering(len(self.x), pairs)
        self.pairs = pairs[order]
        self.i, self.j = self.pairs.T
        self.types = np.repeat(np.arange(3, dtype=np.int32), list(map(len, constraints)))[order]
        self.rest = self.lengths(self.initial)
        self.history = None
        self.light = False
        self.structural = None
        self.map_key = self.backend = self.backend_key = self.coeff_key = None

    def remesh(self, parents, constraints, s):
        # Newly freed sectors inherit the exact previous deformation and motion.
        self.x, self.vel = self.x[parents], self.vel[parents]
        self.initial, self.target = self.initial[parents], self.target[parents]
        self._topology(constraints)
        self.set_weights(self.pin[parents], self.hardness[parents])
        self.seam.bind(self)
        self.configure(s)

    def lengths(self, x):
        d = x[self.i] - x[self.j]
        return np.sqrt(np.einsum('ij,ij->i', d, d))

    def set_weights(self, pin, hardness):
        self.pin = np.clip(np.array(pin, np.float32), 0., 1.)
        self.free = self.pin < .99999
        self.mobility = np.where(self.free, 1. - self.pin, 0.).astype(np.float32)
        self.hardness = np.array(hardness, np.float32)
        self.map_key = self.backend_key = self.coeff_key = None

    def configure(self, s):
        light = s.algorithm == 'VERLET'
        if self.light != light:
            self.light = light
            self.history = self.backend_key = self.coeff_key = None
            if light and self.structural is None:
                ids = np.flatnonzero(self.types == 0)
                order, self.light_offsets = cpu.ordering(len(self.x), self.pairs[ids])
                self.structural = ids[order]
                self.light_pairs = self.pairs[self.structural]
                self.light_rest = self.rest[self.structural]
        if s.algorithm == 'FEM':
            self.backend = self.backend_key = None
        elif s.algorithm in IMPLICIT_ALGORITHMS:
            if self.backend_key is None or getattr(self.backend, 'algorithm', None) != s.algorithm:
                self.backend = cpu.Implicit(s.algorithm, self.pairs, self.mobility)
                self.backend_key = 'CPU'
        elif (s.backend != self.backend_key or isinstance(self.backend, cpu.Implicit) or
              (s.backend == 'CPU' and s.cpu_isa != self.backend.request)):
            # Keep the previous backend intact until the requested one is ready.
            pairs, offsets = (self.light_pairs, self.light_offsets) if light else (self.pairs, self.offsets)
            self.backend = make_backend(s.backend, pairs, offsets, self.mobility, s.cpu_isa)
            self.backend_key = s.backend
        key = (s.soft_scale, s.hard_scale, s.pin_strength, s.follow_hz, s.max_offset)
        if self.map_key != key:
            t = 2. * self.hardness - 1.
            self.local = (s.soft_scale ** np.maximum(-t, 0.) *
                          s.hard_scale ** np.maximum(t, 0.)).astype(np.float32)
            self.edge_scale = np.sqrt(self.local[self.i] * self.local[self.j])
            self.w_sum = self.mobility[self.i] + self.mobility[self.j]
            spring = (math.tau * s.follow_hz) ** 2 * self.local
            tether = (math.tau * 8.)**2 * self.pin**2 / np.maximum(1.-self.pin, 1e-4)
            self.frequency2 = (spring + tether)[:, None]
            self.track = np.where(spring > 0., 1., self.pin)[:, None]
            self.limit = s.max_offset * self.mobility / np.sqrt(self.local)
            self.map_key = key
            self.coeff_key = None

    def coefficients(self, s, h):
        key = (s.algorithm, s.stretch, s.shear, s.bend, h)
        if self.coeff_key == key:
            return self.coeff
        base = np.asarray(key[1:4], np.float32)[self.types]
        # Scale the odds of stiffness, keeping both 0 and 1 meaningful.
        k = (base * self.edge_scale) / (1. + base * (self.edge_scale - 1.))
        if s.algorithm in IMPLICIT_ALGORITHMS:
            # Dimensionless k is converted to h² times physical spring stiffness
            # at unit free-node mass. The cap bounds conditioning at slider=1.
            scale = 10000. if s.algorithm == 'PD' else 2400.
            self.coeff = np.ascontiguousarray(scale*h*h*k / np.maximum(1.-k, .02), np.float32)
            self.coeff_key = key
            return self.coeff
        if s.algorithm in ('XPBD', 'XPBD_FEM'):
            alpha = (0.01 * (1. - k) / np.maximum(k, 1e-6) / h)**2
            gain = 1. / np.maximum(self.w_sum + alpha, 1e-8)
        else:
            alpha = np.zeros_like(k)
            gain = k / np.maximum(self.w_sum, 1e-8)
        gain[(self.w_sum == 0.) | (k <= 0.)] = 0.
        self.coeff = np.ascontiguousarray(np.column_stack((gain, alpha)), dtype=np.float32)
        if self.light:
            self.coeff = self.coeff[self.structural]
        self.coeff_key = key
        return self.coeff

    def kick(self, velocity):
        self.history = None
        self.vel += np.asarray(velocity, np.float32) * self.mobility[:, None]
        if self.volume is not None:
            self.volume.vel += np.asarray(velocity, np.float32) * self.volume.mobility[:, None]

    def reset(self, target):
        self.history = None
        self.x[:] = target
        self.target[:] = target
        self.vel.fill(0.)
        if self.volume is not None:
            self.volume.reset(self)

    def integrate(self, s, target, dt, acceleration, contact, steps):
        """Yield predicted positions before velocity reconstruction for coupled contacts."""
        self.configure(s)
        h = dt / steps
        decay = math.exp(-s.damping * h)
        coeff = self.coefficients(s, h) if self.backend else None
        # Implicit per-vertex spring. Weight=1 is a true kinematic boundary,
        # not a very stiff spring. Interpolate moving targets at substep rate.
        response = self.frequency2 * h**2
        response /= (1. + response)
        move = (target - self.target) / steps
        drift = move * ((1. - decay) * self.track) + acceleration * h**2
        previous = self.target
        new_rest = self.rest
        if self.backend and s.pose_rest > 0.:
            new_rest = self.lengths(target)
            if s.pose_rest < 1.:
                new_rest = self.rest + s.pose_rest * (new_rest - self.rest)
        solve_rest = new_rest
        iterations = s.iterations
        if self.light:
            solve_rest = self.light_rest if new_rest is self.rest else new_rest[self.structural]
            iterations = s.verlet_iterations
            drift = move * ((1. - decay) * self.track)
        x, vel = self.x, self.vel
        fixed = ~self.free
        for k in range(steps):
            goal = target if k == steps - 1 else previous + move * (k + 1)
            old = x.copy()
            if self.light:
                # Non-uniform position Verlet. Seed from the live velocity after
                # a switch, impulse or reset; retain projected positions thereafter.
                if self.history is None:
                    x += vel * (decay*h) + acceleration * (.5*h*h) + drift
                else:
                    prev_x, prev_h = self.history
                    x += (x-prev_x) * (decay*h/prev_h) + acceleration * (.5*h*(h+prev_h)) + drift
                self.history = old, h
            else:
                x += vel * (decay * h) + drift
            x += response * (goal - x)
            x[fixed] = goal[fixed]
            if isinstance(self.backend, cpu.Implicit):
                self.backend.solve(x, old, new_rest, coeff, s)
            elif self.backend:
                self.backend.solve(x, solve_rest, coeff, iterations)
            if self.volume is not None:
                self.volume.project(self, s, goal, h, decay, acceleration)
            if s.max_offset > 0.:
                delta = x - goal
                dist = np.sqrt(np.einsum('ij,ij->i', delta, delta))
                outside = dist > self.limit
                x[outside] = goal[outside] + delta[outside] * (
                    self.limit[outside] / dist[outside])[:, None]
            # Contacts take priority over soft travel limits, but never move pins.
            if contact is not None:
                contact.project(x, old, self.free, s.friction)
            yield old
            if self.seam is not None:
                self.seam.sample(x, new_rest, self.free, s, h)
            np.subtract(x, old, out=vel)
            vel /= h
        if not (np.isfinite(x).all() and np.isfinite(vel).all()):
            self.reset(target)
            raise ValueError("计算发散，已重置。请检查模型比例并提高子步数")
        self.target[:] = target
