#pragma once
#include <algorithm>
#include <climits>
#include <cmath>

// Distance-based Projective Dynamics for an already predicted configuration y.
// Solve for u = x - y, holding y constant through all local/global iterations:
//   min 1/2 u^T M u + 1/2 sum_e w_e ||D_e(y+u) - p_e||^2,  ||p_e|| = rest_e.
// w_e = h^2 k_e. The global operator M + D^T W D is SPD on the free subspace.
// Pins have zero displacement throughout. scratch is caller-owned (32*n floats).
extern "C" __declspec(dllexport) int flux_pd(
    int n, int m, int iterations, int cg_steps,
    const int* pairs, const float* mobility, float* x, const float* rest,
    const float* weights, float* scratch) noexcept {
    if (n <= 0 || n > INT_MAX/32 || m < 0 || m > INT_MAX/2 ||
        iterations <= 0 || cg_steps <= 0 || !mobility || !x || !scratch ||
        (m && (!pairs || !rest || !weights))) return -1;
    if (m == 0) return 0;

    const int dim = 3*n;
    float* mass = scratch;
    float* inv_diag = mass + n;
    float* u = inv_diag + n;
    float* r = u + dim;
    float* p = r + dim;
    float* ap = p + dim;
    float* z = ap + dim;

    for (int i = 0; i < n; ++i) {
        const float a = mobility[i];
        if (!(a >= 0.0f) || !std::isfinite(a)) return -2;
        mass[i] = inv_diag[i] = a > 0.f ? 1.f/a : 0.f;
    }
    for (int e = 0; e < m; ++e) {
        const int i = pairs[2*e], j = pairs[2*e+1];
        const float w = weights[e];
        if (unsigned(i) >= unsigned(n) || unsigned(j) >= unsigned(n) ||
            !std::isfinite(w) || w < 0.f || !std::isfinite(rest[e]) || rest[e] < 0.f)
            return -2;
        if (i == j) continue;
        inv_diag[i] += w;
        inv_diag[j] += w;
    }
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(inv_diag[i])) return -3;
        inv_diag[i] = mass[i] > 0.f ? 1.f/inv_diag[i] : 0.f;
    }
    std::fill_n(u, dim, 0.f);
    for (int outer = 0; outer < iterations; ++outer) {
        for (int i = 0; i < n; ++i) {
            const int k = 3*i;
            r[k]   = -mass[i] * u[k];
            r[k+1] = -mass[i] * u[k+1];
            r[k+2] = -mass[i] * u[k+2];
        }
        // Local projections and warm-start residual b - A u in one pass.
        // Difference coordinates avoid subtracting two large world positions
        // again after small displacements are applied.
        for (int e = 0; e < m; ++e) {
            const int a = 3*pairs[2*e], b = 3*pairs[2*e+1];
            const float w = weights[e];
            if (w == 0.f || a == b) continue;
            const float ex = x[a] - x[b], ey = x[a+1] - x[b+1], ez = x[a+2] - x[b+2];
            const float dx = ex + (u[a] - u[b]);
            const float dy = ey + (u[a+1] - u[b+1]);
            const float dz = ez + (u[a+2] - u[b+2]);
            const float len = std::sqrt(dx*dx + dy*dy + dz*dz);
            float fx, fy, fz;
            if (len > 1.e-12f) {
                const float factor = w * ((rest[e] - len) / len);
                fx = factor * dx;
                fy = factor * dy;
                fz = factor * dz;
            } else {
                // At coincidence every direction is a closest point on the
                // rest sphere. Prefer the predicted edge, then a fixed axis.
                const float d = std::sqrt(ex*ex + ey*ey + ez*ez);
                const float scale = d > 1.e-12f ? rest[e]/d : 0.f;
                fx = w * ((scale > 0.f ? ex*scale : rest[e]) - dx);
                fy = w * (ey*scale - dy);
                fz = w * (ez*scale - dz);
            }
            r[a] += fx; r[a+1] += fy; r[a+2] += fz;
            r[b] -= fx; r[b+1] -= fy; r[b+2] -= fz;
        }

        // Jacobi-preconditioned CG on the three interleaved coordinates.
        // The zero preconditioner at pins eliminates their equations and
        // keeps all search directions exactly zero at those nodes.
        double rz = 0.;
        for (int i = 0; i < n; ++i) {
            const int k = 3*i;
            const float d = inv_diag[i];
            p[k]   = d*r[k];
            p[k+1] = d*r[k+1];
            p[k+2] = d*r[k+2];
            rz += double(r[k])*p[k] + double(r[k+1])*p[k+1] + double(r[k+2])*p[k+2];
        }
        if (!std::isfinite(rz)) return -3;
        if (rz <= 1.e-30) break;
        const double tol = std::max(1.e-30, rz * 1.e-10);
        for (int it = 0; it < cg_steps; ++it) {
            for (int i = 0; i < n; ++i) {
                const int k = 3*i;
                ap[k]   = mass[i]*p[k];
                ap[k+1] = mass[i]*p[k+1];
                ap[k+2] = mass[i]*p[k+2];
            }
            // Matrix-free sparse Laplacian; same weights for all coordinates.
            for (int e = 0; e < m; ++e) {
                const int a = 3*pairs[2*e], b = 3*pairs[2*e+1];
                const float w = weights[e];
                const float dx = w * (p[a] - p[b]);
                const float dy = w * (p[a+1] - p[b+1]);
                const float dz = w * (p[a+2] - p[b+2]);
                ap[a] += dx; ap[a+1] += dy; ap[a+2] += dz;
                ap[b] -= dx; ap[b+1] -= dy; ap[b+2] -= dz;
            }
            double pap = 0.;
            for (int k = 0; k < dim; k += 3)
                pap += double(p[k])*ap[k] + double(p[k+1])*ap[k+1] + double(p[k+2])*ap[k+2];
            if (!std::isfinite(pap) || pap <= 0.) return -3;
            const float alpha = float(rz/pap);
            for (int k = 0; k < dim; ++k) {
                u[k] += alpha*p[k];
                r[k] -= alpha*ap[k];
            }
            double next = 0.;
            for (int i = 0; i < n; ++i) {
                const int k = 3*i;
                const float d = inv_diag[i];
                z[k]   = d*r[k];
                z[k+1] = d*r[k+1];
                z[k+2] = d*r[k+2];
                next += double(r[k])*z[k] + double(r[k+1])*z[k+1] + double(r[k+2])*z[k+2];
            }
            if (!std::isfinite(next)) return -3;
            if (next <= tol) break;
            const float beta = float(next/rz);
            for (int k = 0; k < dim; ++k) p[k] = z[k] + beta*p[k];
            rz = next;
        }
    }
    for (int k = 0; k < dim; ++k)
        if (!std::isfinite(x[k] + u[k])) return -3;
    for (int k = 0; k < dim; ++k) x[k] += u[k];
    return 0;
}
