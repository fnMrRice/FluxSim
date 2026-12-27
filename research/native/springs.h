#pragma once

#include <algorithm>
#include <climits>
#include <cmath>

// One linearly implicit Hooke / dashpot step. x is the external-force
// prediction. Let G be the axial length Jacobian at x and S=sqrt(invMass).
// Solve for the mass-normalized correction u, then x_next=x+S*u:
//
//   (I + B^T B) u = -S G^T [h^2 k (L-L0) + h c (L-L_old)]
//   B = sqrt(h^2 k + h c) G S
//
// Each row acts on exactly two vertices. Freezing the axes for this step
// keeps the system SPD even for compressed springs. Equal/opposite axial
// impulses preserve linear and angular momentum on free components, even
// before CG converges. No geometric or velocity correction on fixed nodes.
namespace flux_spring_detail {

inline double inner(const float* a, const float* b, int size) noexcept {
    double sum = 0.0;
    for (int d = 0; d < size; ++d)
        sum += double(a[d]) * b[d];
    return sum;
}

inline void multiply(int size, int m, const int* pairs, const float* rows,
                     const float* p, float* result) noexcept {
    std::copy_n(p, size, result);
    for (int e = 0; e < m; ++e) {
        const int i = 3 * pairs[2*e], j = 3 * pairs[2*e+1];
        const float* a = rows + 6*e;
        const float dot = (a[0]*p[i] + a[1]*p[i+1] + a[2]*p[i+2])
                        - (a[3]*p[j] + a[4]*p[j+1] + a[5]*p[j+2]);
        for (int k = 0; k < 3; ++k) {
            result[i+k] += a[k] * dot;
            result[j+k] -= a[k+3] * dot;
        }
    }
}

} // namespace flux_spring_detail

// scratch: 13*n + 6*m floats used, no allocation or initialization required.
// Errors: -1 invalid dimensions/buffers, -2 topology, -3 material/coordinates,
// -4 numerical breakdown. x is only written once a full valid result exists.
extern "C" __declspec(dllexport) int flux_springs(
        int n, int m, int iterations, const int* pairs, const float* mobility,
        float* x, const float* old, const float* rest, const float* weights,
        float damping, float* scratch) noexcept {
    using namespace flux_spring_detail;
    if (n <= 0 || n > INT_MAX/32 || m < 0 || m > INT_MAX/8 || iterations < 1 ||
        !mobility || !x || !old || !scratch || (m && (!pairs || !rest || !weights)))
        return -1;
    if (!(damping >= 0.f && damping <= 1.f)) return -3;
    if (m == 0) return 0;

    const int size = 3*n;
    float* s = scratch;
    float* r = s + n;
    float* p = r + size;
    float* ap = p + size;
    float* u = ap + size;
    float* rows = u + size;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(mobility[i]) || mobility[i] < 0.f) return -3;
        s[i] = std::sqrt(mobility[i]);
    }
    for (int d = 0; d < size; ++d)
        if (!std::isfinite(x[d]) || !std::isfinite(old[d])) return -3;
    std::fill_n(r, size, 0.f);
    std::fill_n(u, size, 0.f);
    for (int e = 0; e < m; ++e) {
        const int i = pairs[2*e], j = pairs[2*e+1];
        if (unsigned(i) >= unsigned(n) || unsigned(j) >= unsigned(n) || i == j) return -2;
        const float k = weights[e];
        if (k < 0.f || rest[e] < 0.f || !std::isfinite(k) || !std::isfinite(rest[e]))
            return -3;
        float* row = rows + 6*e;
        const float w = mobility[i] + mobility[j];
        if (k == 0.f || w == 0.f) {
            std::fill_n(row, 6, 0.f);
            continue;
        }
        float dx[3], prev[3];
        for (int d = 0; d < 3; ++d) {
            dx[d] = x[3*i+d] - x[3*j+d];
            prev[d] = old[3*i+d] - old[3*j+d];
        }
        const float length = std::sqrt(dx[0]*dx[0] + dx[1]*dx[1] + dx[2]*dx[2]);
        const float before = std::sqrt(prev[0]*prev[0] + prev[1]*prev[1] + prev[2]*prev[2]);
        if (!std::isfinite(length) || !std::isfinite(before)) return -4;
        // If the prediction collapses, the previous edge still gives an axis.
        // If both are zero no rotationally invariant direction exists.
        const bool collapsed = length < 1.e-12f;
        const float axis_length = collapsed ? before : length;
        if (axis_length < 1.e-12f) {
            std::fill_n(row, 6, 0.f);
            continue;
        }
        // c = 2*zeta*sqrt(k_physical * reduced_mass), reduced_mass = 1/w.
        // Use the finite change in length: a rigid rotation has zero strain rate.
        const float hc = 2.f * damping * std::sqrt(k / w);
        const float scale = std::sqrt(k + hc);
        const float load = -(k*(length-rest[e]) + hc*(length-before));
        if (!std::isfinite(scale) || !std::isfinite(load)) return -4;
        for (int d = 0; d < 3; ++d) {
            const float axis = (collapsed ? prev[d] : dx[d]) / axis_length;
            row[d] = scale * s[i] * axis;
            row[3+d] = scale * s[j] * axis;
            r[3*i+d] += s[i] * (load * axis);
            r[3*j+d] -= s[j] * (load * axis);
        }
    }

    std::copy_n(r, size, p);
    double rr = inner(r, r, size);
    if (!std::isfinite(rr)) return -4;
    const double tolerance = rr * 1.e-10;
    for (int it = 0; it < iterations && rr > tolerance; ++it) {
        multiply(size, m, pairs, rows, p, ap);
        const double pap = inner(p, ap, size);
        if (!(pap > 0.) || !std::isfinite(pap)) return -4;
        const float alpha = float(rr / pap);
        for (int d = 0; d < size; ++d) {
            u[d] += alpha * p[d];
            r[d] -= alpha * ap[d];
        }
        const double next = inner(r, r, size);
        if (!std::isfinite(next)) return -4;
        if (next <= tolerance || it == iterations-1) break;
        const float beta = float(next / rr);
        for (int d = 0; d < size; ++d) p[d] = r[d] + beta * p[d];
        rr = next;
    }
    for (int i = 0; i < n; ++i) {
        for (int d = 3*i; d < 3*i+3; ++d) {
            u[d] = x[d] + s[i] * u[d];
            if (!std::isfinite(u[d])) return -4;
        }
    }
    std::copy_n(u, size, x);
    return 0;
}
