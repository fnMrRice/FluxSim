// FluxSim - single-precision constraint projection. C ABI, no Python or Blender headers.
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include "common.h"
#include "edges.h"
#include "volume.h"
#include "contact.h"
#ifdef _WIN32
#include <intrin.h>
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

// Greedy edge coloring. Process only the overflow edges in the next 64-color pass.
// Each color is an independent matching: CUDA and WGSL need no atomics.
API int flux_colors(int n, int m, const int* edges, int* out) noexcept {
    if (n < 0 || m < 0 || !edges || !out) return -1;
    try {
        std::vector<uint64_t> used(n, 0);
        std::fill_n(out, m, -1);
        int top = -1;
        for (int base = 0; ; base += 64) {
            bool more = false;
            for (int e=0; e<m; ++e) {
                if (out[e] >= 0) continue;
                int i = edges[2*e], j = edges[2*e+1];
                if (i<0 || j<0 || i>=n || j>=n || i==j) return -2;
                uint64_t available = ~(used[i] | used[j]);
                if (!available) { more = true; continue; }
#ifdef _MSC_VER
                unsigned long bit;
                _BitScanForward64(&bit, available);
#else
                unsigned bit = __builtin_ctzll(available);
#endif
                uint64_t mask = uint64_t(1) << bit;
                used[i] |= mask; used[j] |= mask;
                top = std::max(top, out[e] = base + int(bit));
            }
            if (!more) break;
            std::fill(used.begin(), used.end(), uint64_t(0));
        }
        return top + 1;
    } catch (...) { return -3; }
}

// PBD: alpha=0, gain=k/(wi+wj). XPBD: alpha=compliance/h^2,
// gain=1/(wi+wj+alpha), lambda persists only during a single substep.
API int flux_project(int n, int m, int steps, const int* edges, const float* w,
                     float* x, const float* rest, const float* params, float* lam) noexcept {
    if (n <= 0 || m<0 || steps<=0 || !edges || !w || !x || !rest || !params || !lam) return -1;
    std::fill_n(lam, m, 0.0f);
    for (int k=0; k<steps; ++k) {
        for (int e=0; e<m; ++e) {
            const float gain = params[2*e];
            if (gain == 0.0f) continue;
            const int i=edges[2*e], j=edges[2*e+1];
            if (unsigned(i) >= unsigned(n) || unsigned(j) >= unsigned(n)) return -2;
            float *a=x+3*i, *b=x+3*j;
            const float dx=a[0]-b[0], dy=a[1]-b[1], dz=a[2]-b[2];
            const float length=std::sqrt(dx*dx+dy*dy+dz*dz);
            if (length<1e-8f) continue;
            const float dl=-(length-rest[e]+params[2*e+1]*lam[e])*gain;
            lam[e]+=dl;
            const float t=dl/length, u=t*dx, v=t*dy, z=t*dz;
            a[0]+=w[i]*u; a[1]+=w[i]*v; a[2]+=w[i]*z;
            b[0]-=w[j]*u; b[1]-=w[j]*v; b[2]-=w[j]*z;
        }
    }
    return 0;
}
