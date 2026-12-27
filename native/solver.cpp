// FluxSim - single-precision constraint projection. C ABI, no Python or Blender headers.
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include "common.h"
#include "edges.h"
#include "volume.h"
#include "contact.h"
#include "projective.h"
#include "springs.h"
#ifdef _WIN32
#include <intrin.h>
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

// Compile this translation unit for x64's SSE2 baseline. Never enter one of
// the separately compiled kernels unless the OS also saves the required state.
static int detect_isa() noexcept {
    int regs[4];
    __cpuidex(regs, 0, 0);
    const int max_leaf = regs[0];
    if (max_leaf < 1) return 0;
    __cpuidex(regs, 1, 0);
    if (!(regs[3] & (1 << 26))) return 0;
    const unsigned features = unsigned(regs[2]);
    int mask = (features & (1u << 19)) ? 9 : 1; // SSE2, SSE4.1
    // /arch:AVX2 can generate FMA, BMI1/2 and LZCNT, as well as AVX2.
    constexpr unsigned prerequisites = (1u<<12) | (1u<<19) | (1u<<20) |
                                       (1u<<23) | (1u<<26) | (1u<<27) | (1u<<28);
    if (max_leaf < 7 || (features & prerequisites) != prerequisites) return mask;
    const auto xcr = _xgetbv(0);
    if ((xcr & 6) != 6) return mask; // XMM and YMM
    __cpuidex(regs, int(0x80000000u), 0);
    if (unsigned(regs[0]) < 0x80000001u) return mask;
    __cpuidex(regs, int(0x80000001u), 0);
    if (!(regs[2] & (1 << 5))) return mask;
    __cpuidex(regs, 7, 0);
    const unsigned ext = unsigned(regs[1]);
    constexpr unsigned avx2 = (1u<<3) | (1u<<5) | (1u<<8);
    if ((ext & avx2) != avx2) return mask;
    mask |= 2;
    // MSVC /arch:AVX512 permits F, DQ, CD, BW and VL.
    constexpr unsigned avx512 = (1u<<16) | (1u<<17) | (1u<<28) | (1u<<30) | (1u<<31);
    if ((xcr & 0xe6) == 0xe6 && (ext & avx512) == avx512) mask |= 4;
    return mask;
}

API int flux_cpu_caps() noexcept {
    static const int mask = detect_isa();
    return mask;
}

using Projection = int(int, int, int, const int*, const float*, float*, const float*,
                       const float*, float*, int, const int*) noexcept;
extern Projection edges_sse2, edges_sse41, edges_avx2, edges_avx512;

// The same coloring as the GPU path: every interval is a matching.
API int flux_project_simd(int isa, int n, int m, int steps, const int* edges,
                         const float* w, float* x, const float* rest, const float* params,
                         float* lam, int colors, const int* offsets) noexcept {
    if ((flux_cpu_caps() & isa) == 0) return -3;
    Projection* kernel;
    switch (isa) {
        case 1: kernel = edges_sse2; break;
        case 8: kernel = edges_sse41; break;
        case 2: kernel = edges_avx2; break;
        case 4: kernel = edges_avx512; break;
        default: return -3;
    }
    if (n <= 0 || n > INT_MAX/4 || m < 0 || m > INT_MAX/2 || steps <= 0 ||
        !edges || !w || !x || !rest || !params || !lam || colors < 0 || !offsets) return -1;
    if (offsets[0] != 0 || offsets[colors] != m) return -2;
    for (int k=0; k<colors; ++k)
        if (offsets[k+1] < offsets[k]) return -2;
    for (int i=0; i<2*m; ++i)
        if (unsigned(edges[i]) >= unsigned(n)) return -2;
    if (!m) return 0;
    return kernel(n, m, steps, edges, w, x, rest, params, lam, colors, offsets);
}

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
