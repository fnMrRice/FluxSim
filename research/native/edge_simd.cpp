// One translation unit per instruction set; solver.cpp owns the CPU/OS guard.
// Each interval of edge indices is a matching. Each SIMD lane is one constraint.
#include <immintrin.h>
#include <cmath>
#include <cstring>
#include <new>

namespace {
#if FLUX_ISA == 1 || FLUX_ISA == 8
#if FLUX_ISA == 1
#define ENTRY edges_sse2
#else
#define ENTRY edges_sse41
#endif
#define F(op) _mm_##op##_ps
using Q = __m128;
constexpr int width = 4;
#elif FLUX_ISA == 2
#define ENTRY edges_avx2
#define F(op) _mm256_##op##_ps
using Q = __m256;
constexpr int width = 8;
#elif FLUX_ISA == 4
#define ENTRY edges_avx512
#define F(op) _mm512_##op##_ps
using Q = __m512;
constexpr int width = 16;
#else
#error Set FLUX_ISA to 1 (SSE2), 8 (SSE4.1), 2 (AVX2) or 4 (AVX-512).
#endif

// Staging once per solve lets the iterations use one aligned load for all
// three coordinates and inverse mass, including at the final vertex.
struct alignas(16) Point { float x,y,z,w; };
struct Pack { Q x,y,z,w; };

#if FLUX_ISA == 4
// AVX-512F supports native scatter, so no block transposes are necessary.
__forceinline Pack gather(const Point* p, __m512i indices) noexcept {
    return {_mm512_i32gather_ps(indices, &p->x, 4), _mm512_i32gather_ps(indices, &p->y, 4),
            _mm512_i32gather_ps(indices, &p->z, 4), _mm512_i32gather_ps(indices, &p->w, 4)};
}
__forceinline void scatter(Point* p, __m512i indices, const Pack& v) noexcept {
    _mm512_i32scatter_ps(&p->x, indices, v.x, 4);
    _mm512_i32scatter_ps(&p->y, indices, v.y, 4);
    _mm512_i32scatter_ps(&p->z, indices, v.z, 4);
}
#else
// SSE2/SSE4.1 transpose four xyzw records. AVX2 performs two transposes
// in parallel, a lane of four in each half of a YMM register.
__forceinline Pack transpose(Q a, Q b, Q c, Q d) noexcept {
    const Q t0 = F(unpacklo)(a,b), t1 = F(unpackhi)(a,b);
    const Q t2 = F(unpacklo)(c,d), t3 = F(unpackhi)(c,d);
    return {F(shuffle)(t0,t2,0x44), F(shuffle)(t0,t2,0xee),
            F(shuffle)(t1,t3,0x44), F(shuffle)(t1,t3,0xee)};
}
__forceinline Q load_point(const Point* p, const int* e) noexcept {
    const __m128 a = _mm_load_ps(&p[e[0]].x);
#if FLUX_ISA == 2
    return _mm256_insertf128_ps(_mm256_castps128_ps256(a), _mm_load_ps(&p[e[8]].x), 1);
#else
    return a;
#endif
}
__forceinline void store_point(Point* p, const int* e, Q q) noexcept {
#if FLUX_ISA == 2
    _mm_store_ps(&p[e[0]].x, _mm256_castps256_ps128(q));
    _mm_store_ps(&p[e[8]].x, _mm256_extractf128_ps(q, 1));
#else
    _mm_store_ps(&p[e[0]].x, q);
#endif
}
__forceinline Pack gather(const Point* p, const int* e) noexcept {
    return transpose(load_point(p,e), load_point(p,e+2), load_point(p,e+4), load_point(p,e+6));
}
__forceinline void scatter(Point* p, const int* e, const Pack& v) noexcept {
    const Pack t = transpose(v.x,v.y,v.z,v.w);
    store_point(p,e,t.x); store_point(p,e+2,t.y);
    store_point(p,e+4,t.z); store_point(p,e+6,t.w);
}
__forceinline Q ordered(Q q) noexcept {
#if FLUX_ISA == 2
    // lane-wise unzipping leaves 64-bit pairs ordered 0,2,1,3.
    return _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(q), 0xd8));
#else
    return q;
#endif
}
#endif

__forceinline void project(Point* p, const int* edges, const float* params,
                           const float* rest, float* lam) noexcept {
    const Q c0 = F(loadu)(params), c1 = F(loadu)(params+width);
#if FLUX_ISA == 4
    const __m512i evens = _mm512_setr_epi32(0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30);
    const __m512i odds = _mm512_add_epi32(evens, _mm512_set1_epi32(1));
    const Q gain = _mm512_permutex2var_ps(c0,evens,c1);
    const Q alpha = _mm512_permutex2var_ps(c0,odds,c1);
    const __m512i lo = _mm512_loadu_si512(edges);
    const __m512i hi = _mm512_loadu_si512(edges+16);
    const auto ii = _mm512_slli_epi32(_mm512_permutex2var_epi32(lo,evens,hi),2);
    const auto jj = _mm512_slli_epi32(_mm512_permutex2var_epi32(lo,odds,hi),2);
#else
    const Q gain = ordered(F(shuffle)(c0,c1,0x88));
    const Q alpha = ordered(F(shuffle)(c0,c1,0xdd));
    const int* ii = edges;
    const int* jj = edges+1;
#endif
    Pack a = gather(p,ii), b = gather(p,jj);
    const Q dx = F(sub)(a.x,b.x), dy = F(sub)(a.y,b.y), dz = F(sub)(a.z,b.z);
    const Q len = F(sqrt)(F(add)(F(add)(F(mul)(dx,dx),F(mul)(dy,dy)),F(mul)(dz,dz)));
    const Q old = F(loadu)(lam), zero = F(setzero)(), eps = F(set1)(1.0e-8f);
    const Q residual = F(add)(F(sub)(len,F(loadu)(rest)), F(mul)(alpha,old));
    Q dl = F(mul)(F(sub)(zero,residual),gain);
#if FLUX_ISA == 4
    const auto mask = _mm512_cmp_ps_mask(len,eps,_CMP_GE_OQ) &
                      _mm512_cmp_ps_mask(gain,zero,_CMP_NEQ_OQ);
    dl = _mm512_maskz_mov_ps(static_cast<__mmask16>(mask),dl);
#elif FLUX_ISA == 2
    dl = F(and)(dl,F(and)(_mm256_cmp_ps(len,eps,_CMP_GE_OQ), _mm256_cmp_ps(gain,zero,_CMP_NEQ_OQ)));
#elif FLUX_ISA == 8
    dl = _mm_blendv_ps(zero,dl,_mm_and_ps(_mm_cmpge_ps(len,eps),_mm_cmpneq_ps(gain,zero)));
#else
    dl = _mm_and_ps(dl,_mm_and_ps(_mm_cmpge_ps(len,eps),_mm_cmpneq_ps(gain,zero)));
#endif
    F(storeu)(lam,F(add)(old,dl));
    const Q t = F(div)(dl,F(max)(len,eps));
    const Q x = F(mul)(t,dx), y = F(mul)(t,dy), z = F(mul)(t,dz);
    a.x = F(add)(a.x,F(mul)(a.w,x)); b.x = F(sub)(b.x,F(mul)(b.w,x));
    a.y = F(add)(a.y,F(mul)(a.w,y)); b.y = F(sub)(b.y,F(mul)(b.w,y));
    a.z = F(add)(a.z,F(mul)(a.w,z)); b.z = F(sub)(b.z,F(mul)(b.w,z));
    scatter(p,ii,a);
    scatter(p,jj,b);
}
} // namespace

int ENTRY(int n, int m, int steps, const int* edges, const float* w,
          float* x, const float* rest, const float* params, float* lam,
          int colors, const int* offsets) noexcept {
    Point* p = new(std::nothrow) Point[n];
    if (!p) return -4;
    for (int i=0; i<n; ++i)
        p[i] = {x[3*i], x[3*i+1], x[3*i+2], w[i]};
    std::memset(lam, 0, size_t(m)*sizeof(float));
    for (int k=0; k<steps; ++k) {
        for (int color=0; color<colors; ++color) {
            int e=offsets[color];
            const int end=offsets[color+1];
            for (; e<=end-width; e+=width)
                project(p,edges+2*e,params+2*e,rest+e,lam+e);
            // Never combine leftovers from different colors.
            for (; e<end; ++e) {
                const float gain=params[2*e];
                if (gain == 0.f) continue;
                Point& a=p[edges[2*e]];
                Point& b=p[edges[2*e+1]];
                const float dx=a.x-b.x, dy=a.y-b.y, dz=a.z-b.z;
                const float len=std::sqrt(dx*dx+dy*dy+dz*dz);
                if (len < 1.e-8f) continue;
                const float dl=-(len-rest[e]+params[2*e+1]*lam[e])*gain;
                lam[e]+=dl;
                const float t=dl/len, u=t*dx, v=t*dy, z=t*dz;
                a.x+=a.w*u; a.y+=a.w*v; a.z+=a.w*z;
                b.x-=b.w*u; b.y-=b.w*v; b.z-=b.w*z;
            }
        }
    }
    for (int i=0; i<n; ++i) {
        x[3*i]=p[i].x; x[3*i+1]=p[i].y; x[3*i+2]=p[i].z;
    }
    delete[] p;
    return 0;
}
