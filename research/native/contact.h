// Two-sided point/facet self + mutual contacts. Shared C++ and CUDA code.
// A swept point is inserted once, by its midpoint, in a motion-sized grid.
// The query expands each triangle's swept bounds by the maximum midpoint
// offset at that level. Exact cell IDs disambiguate hash collisions.
#if defined(_MSC_VER) && !defined(__CUDACC__)
#include <algorithm>
#include <execution>
#include <intrin.h>
#define CT_PARALLEL
#endif

FN int ct_coord(float p, float side) {
#ifdef CT_PARALLEL
    // Truncate and correct negative fractional coordinates. Avoid scalar CRT
    // floorf and fmin/fmax calls for each axis of every queried cell range.
    float q = p / side;
    if (!(q < 1.e9f)) return 1000000000;
    if (q <= -1.e9f) return -1000000000;
    int cell = int(q);
    return cell - int(float(cell) > q);
#else
    return (int)fmaxf(-1.e9f, fminf(1.e9f, floorf(p / side)));
#endif
}

FN int ct_bucket(int x, int y, int z, int level, int mask) {
    unsigned h = ((unsigned)x * 73856093u) ^ ((unsigned)y * 19349663u)
               ^ ((unsigned)z * 83492791u) ^ ((unsigned)level * 2654435761u);
    return (int)((h ^ (h >> 16)) & (unsigned)mask);
}

KERNEL ct_insert(int n, V* x, V* old, float spacing, int mask,
                 int* heads, int* next, int* cells, int* active) {
#ifdef CT_PARALLEL
    // Shallow meshes often fit an exact dense grid in the existing hash
    // storage. This avoids empty hash probes and false bucket hits on CPU.
    int lx=1000000000, ly=lx, lz=lx, hx=-lx, hy=hx, hz=hx;
    bool dense = true;
#endif
    LOOP(i,n) {
        V d = x[i] - old[i], center = old[i] + d * .5f;
        float reach = fmaxf(fabsf(d.x), fmaxf(fabsf(d.y), fabsf(d.z)));
        int l = 0;
        float side = spacing;
        while (l < 6 && reach > side * .5f) { ++l; side *= 4.f; }
        int* key = cells + i*4;
        key[0] = ct_coord(center.x, side);
        key[1] = ct_coord(center.y, side);
        key[2] = ct_coord(center.z, side);
        key[3] = l;
#ifdef CT_PARALLEL
        if (l) dense = false;
        lx = std::min(lx,key[0]); hx = std::max(hx,key[0]);
        ly = std::min(ly,key[1]); hy = std::max(hy,key[1]);
        lz = std::min(lz,key[2]); hz = std::max(hz,key[2]);
#else
        if (l) exchange(active + l, 1);
        // One-based indices reserve 0 for the end of a chain.
        int bucket = l == 6 ? mask + 1 : ct_bucket(key[0],key[1],key[2],l,mask);
        next[i] = exchange(heads + bucket, i + 1);
#endif
    }
#ifdef CT_PARALLEL
    int dx = hx-lx+1, dy = hy-ly+1, dz = hz-lz+1;
    // Compare without multiplying potentially enormous world spans.
    if (dense && n > 0 && dx <= (mask+1)/dy/dz) {
        active[0] = -1; // no higher levels: reuse their flags as grid bounds
        active[1] = lx; active[2] = ly; active[3] = lz;
        active[4] = dx; active[5] = dy; active[6] = dz;
        for (int i = 0; i < n; ++i) {
            int* key = cells + i*4;
            int bucket = key[0]-lx + dx*(key[1]-ly + dy*(key[2]-lz));
            next[i] = exchange(heads + bucket, i+1);
        }
    } else {
        for (int i = 0; i < n; ++i) {
            int* key = cells + i*4;
            int l = key[3];
            if (l) active[l] = 1;
            int bucket = l == 6 ? mask + 1 : ct_bucket(key[0],key[1],key[2],l,mask);
            next[i] = exchange(heads + bucket, i+1);
        }
    }
#endif
}

#ifdef CT_PARALLEL
FN V ct_min(V a, V b) { return {a.x<b.x?a.x:b.x,a.y<b.y?a.y:b.y,a.z<b.z?a.z:b.z}; }
FN V ct_max(V a, V b) { return {a.x>b.x?a.x:b.x,a.y>b.y?a.y:b.y,a.z>b.z?a.z:b.z}; }
#else
FN V ct_min(V a, V b) { return {fminf(a.x,b.x),fminf(a.y,b.y),fminf(a.z,b.z)}; }
FN V ct_max(V a, V b) { return {fmaxf(a.x,b.x),fmaxf(a.y,b.y),fmaxf(a.z,b.z)}; }
#endif
FN V ct_lerp(V a, V b, float t) { return a + (b-a)*t; }
FN bool ct_inside(V w) { return w.x >= -1.e-6f && w.y >= -1.e-6f && w.z >= -1.e-6f; }

FN V ct_snap(V w) {
    // Roundoff-sized barycentrics must not add a full Jacobi contact count.
    if (w.x < 1.e-6f) w.x = 0.f;
    if (w.y < 1.e-6f) w.y = 0.f;
    if (w.z < 1.e-6f) w.z = 0.f;
    return w / (w.x+w.y+w.z);
}

FN V ct_plane(V p, V a, V b, V c) {
    V u = b-a, v = c-a, n = cross(u,v);
    float denom = dot(n,n);
    if (denom < 1.e-24f) return {-1.f,-1.f,-1.f};
    float t = dot(cross(p-a,v),n)/denom, s = dot(cross(u,p-a),n)/denom;
    return {1.f-t-s,t,s};
}

FN float ct_edge(V p, V a, V b) {
    V e = b-a;
    return fmaxf(0.f, fminf(1.f, dot(p-a,e)/fmaxf(dot(e,e),1.e-20f)));
}

FN V ct_closest(V p, V a, V b, V c) {
    V w = ct_plane(p,a,b,c);
    if (ct_inside(w)) return w;
    float ab = ct_edge(p,a,b), bc = ct_edge(p,b,c), ca = ct_edge(p,c,a);
    V u = p-ct_lerp(a,b,ab), v = p-ct_lerp(b,c,bc), t = p-ct_lerp(c,a,ca);
    float du = dot(u,u), dv = dot(v,v), dt = dot(t,t);
    if (du <= dv && du <= dt) return {1.f-ab,ab,0.f};
    if (dv <= dt) return {0.f,1.f-bc,bc};
    return {ca,0.f,1.f-ca};
}

struct CtState {
    V *x, *old;
    float *inv, *params;
    int *owner, *starts, *neighbors;
    Acc *delta;
    int *count;
#ifdef CT_PARALLEL
    bool parallel = false;
#endif
};

FN void ct_accum(const CtState& s, int i, float grad, V d) {
    if (grad != 0.f) {
#ifdef CT_PARALLEL
        if (s.parallel) {
            // Same 2^-40 integer reduction as the GPU. All worker threads
            // finish before ct_apply reads the totals.
            Acc* p = s.delta + i;
            V v = d * grad;
            _InterlockedExchangeAdd64((volatile __int64*)&p->x, (__int64)quantize(v.x));
            _InterlockedExchangeAdd64((volatile __int64*)&p->y, (__int64)quantize(v.y));
            _InterlockedExchangeAdd64((volatile __int64*)&p->z, (__int64)quantize(v.z));
            _InterlockedIncrement((volatile long*)(s.count + i));
            return;
        }
#endif
        add(s.delta + i, d * grad);
        add_int(s.count + i, 1);
    }
}

FN void ct_check(const CtState& s, int i, int a, int b, int c, V lower, V upper) {
    if (i == a || i == b || i == c) return;
    V *x = s.x, *old = s.old;
    V p = x[i];
#ifdef CT_PARALLEL
    V q = old[i];
    if ((p.x < lower.x && q.x < lower.x) || (p.x > upper.x && q.x > upper.x) ||
        (p.y < lower.y && q.y < lower.y) || (p.y > upper.y && q.y > upper.y) ||
        (p.z < lower.z && q.z < lower.z) || (p.z > upper.z && q.z > upper.z)) return;
#else
    V lo = ct_min(p,old[i]), hi = ct_max(p,old[i]);
    if (hi.x < lower.x || hi.y < lower.y || hi.z < lower.z ||
        lo.x > upper.x || lo.y > upper.y || lo.z > upper.z) return;
#endif
    const float *p0 = s.params + 4*s.owner[i], *p1 = s.params + 4*s.owner[a];
    if (p0 == p1) {
        if (!p0[2]) return;
        for (int k = s.starts[i]; k < s.starts[i+1]; ++k) {
            int j = s.neighbors[k];
            if (j == a || j == b || j == c) return;
        }
    } else if (!p0[3] || !p1[3]) return;

    V face = cross(x[b]-x[a],x[c]-x[a]);
    float area = norm(face);
    if (area < 1.e-12f) return;
    face = face / area;
    V prior = cross(old[b]-old[a],old[c]-old[a]);
    float before = dot(old[i]-old[a],prior) / fmaxf(norm(prior),1.e-12f);
    float now = dot(p-x[a],face), distance = p0[0]+p1[0];
    if (fabsf(now) >= distance && before*now >= 0.f) return;
    V w = ct_snap(ct_closest(p,x[a],x[b],x[c]));
    V diff = (p-x[a])*w.x + (p-x[b])*w.y + (p-x[c])*w.z;
    float gap = norm(diff);
    V n = face;
    if (gap > 1.e-7f) n = diff/gap;
    else if (fabsf(before) <= 1.e-7f) {
        // Consistent separation of exactly coincident layers, either winding.
        float axis = fabsf(n.x) >= fabsf(n.y) ? n.x : n.y;
        if (fabsf(n.z) > fabsf(axis)) axis = n.z;
        if ((i > a) != (axis > 0.f)) n = -n;
    } else if (before < 0.f) n = -n;

    // Signed sweep is exact for linearly translating planes, approximate for
    // rotation and deformation. Outside-face crossings use closest features.
    if (before*now < 0.f) {
        float t = before/(before-now);
        V hit = ct_plane(ct_lerp(old[i],p,t), ct_lerp(old[a],x[a],t),
                         ct_lerp(old[b],x[b],t), ct_lerp(old[c],x[c],t));
        if (ct_inside(hit)) {
            w = ct_snap(hit);
            n = before < 0.f ? -face : face;
            gap = -fabsf(now);
        }
    }
    if (gap >= distance) return;
    float wi = s.inv[i], wa = s.inv[a]*w.x, wb = s.inv[b]*w.y, wc = s.inv[c]*w.z;
    float denom = wi + wa*w.x + wb*w.y + wc*w.z;
    // Limit amplification when only a tiny fraction of the facet can move.
    denom = fmaxf(denom, fmaxf(wa,fmaxf(wb,wc))*.5f);
    if (denom <= 0.f) return;
    float depth = distance-gap;
    V rel = p-old[i] - ((x[a]-old[a])*w.x + (x[b]-old[b])*w.y + (x[c]-old[c])*w.z);
    V slip = rel-n*dot(rel,n);
    float friction = .5f*(p0[1]+p1[1]);
    float tang = fminf(1.f,friction*depth/fmaxf(norm(slip),1.e-12f));
    V corr = (n*depth-slip*tang)/denom;
    ct_accum(s,i,wi,corr);
    ct_accum(s,a,-wa,corr);
    ct_accum(s,b,-wb,corr);
    ct_accum(s,c,-wc,corr);
}

FN void ct_triangle(const CtState& s, int f, int nv, int* faces, float spacing,
                    float max_radius, int mask, int* heads, int* next, int* cells, int* active) {
    V *x = s.x, *old = s.old;
    int a = faces[3*f], b = faces[3*f+1], c = faces[3*f+2];
    float* prop = s.params + s.owner[a]*4;
    if (!prop[2] && !prop[3]) return;
    float r = prop[0] + max_radius;
    V pad = {r,r,r};
    V lo = ct_min(ct_min(x[a],old[a]),ct_min(ct_min(x[b],old[b]),ct_min(x[c],old[c]))) - pad;
    V hi = ct_max(ct_max(x[a],old[a]),ct_max(ct_max(x[b],old[b]),ct_max(x[c],old[c]))) + pad;
    float side = spacing;
    for (int l = 0; l < 6; ++l, side *= 4.f) {
        if (l && !active[l]) continue;
        float expand = .25001f*side;
        int ax = ct_coord(lo.x-expand,side), bx = ct_coord(hi.x+expand,side);
        int ay = ct_coord(lo.y-expand,side), by = ct_coord(hi.y+expand,side);
        int az = ct_coord(lo.z-expand,side), bz = ct_coord(hi.z+expand,side);
#ifdef CT_PARALLEL
        if (active[0] < 0) {
            const int dx = active[4], dy = active[5], dz = active[6];
            ax = std::max(0,ax-active[1]); bx = std::min(dx-1,bx-active[1]);
            ay = std::max(0,ay-active[2]); by = std::min(dy-1,by-active[2]);
            az = std::max(0,az-active[3]); bz = std::min(dz-1,bz-active[3]);
            for (int z = az; z <= bz; ++z)
            for (int y = ay; y <= by; ++y) {
                int row = dx*(y+dy*z);
                for (int u = ax; u <= bx; ++u)
                    for (int j = heads[row+u]; j; j = next[j-1])
                        ct_check(s,j-1,a,b,c,lo,hi);
            }
            return;
        }
#endif
        // Bound the number of cell visits even for giant triangles.
        if (float(bx-ax+1)*float(by-ay+1)*float(bz-az+1) > 256.f) {
            for (int i = 0; i < nv; ++i)
                if (cells[4*i+3] == l) ct_check(s,i,a,b,c,lo,hi);
            continue;
        }
        for (int u = ax; u <= bx; ++u)
        for (int v = ay; v <= by; ++v)
        for (int z = az; z <= bz; ++z) {
            int head = heads[ct_bucket(u,v,z,l,mask)];
            for (int k = 0; head && k < nv; ++k) {
                int i = head-1;
                head = next[i];
                int* cell = cells+4*i;
                if (cell[0] == u && cell[1] == v && cell[2] == z && cell[3] == l)
                    ct_check(s,i,a,b,c,lo,hi);
            }
        }
    }
    // Rare extreme displacements use a separate overflow list.
    int head = heads[mask+1];
    for (int k = 0; head && k < nv; ++k) {
        int i = head-1;
        head = next[i];
        ct_check(s,i,a,b,c,lo,hi);
    }
}

KERNEL ct_query(int n, int nv, V* x, V* old, float* inv, float* params, int* faces,
                int* owner, int* starts, int* neighbors, float spacing, float max_radius,
                int mask, int* heads, int* next, int* cells, int* active, Acc* delta, int* count) {
    CtState s = {x,old,inv,params,owner,starts,neighbors,delta,count};
#ifdef CT_PARALLEL
    if (n >= 1024) {
        // C++17 parallel algorithms use Windows' thread pool on MSVC; no
        // persistent workers, OpenMP runtime or additional DLL dependency.
        constexpr int max_blocks = 512;
        const int block = (n > max_blocks*64) ? (n+max_blocks-1)/max_blocks : 64;
        const int groups = (n + block - 1)/block;
        int ids[max_blocks];
        for (int i = 0; i < groups; ++i) ids[i] = i;
        s.parallel = true;
        std::for_each(std::execution::par, ids, ids+groups, [&](int id) noexcept {
            int end = (id+1)*block;
            if (end > n) end = n;
            for (int f = id*block; f < end; ++f)
                ct_triangle(s,f,nv,faces,spacing,max_radius,mask,heads,next,cells,active);
        });
        return;
    }
#endif
    LOOP(f,n) {
        ct_triangle(s,f,nv,faces,spacing,max_radius,mask,heads,next,cells,active);
    }
}

#undef CT_PARALLEL

KERNEL ct_apply(int n, V* x, Acc* delta, int* count) {
    LOOP(i,n) {
        if (count[i] > 0) x[i] = x[i] + value(delta[i])/float(count[i]);
    }
}
