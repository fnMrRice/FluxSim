// Double precision tetrahedral XPBD. SI units, column vectors, displacement DOFs.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace {
struct Vec {
    double x, y, z;
    Vec operator+(Vec v) const { return {x+v.x, y+v.y, z+v.z}; }
    Vec operator-(Vec v) const { return {x-v.x, y-v.y, z-v.z}; }
    Vec operator*(double k) const { return {x*k, y*k, z*k}; }
    bool valid() const { return std::isfinite(x) && std::isfinite(y) && std::isfinite(z); }
};

inline Vec read(const double* src) { return {src[0], src[1], src[2]}; }
inline void write_vec(double* dst, Vec v) { dst[0]=v.x; dst[1]=v.y; dst[2]=v.z; }
inline double dot(Vec a, Vec b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline Vec cross(Vec a, Vec b) {
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}
struct Mat {
    Vec a, b, c;
    Vec operator*(Vec v) const { return a*v.x + b*v.y + c*v.z; }
    Mat cof() const { return {cross(b,c), cross(c,a), cross(a,b)}; }
    double det() const { return dot(a, cross(b,c)); }
};

// Unilateral local-space ceiling: u.z <= plane. Store the XPBD multiplier
// multiplied by inverse mass, in metres. Pulling the ceiling away must never
// tow a node or inhibit tangential slip.
struct Contact {
    int node;
    double plane, weight, correction;
    void project(Vec* u) {
        // Remove the previous normal impulse before computing the new clamped
        // multiplier. weight = w / (w + 1/(k h^2)), where w = inverse mass.
        const double free_z = u[node].z - correction;
        correction = std::min(0., (plane - free_z)*weight);
        u[node].z = free_z + correction;
    }
};

struct Element {
    int id[4];
    Vec g1, g2, g3;  // Material gradients of the linear nodal basis functions.
    double volume, alpha_s, alpha_v, limit2;
    double lambda_s, lambda_v;

    Mat gradient(const Vec* u) const {
        const Vec p = u[id[0]], a = u[id[1]]-p, b = u[id[2]]-p, c = u[id[3]]-p;
        // F = I + grad(u) is exactly I for a stationary or translated mesh.
        return {Vec{1,0,0}+a*g1.x+b*g2.x+c*g3.x,
                Vec{0,1,0}+a*g1.y+b*g2.y+c*g3.y,
                Vec{0,0,1}+a*g1.z+b*g2.z+c*g3.z};
    }

    // W = mu ||dev(E)||^2 + K/2 (J-1)^2, E = (F^T F - I)/2.
    // Solve shear and volume together rather than undoing one with the other.
    bool project(Vec* u, const double* inv_mass) {
        const Mat F = gradient(u), C = F.cof();
        const double J = dot(F.a, C.a);
        const double xx = dot(F.a,F.a), yy = dot(F.b,F.b), zz = dot(F.c,F.c);
        const double mean = (xx+yy+zz)/3.;
        const double xy = .5*dot(F.a,F.b), xz = .5*dot(F.a,F.c), yz = .5*dot(F.b,F.c);
        const Mat D{{.5*(xx-mean),xy,xz}, {xy,.5*(yy-mean),yz}, {xz,yz,.5*(zz-mean)}};
        const double shear = std::sqrt(dot(D.a,D.a)+dot(D.b,D.b)+dot(D.c,D.c));
        if (!std::isfinite(shear) || !std::isfinite(J)) return false;
        if (shear == 0. && J == 1. && lambda_s == 0. && lambda_v == 0.) return true;

        const double inv = 1./std::max(shear, 1.e-12);
        const Mat S{(F*D.a)*inv, (F*D.b)*inv, (F*D.c)*inv};
        Vec s[4] = {{}, S*g1, S*g2, S*g3};
        Vec v[4] = {{}, C*g1, C*g2, C*g3};
        s[0] = Vec{}-s[1]-s[2]-s[3];
        v[0] = Vec{}-v[1]-v[2]-v[3];
        double a = alpha_s, b = 0., vv = 0.;
        for (int k=0; k<4; ++k) {
            const double w = inv_mass[id[k]];
            a += w*dot(s[k],s[k]);
            b += w*dot(s[k],v[k]);
            vv += w*dot(v[k],v[k]);
        }
        const double c = vv + alpha_v;
        const double det = std::max(a*c-b*b, 1.e-12*a*c);
        const double rs = -shear - alpha_s*lambda_s, rv = 1.-J - alpha_v*lambda_v;
        const double ds = (c*rs - b*rv)/det, dv = (a*rv - b*rs)/det;
        if (!std::isfinite(ds) || !std::isfinite(dv)) return false;
        // Unilateral signed-volume guard, separate from the elastic multiplier.
        const double extra = vv > 0. ? std::max(0., (.08-J-b*ds-vv*dv)/vv) : 0.;
        Vec corr[4];
        double peak2 = 0.;
        for (int k=0; k<4; ++k) {
            corr[k] = (s[k]*ds + v[k]*(dv+extra))*inv_mass[id[k]];
            peak2 = std::max(peak2, dot(corr[k],corr[k]));
        }
        // Limit the entire block, not individual nodes; conserve momentum.
        const double scale = peak2 > limit2 ? std::sqrt(limit2/peak2) : 1.;
        lambda_s += scale*ds;
        lambda_v += scale*dv;
        for (int k=0; k<4; ++k) u[id[k]] = u[id[k]] + corr[k]*scale;
        return true;
    }
};

bool measure(const std::vector<Element>& elems, const Vec* u, double volume0, double* row) {
    double lo = std::numeric_limits<double>::infinity(), hi = -lo, sum = 0.;
    for (const auto& e : elems) {
        const double j = e.gradient(u).det();
        if (!std::isfinite(j)) return false;
        lo = std::min(lo, j);
        hi = std::max(hi, j);
        sum += j*e.volume;
    }
    row[0] = lo; row[1] = hi; row[2] = sum/volume0;
    return std::isfinite(row[2]);
}
} // namespace

#ifdef _WIN32
#define TISSUE_API __declspec(dllexport)
#else
#define TISSUE_API
#endif

// Inputs are contiguous C arrays. dt is seconds *per frame*. out[frames,n,3]
// contains absolute positions. stats[frames,3] = min J, max J, total V/V0.
// 0 success, >0 first failed frame (1-based), <0 invalid input or allocation.
static int solve(
    int n, int nt, int frames, int substeps, int iterations,
    double dt, double density, double drag,
    const double* rest, const int* tets, const double* mu, const double* bulk,
    const int* fixed, const double* accel, const double* targets,
    const double* stiffness, double* out, double* stats, double* state,
    bool unilateral) noexcept try {
    if (n < 4 || nt < 1 || frames < 1 || substeps < 1 || iterations < 1 ||
        !std::isfinite(dt) || dt <= 0. || !std::isfinite(density) || density <= 0. ||
        !std::isfinite(drag) || drag < 0. || !rest || !tets || !mu || !bulk ||
        !fixed || !accel || !targets || !stiffness || !out || !stats) return -1;
    const size_t count = size_t(n)*frames;
    if (count > std::numeric_limits<size_t>::max()/(3*sizeof(double))) return -1;
    const double h = dt/substeps, hh = h*h, decay = std::exp(-drag*h);
    if (!(hh > 0.) || !std::isfinite(hh)) return -1;
    for (int i=0; i<frames; ++i)
        if (!read(accel+3*size_t(i)).valid()) return -2;
    for (size_t i=0; i<count; ++i)
        if (!read(targets+3*i).valid() || !std::isfinite(stiffness[i]) ||
            stiffness[i] < 0.) return -2;

    std::vector<Vec> ref(n), u(n), prev(n), vel(n);
    std::vector<double> mass(n), inv_mass(n);
    std::vector<Contact> contacts;
    if (unilateral) contacts.reserve(n);
    std::vector<Element> elems;
    elems.reserve(nt);
    for (int i=0; i<n; ++i) {
        ref[i] = read(rest + 3*size_t(i));
        if (!ref[i].valid() || (fixed[i]!=0 && fixed[i]!=1)) return -2;
    }
    double volume0 = 0.;
    for (int t=0; t<nt; ++t) {
        const int* id = tets + 4*size_t(t);
        for (int k=0; k<4; ++k) if (id[k]<0 || id[k]>=n) return -3;
        const Vec p = ref[id[0]];
        const Mat m{ref[id[1]]-p, ref[id[2]]-p, ref[id[3]]-p};
        const double det = m.det(), V = std::abs(det)/6.;
        const double size2 = std::max({dot(m.a,m.a),dot(m.b,m.b),dot(m.c,m.c)});
        if (!std::isfinite(det) || std::abs(det)<=1.e-10*size2*std::sqrt(size2)) return -4;
        if (!std::isfinite(mu[t]) || !std::isfinite(bulk[t]) ||
            mu[t] <= 0. || bulk[t] <= 0.) return -5;
        const double as = 1./(2.*mu[t]*V*hh), av = 1./(bulk[t]*V*hh);
        if (!std::isfinite(as) || !std::isfinite(av) || as <= 0. || av <= 0.) return -5;
        const Mat cof = m.cof();
        const double inv = 1./det;
        elems.push_back({{id[0],id[1],id[2],id[3]},cof.a*inv,cof.b*inv,cof.c*inv,
                         V,as,av,.35*.35*size2,0.,0.});
        volume0 += V;
        for (int k=0; k<4; ++k) mass[id[k]] += density*V*.25;
    }
    if (!std::isfinite(volume0) || volume0 <= 0.) return -4;
    for (int i=0; i<n; ++i)
        if (!std::isfinite(mass[i]) || (!fixed[i] && mass[i]<=0.)) return -6;

    const size_t stride = size_t(n)*3;
    if (state) {
        for (int i=0; i<n; ++i) {
            const size_t d = 3*size_t(i);
            u[i] = read(state+d);
            vel[i] = read(state+stride+d);
            const Vec pos = ref[i]+u[i];
            if (!u[i].valid() || !vel[i].valid() || !pos.valid()) return -2;
            if (fixed[i] && (u[i].x || u[i].y || u[i].z ||
                             vel[i].x || vel[i].y || vel[i].z)) return -2;
            write_vec(out+d, pos);
        }
        if (!measure(elems,u.data(),volume0,stats) || stats[0]<.02) return -2;
    } else {
        std::copy_n(rest, stride, out);
        stats[0]=stats[1]=stats[2]=1.;
    }
    for (int f=1; f<frames; ++f) {
        const size_t base = size_t(f)*n;
        double* row = stats + size_t(f)*3;
        const Vec a0 = read(accel + 3*size_t(f-1)), a1 = read(accel + 3*size_t(f));
        for (int step=0; step<substeps; ++step) {
            row[0]=row[1]=row[2]=std::numeric_limits<double>::quiet_NaN();
            const double t = (step+.5)/substeps;
            const Vec gravity = a0*(1.-t)+a1*t;
            prev = u;
            contacts.clear();
            for (int i=0; i<n; ++i) {
                if (fixed[i]) continue;
                const size_t b=base+i, a=b-n;
                // Interpolate k*target, never an inactive pad's position.
                const double ka=hh*(1.-t)*stiffness[a], kb=hh*t*stiffness[b];
                const double m=mass[i]+ka+kb;
                if (!(m > 0.) || !std::isfinite(m)) return f+1;
                const Vec pred = prev[i] + vel[i]*(h*decay) + gravity*hh;
                const Vec ga = read(targets+3*a)-ref[i], gb = read(targets+3*b)-ref[i];
                if (unilateral && ka+kb > 0.) {
                    u[i] = pred;
                    inv_mass[i] = 1./mass[i];
                    const double plane = (ga.z*ka + gb.z*kb)/(ka+kb);
                    if (!std::isfinite(plane)) return f+1;
                    contacts.push_back({i,plane,(ka+kb)/m,0.});
                    contacts.back().project(u.data());
                } else {
                    // Eliminate the bilateral linear XPBD target exactly:
                    // compliance 1/k adds h^2 k to the diagonal mass in *all*
                    // subsequent projections.
                    inv_mass[i] = 1./m;
                    u[i] = (pred*mass[i] + ga*ka + gb*kb)*inv_mass[i];
                }
            }
            // Multipliers belong to one substep. Alternate forward and reverse
            // sweeps to reduce directional bias. Repeat the same order every
            // substep: alternating by *frame* makes a held pose visibly buzz.
            for (auto& e : elems) e.lambda_s=e.lambda_v=0.;
            for (int it=0; it<iterations; ++it) {
                const bool reverse = (it & 1) != 0;
                for (int r=0; r<nt; ++r)
                    if (!elems[reverse ? nt-1-r : r].project(u.data(), inv_mass.data()))
                        return f+1;
                for (auto& contact : contacts) contact.project(u.data());
            }
            // A later neighbour can still invalidate a cell after its solve.
            // Backtrack from the last accepted configuration, never export
            // inverted elements or skip a failed frame.
            if (!measure(elems,u.data(),volume0,row)) return f+1;
            for (int retry=0; row[0]<.02 && retry<16; ++retry) {
                for (int i=0; i<n; ++i) u[i]=(prev[i]+u[i])*.5;
                if (!measure(elems,u.data(),volume0,row)) return f+1;
            }
            if (row[0]<.02) return f+1;
            for (int i=0; i<n; ++i) {
                vel[i]=(u[i]-prev[i])*(1./h);
                if (!vel[i].valid()) return f+1;
            }
        }
        for (int i=0; i<n; ++i) {
            const Vec x = ref[i]+u[i];
            if (!x.valid()) return f+1;
            write_vec(out+3*(base+i), x);
        }
    }
    // Commit only a successful step. An invalid input or rejected substep must
    // leave the caller's last valid state available for a retry.
    if (state) {
        for (int i=0; i<n; ++i) {
            const size_t d = 3*size_t(i);
            write_vec(state+d, u[i]);
            write_vec(state+stride+d, vel[i]);
        }
    }
    return 0;
} catch (...) {
    return -7;
}

extern "C" TISSUE_API int tissue_xpbd(
    int n, int nt, int frames, int substeps, int iterations,
    double dt, double density, double drag,
    const double* rest, const int* tets, const double* mu, const double* bulk,
    const int* fixed, const double* accel, const double* targets,
    const double* stiffness, double* out, double* stats) noexcept {
    return solve(n, nt, frames, substeps, iterations, dt, density, drag,
                 rest, tets, mu, bulk, fixed, accel, targets, stiffness, out, stats, nullptr, false);
}

// Two consecutive input samples, one time step. state[2,n,3] is displacement
// from rest (m) followed by velocity (m/s). Provide distinct buffers for
// state, out and stats. A zero-initialized state starts at rest.
extern "C" TISSUE_API int tissue_xpbd_step(
    int n, int nt, int frames, int substeps, int iterations,
    double dt, double density, double drag,
    const double* rest, const int* tets, const double* mu, const double* bulk,
    const int* fixed, const double* accel, const double* targets,
    const double* stiffness, double* out, double* stats, double* state) noexcept {
    if (frames!=2 || !state || state==out || state==stats) return -1;
    return solve(n, nt, frames, substeps, iterations, dt, density, drag,
                 rest, tets, mu, bulk, fixed, accel, targets, stiffness, out, stats, state, false);
}

// As tissue_xpbd_step, but targets are frictionless one-sided contacts:
// only positive stiffness and absolute node z > target z produce compression.
extern "C" TISSUE_API int tissue_xpbd_contact_step(
    int n, int nt, int frames, int substeps, int iterations,
    double dt, double density, double drag,
    const double* rest, const int* tets, const double* mu, const double* bulk,
    const int* fixed, const double* accel, const double* targets,
    const double* stiffness, double* out, double* stats, double* state) noexcept {
    if (frames!=2 || !state || state==out || state==stats) return -1;
    return solve(n, nt, frames, substeps, iterations, dt, density, drag,
                 rest, tets, mu, bulk, fixed, accel, targets, stiffness, out, stats, state, true);
}
