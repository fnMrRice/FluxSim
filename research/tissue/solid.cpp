// Local soft-tissue prototype, SI units. Linear tetrahedra with log-free
// stable Neo-Hookean energy and optional Green-strain-rate viscosity.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace {
struct Vec {
    double x, y, z;
    Vec operator+(Vec b) const { return {x+b.x, y+b.y, z+b.z}; }
    Vec operator-(Vec b) const { return {x-b.x, y-b.y, z-b.z}; }
    Vec operator*(double s) const { return {x*s, y*s, z*s}; }
    bool valid() const { return std::isfinite(x) && std::isfinite(y) && std::isfinite(z); }
};
inline Vec read(const double* a) { return {a[0], a[1], a[2]}; }
inline double dot(Vec a, Vec b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline Vec cross(Vec a, Vec b) {
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}

struct Mat { // column vectors
    Vec a, b, c;
    Vec operator*(Vec v) const { return a*v.x + b*v.y + c*v.z; }
    Mat cof() const { return {cross(b,c), cross(c,a), cross(a,b)}; }
};

struct Element {
    int i, j, k, l;
    Vec gj, gk, gl; // rest shape gradients; gi = -(gj + gk + gl)
    double volume, muV, lambdaV;
    Mat gradient(const Vec* q) const {
        const Vec a = q[j]-q[i], b = q[k]-q[i], c = q[l]-q[i];
        return {a*gj.x+b*gk.x+c*gl.x, a*gj.y+b*gk.y+c*gl.y, a*gj.z+b*gk.z+c*gl.z};
    }
    double force(const Vec* x, const Vec* v, double viscosity, Vec* f) const {
        const Mat F = gradient(x), C = F.cof();
        const double J = dot(F.a, C.a);
        // W = mu/2 (F:F-3) - mu (J-1) + lambda/2 (J-1)^2.
        const double pressure = lambdaV*(J-1.) - muV;
        Mat P{F.a*muV+C.a*pressure, F.b*muV+C.b*pressure, F.c*muV+C.c*pressure};
        if (viscosity > 0.) {
            // 2 mu tau F E_dot. No stress from rigid-body rotation.
            const Mat G = gradient(v);
            const double ab = dot(F.a,G.b)+dot(G.a,F.b);
            const double ac = dot(F.a,G.c)+dot(G.a,F.c);
            const double bc = dot(F.b,G.c)+dot(G.b,F.c);
            const double d = muV*viscosity;
            P.a = P.a + (F*Vec{2.*dot(F.a,G.a),ab,ac})*d;
            P.b = P.b + (F*Vec{ab,2.*dot(F.b,G.b),bc})*d;
            P.c = P.c + (F*Vec{ac,bc,2.*dot(F.c,G.c)})*d;
        }
        const Vec a = P*gj, b = P*gk, c = P*gl;
        f[i] = f[i]+a+b+c;
        f[j] = f[j]-a;
        f[k] = f[k]-b;
        f[l] = f[l]-c;
        return J;
    }
};
} // namespace

#if defined(_WIN32)
#define TISSUE_API __declspec(dllexport)
#else
#define TISSUE_API
#endif

// All buffers are contiguous row-major. targets[frames,n,3] are absolute
// positions, stiffness[frames,n] are nodal N/m. Frame 1 is the rest state.
// 0 = success. Positive return = first failed frame (1-based); inspect its
// stats row [min J, max J, total volume ratio]. Negative = malformed input.
extern "C" TISSUE_API int tissue_solve(
    int n, int nt, int frames, int substeps, double frame_dt, double density,
    double drag_per_s, double viscosity_sec, const double* rest, const int* tets,
    const double* shear, const double* bulk, const int* fixed, const double* targets,
    const double* stiffness, double* out, double* stats) noexcept try {
    if (n < 4 || nt < 1 || frames < 1 || substeps < 1 ||
        !std::isfinite(frame_dt) || frame_dt <= 0. || !std::isfinite(density) ||
        density <= 0. || !std::isfinite(drag_per_s) || drag_per_s < 0. ||
        !std::isfinite(viscosity_sec) || viscosity_sec < 0. ||
        !rest || !tets || !shear || !bulk || !fixed || !targets || !stiffness ||
        !out || !stats) return -1;
    const size_t count = size_t(n)*frames;
    if (count > std::numeric_limits<size_t>::max()/(3*sizeof(double))) return -1;
    for (size_t i=0; i<count; ++i)
        if (!read(targets+3*i).valid() || !std::isfinite(stiffness[i]) || stiffness[i]<0.)
            return -2;
    std::vector<Vec> x(n), v(n), force(n);
    std::vector<double> mass(n, 0.);
    std::vector<Element> elements;
    elements.reserve(nt);
    for (int i=0; i<n; ++i) {
        x[i] = read(rest+3*size_t(i));
        if (!x[i].valid() || (fixed[i]!=0 && fixed[i]!=1)) return -2;
    }
    double volume0 = 0.;
    for (int e=0; e<nt; ++e) {
        const int* id = tets + 4*size_t(e);
        for (int r=0; r<4; ++r)
            if (id[r]<0 || id[r]>=n) return -3;
        const Vec p = x[id[0]];
        const Mat D{x[id[1]]-p,x[id[2]]-p,x[id[3]]-p};
        const Mat cof = D.cof();
        const double det = dot(D.a,cof.a), V = std::abs(det)/6.;
        const double h2 = std::max({dot(D.a,D.a),dot(D.b,D.b),dot(D.c,D.c)});
        if (!std::isfinite(det) || std::abs(det)<=1.e-10*h2*std::sqrt(h2)) return -4;
        if (!std::isfinite(shear[e]) || !std::isfinite(bulk[e]) ||
            shear[e]<=0. || bulk[e]<=shear[e]/3.) return -5;
        const double inv = 1./det;
        elements.push_back({id[0],id[1],id[2],id[3],cof.a*inv,cof.b*inv,cof.c*inv,
                            V, V*shear[e], V*bulk[e]});
        volume0 += V;
        for (int r=0; r<4; ++r) mass[id[r]] += density*V*.25;
    }
    const double h = frame_dt/substeps, decay = std::exp(-drag_per_s*h);
    for (int i=0; i<n; ++i) {
        if (!std::isfinite(mass[i]) || (!fixed[i] && mass[i]<=0.)) return -6;
        mass[i] = fixed[i] ? 0. : h/mass[i];
    }
    std::copy_n(rest, size_t(n)*3, out);
    stats[0]=stats[1]=stats[2]=1.;
    for (int frame=1; frame<frames; ++frame) {
        const size_t base = size_t(frame)*n;
        double* row = stats+3*size_t(frame);
        row[0]=row[1]=row[2]=std::numeric_limits<double>::quiet_NaN();
        for (int s=0; s<substeps; ++s) {
            std::fill(force.begin(), force.end(), Vec{});
            for (const auto& e : elements) {
                double J = e.force(x.data(), v.data(), viscosity_sec, force.data());
                if (!std::isfinite(J) || J<=0.) {
                    row[0] = J;
                    return frame+1;
                }
            }
            const double t = (s+.5)/substeps;
            for (int i=0; i<n; ++i) {
                if (fixed[i]) continue;
                const size_t b=base+i, a=b-n;
                const double k = (1.-t)*stiffness[a]+t*stiffness[b];
                if (k>0.) {
                    // Interpolate tractions, not inactive target positions.
                    // A released pad must never tow a node back to rest.
                    const Vec fa = (read(targets+3*a)-x[i])*stiffness[a];
                    const Vec fb = (read(targets+3*b)-x[i])*stiffness[b];
                    force[i] = force[i]+fa*(1.-t)+fb*t;
                }
                v[i] = (v[i]+force[i]*mass[i])*decay;
                x[i] = x[i]+v[i]*h;
                if (!x[i].valid() || !v[i].valid()) return frame+1;
            }
        }
        double lo=std::numeric_limits<double>::infinity(), hi=-lo, vol=0.;
        for (const auto& e : elements) {
            const Mat F = e.gradient(x.data());
            const double J = dot(F.a,cross(F.b,F.c));
            if (!std::isfinite(J)) return frame+1;
            lo=std::min(lo,J); hi=std::max(hi,J); vol+=e.volume*J;
        }
        row[0]=lo; row[1]=hi; row[2]=vol/volume0;
        if (lo<=0. || !std::isfinite(row[2])) return frame+1;
        for (int i=0; i<n; ++i) {
            double* q = out+3*(base+i);
            q[0]=x[i].x; q[1]=x[i].y; q[2]=x[i].z;
        }
    }
    return 0;
} catch (...) {
    return -7;
}
