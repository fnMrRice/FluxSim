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
// multiplied by inverse mass, in metres. The friction cone only exists while
// the normal reaction is compressive; pulling away requires an explicit grip.
struct Contact {
    int node;
    double plane, weight, correction;
    double stick, slide, target_x, target_y;
    double friction_x=0., friction_y=0.;

    void project(Vec* u) {
        // Remove the previous normal impulse before computing the new clamped
        // multiplier. weight = w / (w + 1/(k h^2)), where w = inverse mass.
        const double free_z = u[node].z - correction;
        correction = std::min(0., (plane - free_z)*weight);
        u[node].z = free_z + correction;
        if (stick==0.) return;

        // Replace, rather than add, the accumulated tangential reaction on
        // each sweep. Its units match correction, so the scalar inverse mass
        // cancels in |lambda_t| <= mu * |lambda_n|.
        const double free_x=u[node].x-friction_x, free_y=u[node].y-friction_y;
        const double dx=target_x-free_x, dy=target_y-free_y;
        const double length=std::hypot(dx,dy);
        const double scale=length > -stick*correction ? -slide*correction/length : 1.;
        friction_x=dx*scale;
        friction_y=dy*scale;
        u[node].x=free_x+friction_x;
        u[node].y=free_y+friction_y;
    }
};

// Layout shared with the Python step adapter. Distances are metres; stiffness
// controls are dimensionless and scaled to the current patch's shear modulus.
enum Option {
    GoalSpring, GoalFriction, Edges, Pull, Push, Damping, Plastic, Bend, Length,
    Quads, Shear, Self, BallType, BallSize, BallStiff, BallDamp, Choke,
    StaticFriction, SlidingFriction
};

struct Controls {
    int width;
    const double* opt;
    const double* fields; // [node,6]: mass, goal, spring, extra acceleration.xyz
    double* plastic;      // [surface node,6]: rest-length change for each link
    const double* motion; // [node,3]: patch-local collider travel over the frame
    const double* grip;   // [node,4]: displacement target xyz and stiffness (N/m)

    bool valid(int n, bool unilateral) const {
        if (!opt || !fields || !plastic || !motion || !grip || width<3 || width>64 ||
            n<2*width*width || n%(width*width)) return false;
        const double max_value[] = {1,50,1,1,1,50,100,10,200,1,1,1,4,
                                    std::numeric_limits<double>::max(),100,1,100,5,5};
        for (int i=0; i<=SlidingFriction; ++i)
            if (!(opt[i]>=0. && opt[i]<=max_value[i])) return false;
        if ((opt[Edges] && opt[Length]<1.) || opt[BallType]!=std::floor(opt[BallType]))
            return false;
        for (int i=0; i<n; ++i) {
            const double* p=fields+6*size_t(i);
            if (!(p[0]>0. && std::isfinite(p[0]) && p[1]>=0. && p[1]<=1. &&
                  p[2]>=0. && p[2]<=1. && read(p+3).valid())) return false;
            const double* g=grip+4*size_t(i);
            if (!read(motion+3*size_t(i)).valid() || !read(g).valid() ||
                !std::isfinite(g[3]) || g[3]<0. || (!unilateral && g[3]>0.)) return false;
        }
        for (int i=0; i<6*width*width; ++i)
            if (!std::isfinite(plastic[i])) return false;
        return true;
    }
};

inline double norm(Vec v) { return std::sqrt(dot(v,v)); }

// Kelvin-Voigt distance constraints. Store h^2*k, h*c instead of compliance,
// so either tension or compression can be turned off without a singularity.
struct Link {
    int i, j, slot;
    Vec rest;
    double length, offset, pull, push, damping, lambda;

    void project(Vec* u, const Vec* prev, const double* w, bool contact) {
        const Vec d=rest+(u[i]-u[j]);
        const double len=norm(d);
        const Vec dir = len>1.e-12 ? d*(1./len) : rest*(1./norm(rest));
        const double gap=len-(length+offset);
        const double k=gap>0. ? pull : push;
        const double du=dot(dir,(u[i]-prev[i])-(u[j]-prev[j]));
        const double c=contact && du>=0. ? 0. : damping;
        const double sum=w[i]+w[j];
        if (!(sum>0.)) return;
        double dl=(-k*gap-c*du-lambda)/(1.+(k+c)*sum);
        if (contact) dl=std::max(-lambda,dl); // never attract separated nodes
        const double bound=.2*length/sum;
        dl=std::clamp(dl,-bound,bound);
        lambda+=dl;
        u[i]=u[i]+dir*(dl*w[i]);
        u[j]=u[j]-dir*(dl*w[j]);
    }

    void creep(const Vec* u, double fraction) {
        // Retain a small elastic band. Commit only the strain of accepted steps.
        const double e=norm(rest+(u[i]-u[j]))-length-offset;
        const double yield=.02*length;
        offset=std::clamp(offset+fraction*(e-std::clamp(e,-yield,yield)),
                          -.5*length,.5*length);
    }
};

struct Surface {
    std::vector<Link> links, pairs;
    std::vector<double> radii;
    std::vector<int> order;
    double stiffness=0., creep=0.;

    bool build(const Controls& ctrl, const Vec* ref, const int* fixed, const double* mass,
               double h, double membrane) {
        const int width=ctrl.width, count=width*width;
        const double* opt=ctrl.opt;
        const int dirs[][2]={{1,0},{0,1},{1,1},{-1,1},{2,0},{0,2}};
        const auto factor=[](double value){return value/(1.01-value);};
        creep=-std::expm1(-.1*opt[Plastic]*h);
        stiffness=membrane*opt[BallStiff];
        for (int i=0; i<count; ++i) {
            const int x=i%width, y=i/width;
            if (opt[Edges]) for (int m=0; m<6; ++m) {
                const int xx=x+dirs[m][0], yy=y+dirs[m][1];
                if (xx<0 || xx>=width || yy>=width) continue;
                const int j=yy*width+xx;
                if (fixed[i] && fixed[j]) continue;
                const double weight=.5*(ctrl.fields[6*i+2]+ctrl.fields[6*j+2]);
                if (weight==0.) continue;
                double pull=factor(opt[Pull]), push=factor(opt[Push]);
                if (m>=4) pull=push=opt[Bend];
                else if (m>=2) pull=push=opt[Quads] ? factor(opt[Shear]) : 0.;
                if (pull==0. && push==0.) continue;
                const Vec r=ref[i]-ref[j];
                const double length=norm(r)*(.01*opt[Length]);
                if (!(length>1.e-12 && std::isfinite(length))) return false;
                const double k=weight*membrane;
                const double reduced=mass[i]*mass[j]/(mass[i]+mass[j]);
                const double c=.2*opt[Damping]*std::sqrt(reduced*k);
                const int slot=6*i+m;
                links.push_back({i,j,slot,r,length,ctrl.plastic[slot],h*h*k*pull,h*h*k*push,h*c,0.});
            }
            if (!opt[Self] || !stiffness || !opt[BallSize]) continue;
            double lo=std::numeric_limits<double>::infinity(), hi=0., sum=0.;
            int neighbours=0;
            for (const int d : {-width,-1,1,width}) {
                if ((d==-1 && !x) || (d==1 && x==width-1) || i+d<0 || i+d>=count) continue;
                const double len=norm(ref[i]-ref[i+d]);
                if (!(len>1.e-12 && std::isfinite(len))) return false;
                lo=std::min(lo,len); hi=std::max(hi,len);
                sum+=len; ++neighbours;
            }
            const double scale[]={1.,sum/neighbours,lo,hi,.5*(lo+hi)};
            const double radius=opt[BallSize]*scale[int(opt[BallType])];
            if (!std::isfinite(radius)) return false;
            radii.push_back(radius);
            order.push_back(i);
        }
        return true;
    }

    // Sweep intervals once per prediction, not once per XPBD iteration.
    // Exclude the one-ring (including the diagonals of a grid quad).
    void collisions(const Controls& ctrl, const Vec* ref, const Vec* u, const double* w, double h) {
        const int width=ctrl.width;
        const auto left=[&](int i){return ref[i].x+u[i].x-radii[i];};
        std::sort(order.begin(),order.end(),[&](int i,int j){
            return left(i)==left(j) ? i<j : left(i)<left(j);
        });
        pairs.clear();
        for (size_t a=0; a<order.size(); ++a) {
            const int i=order[a];
            const double right=ref[i].x+u[i].x+radii[i];
            for (size_t b=a+1; b<order.size(); ++b) {
                const int j=order[b];
                if (left(j)>right) break;
                if (std::abs(i%width-j%width)<=1 && std::abs(i/width-j/width)<=1) continue;
                const Vec r=ref[i]-ref[j], d=r+(u[i]-u[j]);
                // Do not inflate the fitted surface when radii overlap at rest.
                const double sep=std::min(radii[i]+radii[j],norm(r)), sum=w[i]+w[j];
                if (sum<=0. || sep<1.e-12 || dot(d,d)>=sep*sep) continue;
                const double c=2.*ctrl.opt[BallDamp]*std::sqrt(stiffness/sum);
                pairs.push_back({i,j,-1,r,sep,0.,h*h*stiffness,h*h*stiffness,h*c,0.});
            }
        }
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
    bool unilateral, const Controls* ctrl=nullptr) noexcept try {
    if (n < 4 || nt < 1 || frames < 1 || substeps < 1 || iterations < 1 ||
        !std::isfinite(dt) || dt <= 0. || !std::isfinite(density) || density <= 0. ||
        !std::isfinite(drag) || drag < 0. || !rest || !tets || !mu || !bulk ||
        !fixed || !accel || !targets || !stiffness || !out || !stats) return -1;
    const size_t count = size_t(n)*frames;
    if (count > std::numeric_limits<size_t>::max()/(3*sizeof(double))) return -1;
    if (ctrl && !ctrl->valid(n,unilateral)) return -8;
    const double stick=ctrl ? ctrl->opt[StaticFriction] : 0.;
    const double slide=ctrl ? std::min(stick,ctrl->opt[SlidingFriction]) : 0.;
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
    double volume0 = 0., integrated_mu=0.;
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
        integrated_mu += mu[t]*V;
        for (int k=0; k<4; ++k) mass[id[k]] += density*V*.25;
    }
    if (!std::isfinite(volume0) || volume0 <= 0.) return -4;
    for (int i=0; i<n; ++i) {
        if (ctrl) mass[i]*=ctrl->fields[6*size_t(i)];
        if (!std::isfinite(mass[i]) || (!fixed[i] && mass[i]<=0.)) return -6;
    }
    Surface surface;
    if (ctrl && (ctrl->opt[Edges] || ctrl->opt[Self])) {
        const int face=ctrl->width*ctrl->width;
        // E ~ 3*mu. Convert a volumetric modulus (Pa) to the thin-sheet
        // spring scale (N/m) using the thickness of our layered patch.
        const double depth=norm(ref[0]-ref[n-face]);
        const double membrane=3.*(integrated_mu/volume0)*depth;
        if (!(membrane>0. && std::isfinite(membrane)) ||
            !surface.build(*ctrl,ref.data(),fixed,mass.data(),h,membrane)) return -8;
    }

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
                double effective=mass[i];
                Vec pred = prev[i] + vel[i]*(h*decay) + gravity*hh;
                if (ctrl) {
                    const double* field=ctrl->fields+6*size_t(i);
                    pred=pred+read(field+3)*hh;
                    if (field[1]>0.) {
                        // Implicit spring to the animated local frame (u = 0).
                        // Absorb both the spring and the viscous term into the
                        // mass diagonal before applying grips and contacts.
                        const double g=ctrl->opt[GoalSpring];
                        const double k=field[1]*1.e4*g/(1.01-g);
                        const double c=field[1]*10.*ctrl->opt[GoalFriction];
                        const double diag=1.+hh*k+h*c;
                        effective*=diag;
                        pred=(pred+prev[i]*(h*c))*(1./diag);
                    }
                    // An explicit grasp is bilateral even when there is no
                    // longer normal pressure. Eliminate its spring implicitly
                    // before the separate unilateral contact projection.
                    const double* grip=ctrl->grip+4*size_t(i);
                    if (grip[3]>0.) {
                        const double kg=hh*grip[3];
                        pred=(pred*effective + read(grip)*kg)*(1./(effective+kg));
                        effective+=kg;
                        if (!pred.valid()) return f+1;
                    }
                }
                const double m=effective+ka+kb;
                if (!(m > 0.) || !std::isfinite(m)) return f+1;
                const Vec ga = read(targets+3*a)-ref[i], gb = read(targets+3*b)-ref[i];
                if (unilateral && ka+kb > 0.) {
                    u[i] = pred;
                    inv_mass[i] = 1./effective;
                    const double plane = (ga.z*ka + gb.z*kb)/(ka+kb);
                    if (!std::isfinite(plane)) return f+1;
                    const Vec travel=stick>0. ? read(ctrl->motion+3*size_t(i))*(1./substeps) : Vec{};
                    contacts.push_back({i,plane,(ka+kb)/m,0.,stick,slide,
                                        prev[i].x+travel.x,prev[i].y+travel.y});
                    contacts.back().project(u.data());
                } else {
                    // Eliminate the bilateral linear XPBD target exactly:
                    // compliance 1/k adds h^2 k to the diagonal mass in *all*
                    // subsequent projections.
                    inv_mass[i] = 1./m;
                    u[i] = (pred*effective + ga*ka + gb*kb)*inv_mass[i];
                }
                if (!u[i].valid()) return f+1;
            }
            // Multipliers belong to one substep. Alternate forward and reverse
            // sweeps to reduce directional bias. Repeat the same order every
            // substep: alternating by *frame* makes a held pose visibly buzz.
            for (auto& e : elems) e.lambda_s=e.lambda_v=0.;
            for (auto& link : surface.links) link.lambda=0.;
            if (!surface.radii.empty())
                surface.collisions(*ctrl,ref.data(),u.data(),inv_mass.data(),h);
            for (int it=0; it<iterations; ++it) {
                const bool reverse = (it & 1) != 0;
                for (int r=0; r<nt; ++r)
                    if (!elems[reverse ? nt-1-r : r].project(u.data(), inv_mass.data()))
                        return f+1;
                for (size_t r=0; r<surface.links.size(); ++r)
                    surface.links[reverse ? surface.links.size()-1-r : r].project(
                        u.data(),prev.data(),inv_mass.data(),false);
                for (auto& pair : surface.pairs)
                    pair.project(u.data(),prev.data(),inv_mass.data(),true);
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
            if (ctrl && ctrl->opt[Choke])
                for (const auto& contact : contacts)
                    if (contact.correction<0.) vel[contact.node].z*=1.-.01*ctrl->opt[Choke];
            if (surface.creep>0.)
                for (auto& link : surface.links) link.creep(u.data(),surface.creep);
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
    if (surface.creep>0.)
        for (const auto& link : surface.links) ctrl->plastic[link.slot]=link.offset;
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

// A single controlled step. options[24], fields[n,6], plastic[width*width,6].
// motion[n,3] and grip[n,4] are inputs. State and plastic commit on success only.
extern "C" TISSUE_API int tissue_xpbd_controls_step(
    int n, int nt, int frames, int substeps, int iterations,
    double dt, double density, double drag,
    const double* rest, const int* tets, const double* mu, const double* bulk,
    const int* fixed, const double* accel, const double* targets,
    const double* stiffness, double* out, double* stats, double* state,
    int unilateral, int width, const double* options, const double* fields, double* plastic,
    const double* motion, const double* grip) noexcept {
    if (frames!=2 || !state || state==out || state==stats ||
        plastic==state || plastic==out || plastic==stats ||
        (unilateral!=0 && unilateral!=1)) return -1;
    const Controls controls{width,options,fields,plastic,motion,grip};
    return solve(n, nt, frames, substeps, iterations, dt, density, drag,
                 rest, tets, mu, bulk, fixed, accel, targets, stiffness, out, stats, state,
                 unilateral!=0,&controls);
}
