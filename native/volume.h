// Tetrahedral FEM. Shared CPU and CUDA kernels; compiled after common.h.
// All matrices are column-major, i.e. three consecutive xyz vectors.
struct FemMat { V a, b, c; };

FN FemMat fem_basis(const V* x, const int* e) {
    const V p = x[e[0]];
    return FemMat{x[e[1]] - p, x[e[2]] - p, x[e[3]] - p};
}

FN V fem_mv(FemMat m, V u) {
    return m.a * u.x + m.b * u.y + m.c * u.z;
}

FN FemMat fem_cofactor(FemMat m) {
    return FemMat{cross(m.b, m.c), cross(m.c, m.a), cross(m.a, m.b)};
}

FN float fem_squared(FemMat m) {
    return dot(m.a, m.a) + dot(m.b, m.b) + dot(m.c, m.c);
}

FN V fem_gram(V s, V v, float w) {
    return V{dot(s, s), dot(s, v), dot(v, v)} * w;
}

// The current animated goal defines the stress-free basis. For a degenerate
// or inverted goal, restore that element's original reference instead.
KERNEL fem_init(int n, const V* goal, const int* ids, const FemMat* rest,
                const V* data, FemMat* ref, FemMat* invT, float* lam) {
    LOOP(t, n) {
        FemMat d = fem_basis(goal, ids + 4*t);
        float det = dot(d.a, cross(d.b, d.c));
        const float ratio = det / data[t].x;
        if (!(ratio >= 0.01f && ratio <= 3.402823e38f)) {
            d = rest[t];
            det = dot(d.a, cross(d.b, d.c));
        }
        const FemMat cof = fem_cofactor(d);
        const float idet = 1.0f / det;
        ref[t] = d;
        invT[t] = FemMat{cof.a * idet, cof.b * idet, cof.c * idet};
        lam[2*t] = 0.0f;
        lam[2*t+1] = 0.0f;
    }
}

// Energy V*(mu*||dev(Green)||² + K/2*(J-1)²). Each block solves the coupled
// distortion and signed-volume constraints, without inverting deformed cells.
KERNEL fem_assemble(int n, const V* x, const int* ids, const V* data,
                    const float* mass, const FemMat* ref, const FemMat* invT,
                    float shear_compliance, float bulk_compliance,
                    float* lam, Acc* delta) {
    LOOP(t, n) {
        const int* e = ids + 4*t;
        const int i0 = e[0], i1 = e[1], i2 = e[2], i3 = e[3];
        const float w0 = mass[2*i0+1], w1 = mass[2*i1+1];
        const float w2 = mass[2*i2+1], w3 = mass[2*i3+1];
        if (w0 + w1 + w2 + w3 == 0.0f) continue;

        const FemMat ds = fem_basis(x, e);
        const FemMat dm = ref[t], r = invT[t];
        const FemMat du{ds.a - dm.a, ds.b - dm.b, ds.c - dm.c};
        // I + grad(displacement) gives exactly zero strain at rest.
        FemMat f{fem_mv(du, V{r.a.x, r.b.x, r.c.x}),
                 fem_mv(du, V{r.a.y, r.b.y, r.c.y}),
                 fem_mv(du, V{r.a.z, r.b.z, r.c.z})};
        f.a.x += 1.0f;
        f.b.y += 1.0f;
        f.c.z += 1.0f;
        const float aa = (dot(f.a, f.a) - 1.0f) * 0.5f;
        const float bb = (dot(f.b, f.b) - 1.0f) * 0.5f;
        const float cc = (dot(f.c, f.c) - 1.0f) * 0.5f;
        const float ab = dot(f.a, f.b) * 0.5f;
        const float ac = dot(f.a, f.c) * 0.5f;
        const float bc = dot(f.b, f.c) * 0.5f;
        const float avg = (aa + bb + cc) / 3.0f;
        const FemMat dev{V{aa - avg, ab, ac}, V{ab, bb - avg, bc}, V{ac, bc, cc - avg}};
        const float shear = sqrtf(fem_squared(dev));
        const float inv_s = 1.0f / fmaxf(shear, 1.0e-7f);
        const FemMat fd{fem_mv(f, dev.a), fem_mv(f, dev.b), fem_mv(f, dev.c)};
        const V s1 = fem_mv(fd, r.a) * inv_s;
        const V s2 = fem_mv(fd, r.b) * inv_s;
        const V s3 = fem_mv(fd, r.c) * inv_s;
        const V s0 = -(s1 + s2 + s3);

        FemMat cof = fem_cofactor(f);
        const float j = dot(f.a, cof.a);
        if (fem_squared(cof) < 1.0e-8f) {
            // Rank <= 1: open the cell along its pose directions.
            cof = FemMat{V{1,0,0}, V{0,1,0}, V{0,0,1}};
        }
        const V v1 = fem_mv(cof, r.a);
        const V v2 = fem_mv(cof, r.b);
        const V v3 = fem_mv(cof, r.c);
        const V v0 = -(v1 + v2 + v3);

        // Degree-weighted Jacobi metric bounds simultaneous contributions
        // from neighbors. The scatter uses the physical lumped inverse mass.
        const V g = fem_gram(s0, v0, w0) + fem_gram(s1, v1, w1)
                  + fem_gram(s2, v2, w2) + fem_gram(s3, v3, w3);
        if (g.x + g.z == 0.0f) continue;
        const float as = shear_compliance * data[t].y;
        const float av = bulk_compliance * data[t].y;
        const float rs = -shear - as * lam[2*t];
        const float rv = 1.0f - j - av * lam[2*t+1];
        const float a = g.x + as, b = g.y, c = g.z + av;
        const float det = fmaxf(a*c - b*b, 1.0e-6f*a*c);
        const float ls = (c*rs - b*rv) / det;
        const float lv = (a*rv - b*rs) / det;
        // Separate unilateral signed-volume floor for cells close to inversion.
        float dv = lv;
        if (j < 0.05f && g.z > 0.0f)
            dv += fmaxf(0.0f, (0.05f - j - g.y*ls - g.z*lv) / g.z);

        const V u0 = s0*ls + v0*dv, u1 = s1*ls + v1*dv;
        const V u2 = s2*ls + v2*dv, u3 = s3*ls + v3*dv;
        // One cap for the entire block preserves the center of mass.
        const float peak = fmaxf(fmaxf(norm(u0)*w0, norm(u1)*w1),
                                 fmaxf(norm(u2)*w2, norm(u3)*w3));
        const float step = fminf(1.0f, data[t].z / fmaxf(peak, 1.0e-12f));
        lam[2*t] += ls * step;
        lam[2*t+1] += lv * step;
        if (w0 > 0.0f) add(delta + i0, u0 * (mass[2*i0] * step));
        if (w1 > 0.0f) add(delta + i1, u1 * (mass[2*i1] * step));
        if (w2 > 0.0f) add(delta + i2, u2 * (mass[2*i2] * step));
        if (w3 > 0.0f) add(delta + i3, u3 * (mass[2*i3] * step));
    }
}

KERNEL fem_apply(int n, V* x, Acc* delta) {
    LOOP(v, n) {
        x[v] = x[v] + value(delta[v]);
        delta[v] = Acc{0,0,0};
    }
}
