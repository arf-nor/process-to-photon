/*
 * kmc.c - 3D lattice kinetic Monte Carlo of thin-film growth with ion assist.
 *
 * Physics (simple-cubic lattice, lattice constant a; periodic in x,y; flat
 * immobile substrate at z = 0):
 *
 *  Deposition  : rate F per site (ML/s).  Each atom arrives on a straight
 *                (ballistic, collision-free) path at polar angle theta_dep and
 *                random or fixed azimuth, and sticks at the first empty cell
 *                that touches an occupied nearest neighbour (contact sticking,
 *                gives shadowing and porosity at low mobility).
 *  Transient mobility (-ntr): a newly landed atom makes up to ntr downhill
 *                steps to better-coordinated cells (energy of condensation),
 *                independent of substrate temperature (Mueller 1985).
 *  Diffusion   : thermally activated nearest-neighbour hops, rate
 *                k_n = nu0 exp(-(E0 + n Eb)/kT), n = occupied nearest neighbours
 *                (bond counting).  Target must be empty and supported (>= 1
 *                occupied neighbour other than the mover).  Atoms with n >= 5
 *                are treated as immobile (rates < 1e-9 of adatom rate at the
 *                temperatures used).  Rejection-free n-fold-way (BKL) KMC with
 *                physical time.
 *  Ion assist  : rate (ion-to-atom ratio) * F per site.  Ion of energy E at
 *                angle theta_ion travels ballistically to the first occupied cell.
 *                - sputtering: yield Y = Q (1-(Eth/E)^(2/3)) (1-Eth/E)^2 / cos^f(theta)
 *                  (Bohdansky threshold form), lowest-coordinated surface atoms
 *                  near the impact are removed;
 *                - displacements: N_d = 0.8 E / (2 Ed) (Kinchin-Pease); atoms on the
 *                  ion path (projected range Rp = Rp100 (E/100 eV)^(2/3)) are knocked
 *                  forward into the best-coordinated empty, supported cell within
 *                  r_c of the path (ion peening, void filling -> densification).
 *  Optional rate ceiling (-kcap): hop rates above kcap are set to kcap.  This
 *  preserves the ordering of processes and is checked for convergence by
 *  doubling kcap (see convergence test); default is no ceiling.
 *  Random deposition (mode "rd") is available for validation: the atom drops to
 *  the top of its column and never moves.
 *
 * Output: summary line per snapshot (deposited ML, mean h, rms sigma, packing
 * density, time) and the height map h(x,y) as int16 binary files.
 *
 * Build: gcc -O3 -march=native -o kmc kmc.c -lm
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------- RNG: xoshiro256** ---------- */
static uint64_t S[4];
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static uint64_t next(void) {
    uint64_t r = rotl(S[1] * 5, 7) * 9, t = S[1] << 17;
    S[2] ^= S[0]; S[3] ^= S[1]; S[1] ^= S[2]; S[0] ^= S[3]; S[2] ^= t; S[3] = rotl(S[3], 45);
    return r;
}
static inline double urand(void) { return (next() >> 11) * 0x1.0p-53; }
static void seed(uint64_t s) {
    for (int i = 0; i < 4; i++) { s += 0x9E3779B97F4A7C15ULL; uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        S[i] = z ^ (z >> 31); }
}

/* ---------- lattice ---------- */
static int L, H;
static uint8_t *occ;
static int32_t *where;  /* position in mobile list, -1 if none */
static uint8_t *cls;    /* mobile class 1..4, 0 = not mobile */
static int32_t *list[5];
static int64_t cnt[5];
static int maxtop = 0;

static inline int64_t IDX(int x, int y, int z) {
    x = ((x % L) + L) % L; y = ((y % L) + L) % L;
    return ((int64_t)z * L + y) * L + x;
}
static inline void XYZ(int64_t s, int *x, int *y, int *z) {
    *x = (int)(s % L); *y = (int)((s / L) % L); *z = (int)(s / ((int64_t)L * L));
}
static const int DX[6] = {1, -1, 0, 0, 0, 0}, DY[6] = {0, 0, 1, -1, 0, 0}, DZ[6] = {0, 0, 0, 0, 1, -1};

static int nn_count(int x, int y, int z, int64_t exclude) {
    int n = 0;
    for (int k = 0; k < 6; k++) {
        int zz = z + DZ[k];
        if (zz < 0 || zz >= H) continue;
        int64_t t = IDX(x + DX[k], y + DY[k], zz);
        if (t != exclude && occ[t]) n++;
    }
    return n;
}

static void list_remove(int64_t s) {
    int c = cls[s];
    if (!c) return;
    int32_t p = where[s];
    int32_t last = list[c][--cnt[c]];
    list[c][p] = last; where[last] = p;
    where[s] = -1; cls[s] = 0;
}
static void list_add(int64_t s, int c) {
    list[c][cnt[c]] = (int32_t)s; where[s] = (int32_t)cnt[c]++; cls[s] = (uint8_t)c;
}
static void update_site(int64_t s) {
    int x, y, z; XYZ(s, &x, &y, &z);
    int c = 0;
    if (occ[s] && z > 0) { int n = nn_count(x, y, z, -1); if (n >= 1 && n <= 4) c = n; }
    if (c != cls[s]) { list_remove(s); if (c) list_add(s, c); }
}
static void update_around(int64_t s) {
    int x, y, z; XYZ(s, &x, &y, &z);
    update_site(s);
    for (int k = 0; k < 6; k++) {
        int zz = z + DZ[k];
        if (zz < 0 || zz >= H) continue;
        update_site(IDX(x + DX[k], y + DY[k], zz));
    }
}
static void place(int64_t s) {
    occ[s] = 1; update_around(s);
    int x, y, z; XYZ(s, &x, &y, &z); if (z > maxtop) maxtop = z;
}
static void vacate(int64_t s) { occ[s] = 0; update_around(s); }

/* ---------- ballistic ray: returns first occupied cell hit (hit) and the
   cell where a contact-sticking particle stops (stop). ---------- */
static int ray(double theta, double phi, int64_t *stop, int64_t *hit) {
    double px = urand() * L, py = urand() * L, pz = maxtop + 3.0;
    double dx = sin(theta) * cos(phi), dy = sin(theta) * sin(phi), dz = -cos(theta);
    const double ds = 0.2;
    int64_t prev = -1;
    for (int it = 0; it < 10000000; it++) {
        int cx = (int)floor(px), cy = (int)floor(py), cz = (int)floor(pz);
        if (cz < 0) return 0;
        if (cz < H) {
            int64_t c = IDX(cx, cy, cz);
            if (c != prev) {
                if (occ[c]) { *hit = c; if (stop) *stop = prev; return 1; }
                if (stop && nn_count(cx, cy, cz, -1) > 0) { *stop = c; *hit = -1; return 2; }
                prev = c;
            }
        }
        px += ds * dx; py += ds * dy; pz += ds * dz;
    }
    return 0;
}

/* ---------- parameters ---------- */
static double T = 300, Eb = 0.3, E0 = 0.5, nu0 = 1e13, F = 1.0;
static double th_dep = 0, phi_dep = -1, ion_ratio = 0, E_ion = 0, th_ion = 0;
static double Ed = 25, Qs = 0.05, Eth = 30, fang = 1.5, rc = 1.5, Rp100 = 2.0;
static int rd_mode = 0, dump_slice = 0;
static double kcap = 0;
static int ntr = 0;
static double rtr = 1.75, pext = 0.0;
static int lw = 0;
static double fscat = 0.0;  /* fraction of vapour molecules scattered by the background gas; they arrive with a cosine (isotropic-gas) angular distribution */   /* hot-adatom surface walk: number of random nearest-neighbour steps over supported empty cells before relaxation */  /* reach of one transient step (lattice units) */  /* transient-mobility steps of a newly landed atom */  /* optional ceiling on hop rates (0 = none) */

static double k_rate[5];

static void deposit(void) {
    if (rd_mode) {
        int x = (int)(urand() * L), y = (int)(urand() * L);
        int z = 0; while (occ[IDX(x, y, z)]) z++;
        if (z >= H) { fprintf(stderr, "lattice full\n"); exit(1); }
        occ[IDX(x, y, z)] = 1; if (z > maxtop) maxtop = z; return;
    }
    double phi = phi_dep < 0 ? 2 * M_PI * urand() : phi_dep;
    double th = th_dep;
    if (fscat > 0 && urand() < fscat) {           /* gas-scattered molecule: cosine-law flux */
        th = asin(sqrt(urand())); if (th > 1.50) th = 1.50;
        phi = 2 * M_PI * urand();
    }
    int64_t stop, hit;
    int r = ray(th, phi, &stop, &hit);
    int64_t s = (r == 2) ? stop : (r == 1 ? stop : -1);
    if (s < 0) return;
    int x, y, z; XYZ(s, &x, &y, &z);
    if (z >= H - 2) { fprintf(stderr, "lattice full\n"); exit(1); }
    /* transient mobility: the landing atom dissipates its condensation and
       kinetic energy in up to ntr steps, each to the empty, supported
       nearest-neighbour cell (including next-nearest diagonal moves down a
       step) that most increases its coordination; it stops when no move
       increases coordination (Mueller-type relaxation). */
    /* hot-adatom walk: before thermalising, the atom performs lw random steps
       to empty nearest-neighbour cells that keep it in contact with the film
       (at least one occupied neighbour); climbing is limited to one layer per step. */
    for (int w = 0; w < lw; w++) {
        static const int D6[6][3] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
        int k = (int)(urand() * 6); if (k > 5) k = 5;
        int nx = ((x + D6[k][0]) % L + L) % L, ny = ((y + D6[k][1]) % L + L) % L, nz = z + D6[k][2];
        if (nz < 1 || nz >= H - 1) continue;
        if (occ[IDX(nx, ny, nz)]) continue;
        if (nn_count(nx, ny, nz, -1) < 1) continue;
        x = nx; y = ny; z = nz;
    }
    for (int step = 0; step < ntr; step++) {
        int n0 = nn_count(x, y, z, -1), bn = n0, ties = 0; int bx = x, by = y, bz = z;
        int RT = (int)ceil(rtr);
        for (int ddz = -RT; ddz <= RT; ddz++) for (int ddy = -RT; ddy <= RT; ddy++) for (int ddx = -RT; ddx <= RT; ddx++) {
            int m = abs(ddx) + abs(ddy) + abs(ddz);
            if (m == 0 || ddx * ddx + ddy * ddy + ddz * ddz > rtr * rtr + 1e-9) continue;
            if (m > 1 && ddz > 0) continue;          /* only nearest-neighbour climbing */
            if (ddx * ddx + ddy * ddy + ddz * ddz > 2.25 && urand() >= pext) continue; /* long reach with prob. pext */
            int zz = z + ddz; if (zz < 1 || zz >= H - 1) continue;
            int64_t t = IDX(x + ddx, y + ddy, zz);
            if (occ[t]) continue;
            int n = nn_count(x + ddx, y + ddy, zz, -1);
            if (n > bn) { bn = n; bx = x + ddx; by = y + ddy; bz = zz; ties = 1; }
            else if (n == bn && n > n0 && urand() * (++ties) < 1.0) { bx = x + ddx; by = y + ddy; bz = zz; }
        }
        if (bn <= n0) break;
        x = ((bx % L) + L) % L; y = ((by % L) + L) % L; z = bz;
    }
    place(IDX(x, y, z));
}

static void hop(void) {
    double tot = 0; for (int c = 1; c <= 4; c++) tot += cnt[c] * k_rate[c];
    double u = urand() * tot; int c = 1;
    for (; c < 4; c++) { if (u < cnt[c] * k_rate[c]) break; u -= cnt[c] * k_rate[c]; }
    if (!cnt[c]) return;
    int64_t s = list[c][(int64_t)(urand() * cnt[c])];
    int x, y, z; XYZ(s, &x, &y, &z);
    int k = (int)(urand() * 6);
    int zz = z + DZ[k];
    if (zz < 1 || zz >= H - 1) return;
    int64_t t = IDX(x + DX[k], y + DY[k], zz);
    if (occ[t]) return;
    if (nn_count(x + DX[k], y + DY[k], zz, s) < 1) return;  /* must stay supported */
    occ[s] = 0; occ[t] = 1;
    update_around(s); update_around(t);
    if (zz > maxtop) maxtop = zz;
}

static void ion(void) {
    double phi = 2 * M_PI * urand();
    int64_t hit;
    if (ray(th_ion, phi, NULL, &hit) != 1) return;
    int hx, hy, hz; XYZ(hit, &hx, &hy, &hz);
    int R = (int)ceil(rc);
    /* sputtering */
    double Y = 0;
    if (E_ion > Eth) {
        double e = Eth / E_ion;
        Y = Qs * (1 - pow(e, 2.0 / 3.0)) * (1 - e) * (1 - e) / pow(cos(th_ion), fang);
    }
    int Ns = (int)Y + (urand() < Y - (int)Y);
    for (int i = 0; i < Ns; i++) {
        int64_t best = -1; int bn = 7; int ties = 0;
        for (int dz = -R; dz <= R; dz++) for (int dy = -R; dy <= R; dy++) for (int dx = -R; dx <= R; dx++) {
            if (dx * dx + dy * dy + dz * dz > rc * rc) continue;
            int z = hz + dz; if (z < 1 || z >= H) continue;
            int64_t s = IDX(hx + dx, hy + dy, z);
            if (!occ[s]) continue;
            int n = nn_count(hx + dx, hy + dy, z, -1);
            if (n >= 6) continue;  /* only surface atoms */
            if (n < bn) { bn = n; best = s; ties = 1; }
            else if (n == bn && urand() * (++ties) < 1.0) best = s;
        }
        if (best >= 0) vacate(best);
    }
    /* collision-cascade relocation (forward knock-on / ion peening).
       N_d = 0.8 E / (2 Ed) displacements (Kinchin-Pease).  The ion continues
       from the impact point along its direction for its projected range
       Rp = Rp100 * (E/100 eV)^(2/3) (lattice units); atoms on this path are
       knocked forward into the best-coordinated empty, supported cell
       within rc of the path that is not above the source atom.  Void filling
       at depth -> densification; sputtering removes surface atoms. */
    double Nd = (E_ion > 2 * Ed) ? 0.8 * E_ion / (2 * Ed) : (E_ion > Ed ? 1.0 : 0.0);
    int Nm = (int)Nd + (urand() < Nd - (int)Nd);
    if (Nm == 0) return;
    double Rp = Rp100 * pow(E_ion / 100.0, 2.0 / 3.0);
    double dx = sin(th_ion) * cos(phi), dy = sin(th_ion) * sin(phi), dz = -cos(th_ion);
    int64_t src[256], tgt[512]; int ns = 0, nt = 0;
    for (double sdist = 0; sdist <= Rp && ns < 256; sdist += 0.5) {
        double px = hx + 0.5 + sdist * dx, py = hy + 0.5 + sdist * dy, pz = hz + 0.5 + sdist * dz;
        int cx = (int)floor(px), cy = (int)floor(py), cz = (int)floor(pz);
        if (cz < 1) break;
        int64_t c = IDX(cx, cy, cz);
        if (occ[c] && (ns == 0 || src[ns - 1] != c)) src[ns++] = c;
        for (int oz = -R; oz <= R; oz++) for (int oy = -R; oy <= R; oy++) for (int ox = -R; ox <= R; ox++) {
            if (ox * ox + oy * oy + oz * oz > rc * rc) continue;
            int z = cz + oz; if (z < 1 || z >= H - 1) continue;
            int64_t t = IDX(cx + ox, cy + oy, z);
            if (occ[t] || nt >= 512) continue;
            int dup = 0; for (int q = 0; q < nt; q++) if (tgt[q] == t) { dup = 1; break; }
            if (!dup) tgt[nt++] = t;
        }
    }
    for (int i = 0; i < Nm && ns > 0; i++) {
        int pick = (int)(urand() * ns);
        int64_t s0 = src[pick];
        if (!occ[s0]) continue;
        int sx, sy, sz; XYZ(s0, &sx, &sy, &sz);
        int64_t best = -1; int bn = -1, ties = 0;
        for (int q = 0; q < nt; q++) {
            int64_t t = tgt[q]; if (occ[t]) continue;
            int tx, ty, tz; XYZ(t, &tx, &ty, &tz);
            if (tz > sz) continue;  /* forward (downward) relocation only */
            int n = nn_count(tx, ty, tz, s0);
            if (n < 1) continue;
            if (n > bn) { bn = n; best = t; ties = 1; }
            else if (n == bn && urand() * (++ties) < 1.0) best = t;
        }
        if (best < 0) continue;
        occ[s0] = 0; occ[best] = 1;
        update_around(s0); update_around(best);
    }
}

static void snapshot(const char *prefix, double ml, double time) {
    int16_t *h = malloc(sizeof(int16_t) * L * L);
    double mean = 0, var = 0;
    for (int y = 0; y < L; y++) for (int x = 0; x < L; x++) {
        int z = maxtop + 1; if (z > H - 1) z = H - 1;
        while (z > 0 && !occ[IDX(x, y, z)]) z--;
        h[y * L + x] = (int16_t)z; mean += z;
    }
    mean /= (double)L * L;
    for (int i = 0; i < L * L; i++) var += (h[i] - mean) * (h[i] - mean);
    var /= (double)L * L;
    double sig = sqrt(var);
    int zc = (int)floor(mean - 3 * sig);
    double rho = -1;
    if (zc >= 3) {
        int64_t n = 0;
        for (int z = 1; z <= zc; z++) for (int y = 0; y < L; y++) for (int x = 0; x < L; x++) n += occ[IDX(x, y, z)];
        rho = (double)n / ((double)zc * L * L);
    }
    /* steady-state density: slab of 30 layers just below the rough surface zone */
    double rho_slab = -1;
    if (zc >= 3) {
        int z0 = zc - 29; if (z0 < 1) z0 = 1;
        int64_t n = 0;
        for (int z = z0; z <= zc; z++) for (int y = 0; y < L; y++) for (int x = 0; x < L; x++) n += occ[IDX(x, y, z)];
        rho_slab = (double)n / ((double)(zc - z0 + 1) * L * L);
    }
    char fn[512]; snprintf(fn, sizeof fn, "%s_ml%06.1f.bin", prefix, ml);
    FILE *f = fopen(fn, "wb"); fwrite(h, sizeof(int16_t), (size_t)L * L, f); fclose(f);
    printf("%.3f %.4f %.4f %.5f %.6e %.5f\n", ml, mean, sig, rho, time, rho_slab);
    fflush(stdout); free(h);
}

int main(int argc, char **argv) {
    /* defaults */
    L = 64; H = 400; double ml_total = 50; int nsnap = 10; uint64_t sd = 1;
    const char *prefix = "run";
    for (int i = 1; i + 1 < argc; i += 2) {
        const char *k = argv[i]; double v = atof(argv[i + 1]);
        if (!strcmp(k, "-L")) L = (int)v; else if (!strcmp(k, "-H")) H = (int)v;
        else if (!strcmp(k, "-ml")) ml_total = v; else if (!strcmp(k, "-snaps")) nsnap = (int)v;
        else if (!strcmp(k, "-T")) T = v; else if (!strcmp(k, "-Eb")) Eb = v; else if (!strcmp(k, "-E0")) E0 = v;
        else if (!strcmp(k, "-nu0")) nu0 = v; else if (!strcmp(k, "-F")) F = v;
        else if (!strcmp(k, "-thdep")) th_dep = v * M_PI / 180; else if (!strcmp(k, "-phidep")) phi_dep = v < 0 ? -1 : v * M_PI / 180;
        else if (!strcmp(k, "-ionratio")) ion_ratio = v; else if (!strcmp(k, "-Eion")) E_ion = v;
        else if (!strcmp(k, "-thion")) th_ion = v * M_PI / 180; else if (!strcmp(k, "-Ed")) Ed = v;
        else if (!strcmp(k, "-Q")) Qs = v; else if (!strcmp(k, "-Eth")) Eth = v; else if (!strcmp(k, "-f")) fang = v;
        else if (!strcmp(k, "-rc")) rc = v; else if (!strcmp(k, "-kcap")) kcap = v; else if (!strcmp(k, "-ntr")) ntr = (int)v; else if (!strcmp(k, "-rtr")) rtr = v; else if (!strcmp(k, "-pext")) pext = v; else if (!strcmp(k, "-lw")) lw = (int)v; else if (!strcmp(k, "-fscat")) fscat = v; else if (!strcmp(k, "-Rp100")) Rp100 = v; else if (!strcmp(k, "-slice")) dump_slice = (int)v; else if (!strcmp(k, "-rd")) rd_mode = (int)v;
        else if (!strcmp(k, "-seed")) sd = (uint64_t)v; else if (!strcmp(k, "-out")) prefix = argv[i + 1];
        else { fprintf(stderr, "unknown option %s\n", k); return 1; }
    }
    seed(sd);
    int64_t N = (int64_t)L * L * H;
    occ = calloc(N, 1); cls = calloc(N, 1); where = malloc(sizeof(int32_t) * N);
    for (int64_t i = 0; i < N; i++) where[i] = -1;
    for (int c = 1; c <= 4; c++) { list[c] = malloc(sizeof(int32_t) * N / 2 + 16); cnt[c] = 0; }
    for (int y = 0; y < L; y++) for (int x = 0; x < L; x++) occ[IDX(x, y, 0)] = 1;  /* substrate */
    const double kB = 8.617333262e-5;
    for (int c = 1; c <= 4; c++) {
        k_rate[c] = rd_mode ? 0 : nu0 * exp(-(E0 + c * Eb) / (kB * T));
        if (kcap > 0 && k_rate[c] > kcap) k_rate[c] = kcap;
    }
    double Rdep = F * L * L, Rion = ion_ratio * F * L * L;
    int64_t ndep = 0, ntot = (int64_t)(ml_total * L * L);
    double time = 0; int snap = 1;
    printf("# ML mean_h sigma rho_whole time_s rho_slab\n");
    while (ndep < ntot) {
        double Rdiff = 0; for (int c = 1; c <= 4; c++) Rdiff += cnt[c] * k_rate[c];
        double Rt = Rdep + Rion + Rdiff;
        time += -log(1.0 - urand()) / Rt;
        double u = urand() * Rt;
        if (u < Rdep) { deposit(); ndep++; }
        else if (u < Rdep + Rion) ion();
        else hop();
        if (ndep >= (int64_t)((double)snap / nsnap * ntot) && snap <= nsnap) {
            snapshot(prefix, (double)ndep / ((double)L * L), time); snap++;
        }
    }
    if (dump_slice) {  /* x-z cross-section at y = L/2 (uint8, H rows x L cols) */
        char fn[512]; snprintf(fn, sizeof fn, "%s_slice.bin", prefix);
        FILE *f = fopen(fn, "wb");
        for (int z = 0; z < H; z++) for (int x = 0; x < L; x++) fputc(occ[IDX(x, L / 2, z)], f);
        fclose(f);
    }
    if (dump_slice) {  /* x-z cross-section at y = L/2 (uint8, H rows x L cols) */
        char fn[512]; snprintf(fn, sizeof fn, "%s_slice.bin", prefix);
        FILE *f = fopen(fn, "wb");
        for (int z = 0; z < H; z++) for (int x = 0; x < L; x++) fputc(occ[IDX(x, L / 2, z)], f);
        fclose(f);
    }
    return 0;
}
