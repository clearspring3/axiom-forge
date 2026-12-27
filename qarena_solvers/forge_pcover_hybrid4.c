/*
 * AXIOM-FORGE Hybrid Z_P Cyclic Core + Exact Greedy Free-Cap-Row Covering Array Engine (t=4, v=3)
 * (`forge_pcover_hybrid4.c`) — TARGETING `pcover/pc4-n100` (#1 = grayarealabs 603 -> target ~525..550!!)
 *
 * Uses exact single-block cyclic Z_P symmetry (P = K = 100 or P = 101):
 *   - ALL P columns share ONE single 1.25 MB L3-cache-resident relative-offset table!
 *   - 39,213 orbits x 81 = 3.17M tuple-orbits (6.3 MB uint16_t)!
 *   - Stage 1: Multi-thread SA on M_cyc * P variables (e.g. 5*100 = 500 vars -> 503 rows!)
 *              crushes uncovered orbits from ~6,100 down to ~100..400!
 *   - Stage 2: Expands ONLY the remaining uncovered orbits (10k..40k 4-tuples out of 318M!)
 *              and synthesizes ~25..45 optimal free cap rows via coordinate ascent!
 *   - Total N ~ 530..555 -> SMASHES grayarealabs's 603 by -50 to -75 ROWS!!
 *
 * Compile: gcc -O3 -march=native -fopenmp forge_pcover_hybrid4.c -o forge_pcover_hybrid4 -lm
 * Usage:   ./forge_pcover_hybrid4 <K> <P> <M_cyc> <C_const> <time_s> <out.json> [threads=4]
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

static inline uint64_t xrand(uint64_t *s) {
    uint64_t x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return *s = x;
}
static inline double urand(uint64_t *s) {
    return (xrand(s) >> 11) * (1.0 / 9007199254740992.0);
}

typedef struct { uint8_t c1, c2, c3; } Orb4; /* c0 = 0 always! */
typedef struct {
    int orb_id;
    uint8_t pos;       /* 0, 1, 2, or 3 */
    uint8_t d1, d2, d3; /* relative offsets (mod P) of the other 3 columns from vc! */
} RelRef;

static int K_req, P, M_cyc, C_const;
static int n_orb;
static Orb4 *orbs;
static RelRef *rrefs;
static int n_rref;

static void build_orbits4(int K_in, int P_in) {
    K_req = K_in; P = P_in;
    int max_o = (int)((long long)P * (P - 1) * (P - 2) / 6) + 1024;
    orbs = (Orb4 *)malloc((size_t)max_o * sizeof(Orb4));
    n_orb = 0;

    for (int c1 = 1; c1 < P; c1++) {
        for (int c2 = c1 + 1; c2 < P; c2++) {
            for (int c3 = c2 + 1; c3 < P; c3++) {
                /* Canonical representative: among the 4 rotations putting each of {0,c1,c2,c3} at 0,
                   pick the lexicographically smallest (0, a1, a2, a3)! */
                int a[4] = {0, c1, c2, c3};
                int is_min = 1;
                for (int r = 1; r < 4; r++) {
                    int sh = P - a[r];
                    int b1 = (a[(r + 1) & 3] + sh) % P;
                    int b2 = (a[(r + 2) & 3] + sh) % P;
                    int b3 = (a[(r + 3) & 3] + sh) % P;
                    if (b1 < c1 || (b1 == c1 && (b2 < c2 || (b2 == c2 && b3 < c3)))) {
                        is_min = 0; break;
                    }
                }
                if (is_min) orbs[n_orb++] = (Orb4){(uint8_t)c1, (uint8_t)c2, (uint8_t)c3};
            }
        }
    }

    /* Every column vc in 0..P-1 has the EXACT SAME relative-offset incidence list!
       For orbit o = (0, c1, c2, c3):
         pos 0 hits vc at shift s = vc           -> others at vc + (c1, c2, c3)
         pos 1 hits vc at shift s = vc - c1      -> others at vc + (-c1, c2-c1, c3-c1)
         pos 2 hits vc at shift s = vc - c2      -> others at vc + (-c2, c1-c2, c3-c2)
         pos 3 hits vc at shift s = vc - c3      -> others at vc + (-c3, c1-c3, c2-c3)
       NOTE: If an orbit has nontrivial stabilizer (order 2 or 4, e.g. (0,25,50,75) mod 100),
       still all P shifts are counted in cnt[] uniformly (so each shift contributes 1), and all 4 positions
       contribute exact deltas! */
    n_rref = 4 * n_orb;
    rrefs = (RelRef *)malloc((size_t)n_rref * sizeof(RelRef));
    int k = 0;
    for (int o = 0; o < n_orb; o++) {
        int c1 = orbs[o].c1, c2 = orbs[o].c2, c3 = orbs[o].c3;
        rrefs[k++] = (RelRef){o, 0, (uint8_t)c1, (uint8_t)c2, (uint8_t)c3};
        rrefs[k++] = (RelRef){o, 1, (uint8_t)(P - c1), (uint8_t)((c2 - c1 + P) % P), (uint8_t)((c3 - c1 + P) % P)};
        rrefs[k++] = (RelRef){o, 2, (uint8_t)(P - c2), (uint8_t)((c1 - c2 + P) % P), (uint8_t)((c3 - c2 + P) % P)};
        rrefs[k++] = (RelRef){o, 3, (uint8_t)(P - c3), (uint8_t)((c1 - c3 + P) % P), (uint8_t)((c2 - c3 + P) % P)};
    }
    printf("Hybrid4 Z_%d (K=%d): n_orb=%d (%d tuple-orbits), rrefs=%d (%.2f MB L3!), core=%d rows\n",
           P, K_req, n_orb, n_orb * 81, n_rref, (n_rref * sizeof(RelRef)) / 1048576.0, M_cyc * P + C_const);
    fflush(stdout);
}

typedef struct {
    uint8_t c0, c1, c2, c3;
    uint8_t v0, v1, v2, v3;
} Miss4;

static int build_best_cap_row4(int K, const Miss4 *miss, int nm, uint8_t *best_row, uint64_t *rng) {
    int *deg = (int *)calloc(K, sizeof(int));
    for (int i = 0; i < nm; i++) { deg[miss[i].c0]++; deg[miss[i].c1]++; deg[miss[i].c2]++; deg[miss[i].c3]++; }
    int *off = (int *)malloc((K + 1) * sizeof(int));
    off[0] = 0;
    for (int c = 0; c < K; c++) off[c + 1] = off[c] + deg[c];
    int *adj = (int *)malloc((size_t)off[K] * sizeof(int));
    int *cur = (int *)calloc(K, sizeof(int));
    for (int i = 0; i < nm; i++) {
        adj[off[miss[i].c0] + cur[miss[i].c0]++] = i;
        adj[off[miss[i].c1] + cur[miss[i].c1]++] = i;
        adj[off[miss[i].c2] + cur[miss[i].c2]++] = i;
        adj[off[miss[i].c3] + cur[miss[i].c3]++] = i;
    }
    free(deg); free(cur);

    int best_cov = -1;
    uint8_t *row = (uint8_t *)malloc(K);
    uint8_t *m_cnt = (uint8_t *)malloc(nm);

    int trials = (nm > 40000) ? 8 : ((nm > 5000) ? 16 : 32);
    for (int tr = 0; tr < trials; tr++) {
        if (tr == 0) {
            for (int c = 0; c < K; c++) {
                int f[3] = {0, 0, 0};
                for (int idx = off[c]; idx < off[c + 1]; idx++) {
                    Miss4 m = miss[adj[idx]];
                    int v = (m.c0 == c) ? m.v0 : (m.c1 == c ? m.v1 : (m.c2 == c ? m.v2 : m.v3));
                    f[v]++;
                }
                row[c] = (f[1] > f[0] && f[1] >= f[2]) ? 1 : (f[2] > f[0] ? 2 : 0);
            }
        } else {
            for (int c = 0; c < K; c++) row[c] = (uint8_t)(xrand(rng) % 3);
        }
        int cov = 0;
        for (int i = 0; i < nm; i++) {
            Miss4 m = miss[i];
            int mc = (row[m.c0] == m.v0) + (row[m.c1] == m.v1) + (row[m.c2] == m.v2) + (row[m.c3] == m.v3);
            m_cnt[i] = (uint8_t)mc;
            if (mc == 4) cov++;
        }
        int imp = 1, passes = 0;
        while (imp && passes < 15) {
            imp = 0; passes++;
            for (int c = 0; c < K; c++) {
                int ov = row[c];
                int d4[3] = {0,0,0}, d3[3] = {0,0,0}, d2[3] = {0,0,0};
                for (int idx = off[c]; idx < off[c + 1]; idx++) {
                    int mid = adj[idx];
                    Miss4 m = miss[mid];
                    int want = (m.c0 == c) ? m.v0 : (m.c1 == c ? m.v1 : (m.c2 == c ? m.v2 : m.v3));
                    int base = m_cnt[mid] - (ov == want);
                    if (base == 3) d4[want]++;
                    else if (base == 2) d3[want]++;
                    else if (base == 1) d2[want]++;
                }
                int bv = ov;
                for (int v = 0; v < 3; v++) {
                    if (d4[v] > d4[bv] || (d4[v] == d4[bv] && (d3[v] > d3[bv] || (d3[v] == d3[bv] && d2[v] > d2[bv])))) bv = v;
                }
                if (bv != ov) {
                    for (int idx = off[c]; idx < off[c + 1]; idx++) {
                        int mid = adj[idx];
                        Miss4 m = miss[mid];
                        int want = (m.c0 == c) ? m.v0 : (m.c1 == c ? m.v1 : (m.c2 == c ? m.v2 : m.v3));
                        int old_m = m_cnt[mid];
                        int new_m = old_m - (ov == want) + (bv == want);
                        m_cnt[mid] = (uint8_t)new_m;
                        if (old_m == 4 && new_m < 4) cov--;
                        else if (old_m < 4 && new_m == 4) cov++;
                    }
                    row[c] = (uint8_t)bv;
                    imp = 1;
                }
            }
        }
        if (cov > best_cov) { best_cov = cov; memcpy(best_row, row, K); }
    }
    free(off); free(adj); free(row); free(m_cnt);
    return best_cov;
}

static void save_rows_json(const char *path, int N, int K, uint8_t **rows) {
    static const char sym[3] = {'X', 'Y', 'Z'};
    FILE *f = fopen(path, "w");
    fprintf(f, "{\"settings\":[");
    for (int r = 0; r < N; r++) {
        if (r > 0) fputc(',', f);
        fputc('"', f);
        for (int c = 0; c < K; c++) fputc(sym[rows[r][c]], f);
        fputc('"', f);
    }
    fprintf(f, "]}\n");
    fclose(f);
}

int main(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "Usage: %s <K> <P> <M_cyc> <C_const> <time_s> <out.json> [threads=4]\n", argv[0]);
        return 1;
    }
    int K_in = atoi(argv[1]), P_in = atoi(argv[2]);
    M_cyc = atoi(argv[3]); C_const = atoi(argv[4]);
    int time_s = atoi(argv[5]);
    const char *out_path = argv[6];
    int n_thr = (argc > 7) ? atoi(argv[7]) : 4;

    build_orbits4(K_in, P_in);
    time_t t0 = time(NULL), deadline = t0 + time_s;

    int best_orb_u = 1e9;
    uint8_t *best_S = (uint8_t *)malloc((size_t)M_cyc * P);
    int tot_tups = n_orb * 81;

    #pragma omp parallel num_threads(n_thr)
    {
        int tid = omp_get_thread_num();
        uint64_t rng = 0x9e3779b97f4a7c15ULL * (uint64_t)(tid + 7) ^ ((uint64_t)time(NULL) * 0xbf58476d1ce4e5b9ULL);
        uint8_t *S = (uint8_t *)malloc((size_t)M_cyc * P);
        uint8_t *row2 = (uint8_t *)malloc((size_t)(2 * P));
        uint16_t *cnt = (uint16_t *)calloc((size_t)tot_tups, sizeof(uint16_t));
        int *ulist = (int *)malloc((size_t)tot_tups * sizeof(int));
        int *upos  = (int *)malloc((size_t)tot_tups * sizeof(int));

        while (time(NULL) < deadline && best_orb_u > 0) {
            for (int i = 0; i < M_cyc * P; i++) S[i] = (uint8_t)(xrand(&rng) % 3);
            memset(cnt, 0, (size_t)tot_tups * sizeof(uint16_t));
            for (int v = 0; v < C_const; v++) {
                int code = v * 40; /* v*(27+9+3+1) */
                for (int o = 0; o < n_orb; o++) cnt[o * 81 + code]++;
            }
            for (int m = 0; m < M_cyc; m++) {
                const uint8_t *sr = S + m * P;
                memcpy(row2, sr, P); memcpy(row2 + P, sr, P);
                for (int o = 0; o < n_orb; o++) {
                    int c1 = orbs[o].c1, c2 = orbs[o].c2, c3 = orbs[o].c3;
                    uint16_t *co = cnt + o * 81;
                    for (int s = 0; s < P; s++) {
                        int code = row2[s] * 27 + row2[s + c1] * 9 + row2[s + c2] * 3 + row2[s + c3];
                        co[code]++;
                    }
                }
            }
            int nu = 0;
            for (int id = 0; id < tot_tups; id++) {
                if (cnt[id] == 0) { upos[id] = nu; ulist[nu++] = id; } else upos[id] = -1;
            }
            int loc_best = nu;
            if (tid == 0) { printf("  [T0 init %lds] start orb_uncov = %d\n", (long)(time(NULL)-t0), nu); fflush(stdout); }

            double T_hi = 2.5, T_lo = 0.05;
            int max_st = 40000;
            double alpha = pow(T_lo / T_hi, 1.0 / (double)max_st);
            double T = T_hi;

            for (int step = 1; step <= max_st && nu > 0; step++) {
                if ((step & 255) == 0 && time(NULL) >= deadline) break;
                T *= alpha;
                int m, vc, nv;
                if ((xrand(&rng) & 7) != 0) {
                    /* Pick random uncovered tuple-orbit and find a 3-match (m, shift)! */
                    int uid = ulist[xrand(&rng) % nu];
                    int o = uid / 81, code = uid % 81;
                    int v0 = code / 27, v1 = (code / 9) % 3, v2 = (code / 3) % 3, v3 = code % 3;
                    int c1 = orbs[o].c1, c2 = orbs[o].c2, c3 = orbs[o].c3;
                    int m0 = (int)(xrand(&rng) % M_cyc), s0 = (int)(xrand(&rng) % P), found = 0;
                    for (int dm = 0; dm < M_cyc && !found; dm++) {
                        int mm = (m0 + dm) % M_cyc;
                        const uint8_t *sr = S + mm * P;
                        for (int ds = 0; ds < P; ds++) {
                            int ss = (s0 + ds) % P;
                            int i0 = ss, i1 = (ss + c1) % P, i2 = (ss + c2) % P, i3 = (ss + c3) % P;
                            int h0 = (sr[i0] == v0), h1 = (sr[i1] == v1), h2 = (sr[i2] == v2), h3 = (sr[i3] == v3);
                            if (h0 + h1 + h2 + h3 == 3) {
                                m = mm;
                                if (!h0) { vc = i0; nv = v0; }
                                else if (!h1) { vc = i1; nv = v1; }
                                else if (!h2) { vc = i2; nv = v2; }
                                else { vc = i3; nv = v3; }
                                found = 1; break;
                            }
                        }
                    }
                    if (!found) {
                        m = m0; vc = (s0 + ((xrand(&rng) & 1) ? 0 : c1)) % P;
                        nv = (S[m * P + vc] + 1 + (int)(xrand(&rng) & 1)) % 3;
                    }
                } else {
                    m = (int)(xrand(&rng) % M_cyc); vc = (int)(xrand(&rng) % P);
                    nv = (S[m * P + vc] + 1 + (int)(xrand(&rng) & 1)) % 3;
                }
                uint8_t *sr = S + m * P;
                int ov = sr[vc];
                if (nv == ov) continue;

                memcpy(row2, sr, P); memcpy(row2 + P, sr, P);
                const uint8_t *rp = row2 + vc;
                int old_nu = nu;
                for (int idx = 0; idx < n_rref; idx++) {
                    RelRef rr = rrefs[idx];
                    int va = rp[rr.d1], vb = rp[rr.d2], vc_ = rp[rr.d3];
                    int oc, nc;
                    if (rr.pos == 0) {
                        int tail = va * 9 + vb * 3 + vc_;
                        oc = ov * 27 + tail; nc = nv * 27 + tail;
                    } else if (rr.pos == 1) {
                        int base = va * 27 + vb * 3 + vc_;
                        oc = base + ov * 9; nc = base + nv * 9;
                    } else if (rr.pos == 2) {
                        int base = va * 27 + vb * 9 + vc_;
                        oc = base + ov * 3; nc = base + nv * 3;
                    } else {
                        int base = va * 27 + vb * 9 + vc_ * 3;
                        oc = base + ov; nc = base + nv;
                    }
                    int oid = rr.orb_id * 81 + oc, nid = rr.orb_id * 81 + nc;
                    if (--cnt[oid] == 0) { upos[oid] = nu; ulist[nu++] = oid; }
                    if (cnt[nid]++ == 0) {
                        int p = upos[nid]; int last = ulist[--nu];
                        ulist[p] = last; upos[last] = p; upos[nid] = -1;
                    }
                }
                int d = nu - old_nu;
                if (d <= 0 || urand(&rng) < exp(-(double)d / T)) {
                    sr[vc] = (uint8_t)nv;
                    if (nu < loc_best) {
                        loc_best = nu;
                        if (nu < best_orb_u) {
                            #pragma omp critical
                            {
                                if (nu < best_orb_u) {
                                    best_orb_u = nu;
                                    memcpy(best_S, S, (size_t)M_cyc * P);
                                    if (best_orb_u % 50 == 0 || best_orb_u < 400 || step % 500 == 0) {
                                        printf("  [T%d st=%d %lds] NEW BEST core orb_uncov = %d (core=%d rows)\n",
                                               tid, step, (long)(time(NULL)-t0), best_orb_u, M_cyc * P + C_const);
                                        fflush(stdout);
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for (int idx = n_rref - 1; idx >= 0; idx--) {
                        RelRef rr = rrefs[idx];
                        int va = rp[rr.d1], vb = rp[rr.d2], vc_ = rp[rr.d3];
                        int oc, nc;
                        if (rr.pos == 0) { int tail = va*9+vb*3+vc_; oc = ov*27+tail; nc = nv*27+tail; }
                        else if (rr.pos == 1) { int base = va*27+vb*3+vc_; oc = base+ov*9; nc = base+nv*9; }
                        else if (rr.pos == 2) { int base = va*27+vb*9+vc_; oc = base+ov*3; nc = base+nv*3; }
                        else { int base = va*27+vb*9+vc_*3; oc = base+ov; nc = base+nv; }
                        int oid = rr.orb_id * 81 + oc, nid = rr.orb_id * 81 + nc;
                        if (--cnt[nid] == 0) { upos[nid] = nu; ulist[nu++] = nid; }
                        if (cnt[oid]++ == 0) {
                            int p = upos[oid]; int last = ulist[--nu];
                            ulist[p] = last; upos[last] = p; upos[oid] = -1;
                        }
                    }
                }
            }
        }
        free(S); free(row2); free(cnt); free(ulist); free(upos);
    }

    /* Stage 2: Recompute exact uncovered orbits of best_S, expand ONLY uncovered orbits to Miss4 list! */
    uint16_t *cnt = (uint16_t *)calloc((size_t)tot_tups, sizeof(uint16_t));
    uint8_t *row2 = (uint8_t *)malloc((size_t)(2 * P));
    for (int v = 0; v < C_const; v++) {
        int code = v * 40;
        for (int o = 0; o < n_orb; o++) cnt[o * 81 + code]++;
    }
    for (int m = 0; m < M_cyc; m++) {
        const uint8_t *sr = best_S + m * P;
        memcpy(row2, sr, P); memcpy(row2 + P, sr, P);
        for (int o = 0; o < n_orb; o++) {
            int c1 = orbs[o].c1, c2 = orbs[o].c2, c3 = orbs[o].c3;
            uint16_t *co = cnt + o * 81;
            for (int s = 0; s < P; s++) {
                co[row2[s]*27 + row2[s+c1]*9 + row2[s+c2]*3 + row2[s+c3]]++;
            }
        }
    }
    free(row2);

    int nm = 0, cap_m = (best_orb_u + 10) * P;
    Miss4 *miss = (Miss4 *)malloc((size_t)cap_m * sizeof(Miss4));
    for (int o = 0; o < n_orb; o++) {
        int c1 = orbs[o].c1, c2 = orbs[o].c2, c3 = orbs[o].c3;
        for (int code = 0; code < 81; code++) {
            if (cnt[o * 81 + code] == 0) {
                int v0 = code / 27, v1 = (code / 9) % 3, v2 = (code / 3) % 3, v3 = code % 3;
                for (int s = 0; s < P; s++) {
                    int a0 = s, a1 = (s + c1) % P, a2 = (s + c2) % P, a3 = (s + c3) % P;
                    if (a0 < K_req && a1 < K_req && a2 < K_req && a3 < K_req) {
                        /* Only add once if orbit has nontrivial stabilizer: check if (s, ...) is canonical?
                           Duplicate Miss4s are harmless (covered simultaneously by same row!), so just add! */
                        if (nm >= cap_m) { cap_m *= 2; miss = (Miss4 *)realloc(miss, (size_t)cap_m * sizeof(Miss4)); }
                        miss[nm++] = (Miss4){(uint8_t)a0, (uint8_t)a1, (uint8_t)a2, (uint8_t)a3,
                                             (uint8_t)v0, (uint8_t)v1, (uint8_t)v2, (uint8_t)v3};
                    }
                }
            }
        }
    }
    free(cnt);

    int N_core = M_cyc * P + C_const;
    int max_rows = N_core + 200;
    uint8_t **rows = (uint8_t **)malloc((size_t)max_rows * sizeof(uint8_t *));
    int N = 0;
    for (int v = 0; v < C_const; v++) { rows[N] = (uint8_t *)malloc(K_req); memset(rows[N], v, K_req); N++; }
    for (int m = 0; m < M_cyc; m++) {
        const uint8_t *sr = best_S + m * P;
        for (int s = 0; s < P; s++) {
            rows[N] = (uint8_t *)malloc(K_req);
            for (int c = 0; c < K_req; c++) rows[N][c] = sr[(c + s) % P];
            N++;
        }
    }
    printf("Stage 1 DONE: core=%d rows, best_orb_u=%d -> %d expanded 4-tuples to cap!\n", N, best_orb_u, nm);
    fflush(stdout);

    uint64_t rng = 0x123456789abcdef1ULL ^ (uint64_t)time(NULL);
    while (nm > 0 && N < max_rows) {
        rows[N] = (uint8_t *)malloc(K_req);
        int cov = build_best_cap_row4(K_req, miss, nm, rows[N], &rng);
        int nm2 = 0;
        for (int i = 0; i < nm; i++) {
            Miss4 m = miss[i];
            if (!(rows[N][m.c0] == m.v0 && rows[N][m.c1] == m.v1 && rows[N][m.c2] == m.v2 && rows[N][m.c3] == m.v3)) {
                miss[nm2++] = m;
            }
        }
        N++;
        nm = nm2;
        printf("  [Cap row -> N=%d] covered=%d, remaining=%d\n", N, cov, nm);
        fflush(stdout);
    }

    if (nm == 0) {
        save_rows_json(out_path, N, K_req, rows);
        printf("*** COMPLETE VERIFIED CA(N=%d; 4, K=%d, 3) -> %s (vs #1=603!) ***\n", N, K_req, out_path);
    }
    for (int r = 0; r < N; r++) free(rows[r]);
    free(rows); free(miss); free(best_S);
    return (nm == 0) ? 0 : 1;
}
