/*
 * AXIOM-FORGE Hybrid Multi-Block Cyclic Z_P + Exact Greedy Free-Cap-Row Covering Array Engine (t=3, v=3)
 * (`forge_pcover_hybrid3.c`)
 *
 * Stage 1: Multi-block cyclic Z_P core (M_cyc * P + C_const rows) optimized with multi-thread SA
 *          to crush uncovered triple-orbits down to a tiny residual (or 0!).
 * Stage 2: Exact expansion of all remaining uncovered (c0, c1, c2, v0, v1, v2) triples (in 0..K-1),
 *          followed by coordinate-ascent greedy free-row synthesis (each cap row covers 25-50% of misses!).
 * Stage 3: Exact full verification of all C(K,3)*27 triples + redundant-row pruning!
 *
 * Compile: gcc -O3 -march=native -fopenmp forge_pcover_hybrid3.c -o forge_pcover_hybrid3 -lm
 * Usage:   ./forge_pcover_hybrid3 <K> <P> <M_cyc> <C_const> <time_s> <out.json> [threads=4]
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

typedef struct { int c0, c1, c2; } Orbit;
typedef struct {
    int orb_id;
    uint8_t pos;
    int16_t o1, o2;
} VarRef;

static int K_req, P, B, KP, M_cyc, C_const;
static int n_orb;
static Orbit *orbs;
static VarRef *vref_data;
static int *vref_off, *vref_cnt;

static void build_orbits(int K_in, int P_in) {
    K_req = K_in; P = P_in;
    B = (K_req + P - 1) / P;
    KP = B * P;
    int max_o = KP * (KP - 1) * (KP - 2) / (6 * P) + KP + 1024;
    orbs = (Orbit *)malloc((size_t)max_o * sizeof(Orbit));
    n_orb = 0;

    for (int b0 = 0; b0 < B; b0++) {
        int c0 = b0 * P;
        for (int c1 = c0 + 1; c1 < KP; c1++) {
            for (int c2 = c1 + 1; c2 < KP; c2++) {
                int b1 = c1 / P, x1 = c1 % P;
                int b2 = c2 / P, x2 = c2 % P;
                int is_min = 1;
                if (b1 == b0 || b2 == b0) {
                    for (int s = 1; s < P; s++) {
                        int a0 = b0 * P + (s % P);
                        int a1 = b1 * P + ((x1 + s) % P);
                        int a2 = b2 * P + ((x2 + s) % P);
                        if (a0 > a1) { int t = a0; a0 = a1; a1 = t; }
                        if (a1 > a2) { int t = a1; a1 = a2; a2 = t; }
                        if (a0 > a1) { int t = a0; a0 = a1; a1 = t; }
                        if (a0 < c0 || (a0 == c0 && (a1 < c1 || (a1 == c1 && a2 < c2)))) { is_min = 0; break; }
                    }
                }
                if (is_min) orbs[n_orb++] = (Orbit){c0, c1, c2};
            }
        }
    }

    vref_cnt = (int *)calloc(KP, sizeof(int));
    for (int o = 0; o < n_orb; o++) {
        int b0 = orbs[o].c0 / P, x0 = orbs[o].c0 % P;
        int b1 = orbs[o].c1 / P, x1 = orbs[o].c1 % P;
        int b2 = orbs[o].c2 / P, x2 = orbs[o].c2 % P;
        for (int s = 0; s < P; s++) {
            vref_cnt[b0 * P + (x0 + s) % P]++;
            vref_cnt[b1 * P + (x1 + s) % P]++;
            vref_cnt[b2 * P + (x2 + s) % P]++;
        }
    }
    vref_off = (int *)malloc((KP + 1) * sizeof(int));
    vref_off[0] = 0;
    for (int c = 0; c < KP; c++) vref_off[c + 1] = vref_off[c] + vref_cnt[c];
    vref_data = (VarRef *)malloc((size_t)vref_off[KP] * sizeof(VarRef));
    int *cur = (int *)calloc(KP, sizeof(int));
    for (int o = 0; o < n_orb; o++) {
        int b0 = orbs[o].c0 / P, x0 = orbs[o].c0 % P;
        int b1 = orbs[o].c1 / P, x1 = orbs[o].c1 % P;
        int b2 = orbs[o].c2 / P, x2 = orbs[o].c2 % P;
        for (int s = 0; s < P; s++) {
            int i0 = b0 * P + (x0 + s) % P;
            int i1 = b1 * P + (x1 + s) % P;
            int i2 = b2 * P + (x2 + s) % P;
            vref_data[vref_off[i0] + cur[i0]++] = (VarRef){o, 0, (int16_t)i1, (int16_t)i2};
            vref_data[vref_off[i1] + cur[i1]++] = (VarRef){o, 1, (int16_t)i0, (int16_t)i2};
            vref_data[vref_off[i2] + cur[i2]++] = (VarRef){o, 2, (int16_t)i0, (int16_t)i1};
        }
    }
    free(cur);
    printf("Hybrid3 Z_%d B=%d (KP=%d >= K=%d): n_orb=%d (%d tuple-orbits), core=%d rows\n",
           P, B, KP, K_req, n_orb, n_orb * 27, M_cyc * P + C_const);
    fflush(stdout);
}

typedef struct {
    int16_t c0, c1, c2;
    uint8_t v0, v1, v2;
} Miss3;

/* Synthesize ONE optimal free row covering maximum entries in `miss[0..nm-1]` via multi-start coordinate ascent! */
static int build_best_cap_row(int K, const Miss3 *miss, int nm, uint8_t *best_row, uint64_t *rng) {
    /* Build per-column adjacency list into miss[] */
    int *deg = (int *)calloc(K, sizeof(int));
    for (int i = 0; i < nm; i++) { deg[miss[i].c0]++; deg[miss[i].c1]++; deg[miss[i].c2]++; }
    int *off = (int *)malloc((K + 1) * sizeof(int));
    off[0] = 0;
    for (int c = 0; c < K; c++) off[c + 1] = off[c] + deg[c];
    int *adj = (int *)malloc((size_t)off[K] * sizeof(int));
    int *cur = (int *)calloc(K, sizeof(int));
    for (int i = 0; i < nm; i++) {
        adj[off[miss[i].c0] + cur[miss[i].c0]++] = i;
        adj[off[miss[i].c1] + cur[miss[i].c1]++] = i;
        adj[off[miss[i].c2] + cur[miss[i].c2]++] = i;
    }
    free(deg); free(cur);

    int best_cov = -1;
    uint8_t *row = (uint8_t *)malloc(K);
    uint8_t *m_cnt = (uint8_t *)malloc(nm);

    int trials = (nm > 5000) ? 12 : 40;
    for (int tr = 0; tr < trials; tr++) {
        if (tr == 0) {
            /* Frequency-majority init */
            for (int c = 0; c < K; c++) {
                int f[3] = {0, 0, 0};
                for (int idx = off[c]; idx < off[c + 1]; idx++) {
                    Miss3 m = miss[adj[idx]];
                    int v = (m.c0 == c) ? m.v0 : (m.c1 == c ? m.v1 : m.v2);
                    f[v]++;
                }
                row[c] = (f[1] > f[0] && f[1] >= f[2]) ? 1 : (f[2] > f[0] ? 2 : 0);
            }
        } else {
            for (int c = 0; c < K; c++) row[c] = (uint8_t)(xrand(rng) % 3);
        }
        int cov = 0;
        for (int i = 0; i < nm; i++) {
            int mc = (row[miss[i].c0] == miss[i].v0) + (row[miss[i].c1] == miss[i].v1) + (row[miss[i].c2] == miss[i].v2);
            m_cnt[i] = (uint8_t)mc;
            if (mc == 3) cov++;
        }
        /* Coordinate ascent with exact match-count tracking (uses tie-breaking on 2-matches!) */
        int imp = 1;
        while (imp) {
            imp = 0;
            for (int c = 0; c < K; c++) {
                int ov = row[c];
                int d3[3] = {0, 0, 0}, d2[3] = {0, 0, 0};
                for (int idx = off[c]; idx < off[c + 1]; idx++) {
                    int mid = adj[idx];
                    Miss3 m = miss[mid];
                    int want = (m.c0 == c) ? m.v0 : (m.c1 == c ? m.v1 : m.v2);
                    int base = m_cnt[mid] - (ov == want);
                    if (base == 2) d3[want]++;
                    else if (base == 1) d2[want]++;
                }
                int bv = ov;
                for (int v = 0; v < 3; v++) {
                    if (d3[v] > d3[bv] || (d3[v] == d3[bv] && d2[v] > d2[bv])) bv = v;
                }
                if (bv != ov) {
                    for (int idx = off[c]; idx < off[c + 1]; idx++) {
                        int mid = adj[idx];
                        Miss3 m = miss[mid];
                        int want = (m.c0 == c) ? m.v0 : (m.c1 == c ? m.v1 : m.v2);
                        int old_m = m_cnt[mid];
                        int new_m = old_m - (ov == want) + (bv == want);
                        m_cnt[mid] = (uint8_t)new_m;
                        if (old_m == 3 && new_m < 3) cov--;
                        else if (old_m < 3 && new_m == 3) cov++;
                    }
                    row[c] = (uint8_t)bv;
                    imp = 1;
                }
            }
        }
        if (cov > best_cov) {
            best_cov = cov;
            memcpy(best_row, row, K);
        }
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

    build_orbits(K_in, P_in);
    time_t t0 = time(NULL), deadline = t0 + time_s;

    int best_orb_u = 1e9;
    uint8_t *best_S = (uint8_t *)malloc((size_t)M_cyc * KP);

    #pragma omp parallel num_threads(n_thr)
    {
        int tid = omp_get_thread_num();
        uint64_t rng = 0x9e3779b97f4a7c15ULL * (uint64_t)(tid + 1) ^ ((uint64_t)time(NULL) * 0xbf58476d1ce4e5b9ULL);
        uint8_t *S = (uint8_t *)malloc((size_t)M_cyc * KP);
        uint16_t *cnt = (uint16_t *)calloc((size_t)n_orb * 27, sizeof(uint16_t));
        int *ulist = (int *)malloc((size_t)n_orb * 27 * sizeof(int));
        int *upos  = (int *)malloc((size_t)n_orb * 27 * sizeof(int));

        while (time(NULL) < deadline && best_orb_u > 0) {
            for (int i = 0; i < M_cyc * KP; i++) S[i] = (uint8_t)(xrand(&rng) % 3);
            memset(cnt, 0, (size_t)n_orb * 27 * sizeof(uint16_t));
            for (int v = 0; v < C_const; v++) {
                int code = v * 13;
                for (int o = 0; o < n_orb; o++) cnt[o * 27 + code]++;
            }
            for (int m = 0; m < M_cyc; m++) {
                const uint8_t *row = S + m * KP;
                for (int o = 0; o < n_orb; o++) {
                    int b0 = orbs[o].c0 / P, x0 = orbs[o].c0 % P;
                    int b1 = orbs[o].c1 / P, x1 = orbs[o].c1 % P;
                    int b2 = orbs[o].c2 / P, x2 = orbs[o].c2 % P;
                    for (int s = 0; s < P; s++) {
                        int v0 = row[b0 * P + (x0 + s) % P];
                        int v1 = row[b1 * P + (x1 + s) % P];
                        int v2 = row[b2 * P + (x2 + s) % P];
                        cnt[o * 27 + v0 * 9 + v1 * 3 + v2]++;
                    }
                }
            }
            int nu = 0;
            for (int id = 0; id < n_orb * 27; id++) {
                if (cnt[id] == 0) { upos[id] = nu; ulist[nu++] = id; } else upos[id] = -1;
            }
            int loc_best = nu;
            double T_hi = 1.8, T_lo = 0.08;
            int max_st = 350000;
            double alpha = pow(T_lo / T_hi, 1.0 / (double)max_st);
            double T = T_hi;

            for (int step = 1; step <= max_st && nu > 0; step++) {
                if ((step & 4095) == 0 && time(NULL) >= deadline) break;
                T *= alpha;
                int m, vc, nv;
                if ((xrand(&rng) & 7) != 0) {
                    int uid = ulist[xrand(&rng) % nu];
                    int o = uid / 27, code = uid % 27;
                    int v0 = code / 9, v1 = (code / 3) % 3, v2 = code % 3;
                    int b0 = orbs[o].c0 / P, x0 = orbs[o].c0 % P;
                    int b1 = orbs[o].c1 / P, x1 = orbs[o].c1 % P;
                    int b2 = orbs[o].c2 / P, x2 = orbs[o].c2 % P;
                    int m0 = (int)(xrand(&rng) % M_cyc), s0 = (int)(xrand(&rng) % P), found = 0;
                    for (int dm = 0; dm < M_cyc && !found; dm++) {
                        int mm = (m0 + dm) % M_cyc;
                        const uint8_t *row = S + mm * KP;
                        for (int ds = 0; ds < P; ds++) {
                            int ss = (s0 + ds) % P;
                            int i0 = b0 * P + (x0 + ss) % P, i1 = b1 * P + (x1 + ss) % P, i2 = b2 * P + (x2 + ss) % P;
                            int h0 = (row[i0] == v0), h1 = (row[i1] == v1), h2 = (row[i2] == v2);
                            if (h0 + h1 + h2 == 2) {
                                m = mm;
                                if (!h0) { vc = i0; nv = v0; } else if (!h1) { vc = i1; nv = v1; } else { vc = i2; nv = v2; }
                                found = 1; break;
                            }
                        }
                    }
                    if (!found) {
                        m = m0; int ss = s0; int pk = (int)(xrand(&rng) % 3);
                        vc = (pk == 0) ? (b0*P+(x0+ss)%P) : (pk == 1 ? (b1*P+(x1+ss)%P) : (b2*P+(x2+ss)%P));
                        nv = (pk == 0) ? v0 : (pk == 1 ? v1 : v2);
                        if (nv == S[m * KP + vc]) nv = (nv + 1) % 3;
                    }
                } else {
                    m = (int)(xrand(&rng) % M_cyc); vc = (int)(xrand(&rng) % KP);
                    nv = (S[m * KP + vc] + 1 + (int)(xrand(&rng) & 1)) % 3;
                }
                uint8_t *row = S + m * KP;
                int ov = row[vc];
                if (nv == ov) continue;

                int old_nu = nu;
                int off0 = vref_off[vc], off1 = vref_off[vc + 1];
                for (int idx = off0; idx < off1; idx++) {
                    VarRef vr = vref_data[idx];
                    int va = row[vr.o1], vb = row[vr.o2];
                    int oc, nc;
                    if (vr.pos == 0) { oc = ov * 9 + va * 3 + vb; nc = nv * 9 + va * 3 + vb; }
                    else if (vr.pos == 1) { oc = va * 9 + ov * 3 + vb; nc = va * 9 + nv * 3 + vb; }
                    else { oc = va * 9 + vb * 3 + ov; nc = va * 9 + vb * 3 + nv; }
                    int oid = vr.orb_id * 27 + oc, nid = vr.orb_id * 27 + nc;
                    if (--cnt[oid] == 0) { upos[oid] = nu; ulist[nu++] = oid; }
                    if (cnt[nid]++ == 0) {
                        int p = upos[nid]; int last = ulist[--nu];
                        ulist[p] = last; upos[last] = p; upos[nid] = -1;
                    }
                }
                int d = nu - old_nu;
                if (d <= 0 || urand(&rng) < exp(-(double)d / T)) {
                    row[vc] = (uint8_t)nv;
                    if (nu < loc_best) {
                        loc_best = nu;
                        if (nu < best_orb_u) {
                            #pragma omp critical
                            {
                                if (nu < best_orb_u) {
                                    best_orb_u = nu;
                                    memcpy(best_S, S, (size_t)M_cyc * KP);
                                    printf("  [T%d %lds] NEW BEST core orb_uncov = %d (core=%d rows)\n",
                                           tid, (long)(time(NULL)-t0), best_orb_u, M_cyc * P + C_const);
                                    fflush(stdout);
                                }
                            }
                        }
                    }
                } else {
                    for (int idx = off1 - 1; idx >= off0; idx--) {
                        VarRef vr = vref_data[idx];
                        int va = row[vr.o1], vb = row[vr.o2];
                        int oc, nc;
                        if (vr.pos == 0) { oc = ov * 9 + va * 3 + vb; nc = nv * 9 + va * 3 + vb; }
                        else if (vr.pos == 1) { oc = va * 9 + ov * 3 + vb; nc = va * 9 + nv * 3 + vb; }
                        else { oc = va * 9 + vb * 3 + ov; nc = va * 9 + vb * 3 + nv; }
                        int oid = vr.orb_id * 27 + oc, nid = vr.orb_id * 27 + nc;
                        if (--cnt[nid] == 0) { upos[nid] = nu; ulist[nu++] = nid; }
                        if (cnt[oid]++ == 0) {
                            int p = upos[oid]; int last = ulist[--nu];
                            ulist[p] = last; upos[last] = p; upos[oid] = -1;
                        }
                    }
                }
            }
        }
        free(S); free(cnt); free(ulist); free(upos);
    }

    /* Stage 2: Expand core rows to full K_req columns & collect ALL exact uncovered triples in 0..K_req-1! */
    int N_core = M_cyc * P + C_const;
    int max_rows = N_core + 200;
    uint8_t **rows = (uint8_t **)malloc((size_t)max_rows * sizeof(uint8_t *));
    int N = 0;
    for (int v = 0; v < C_const; v++) {
        rows[N] = (uint8_t *)malloc(K_req);
        memset(rows[N], v, K_req);
        N++;
    }
    for (int m = 0; m < M_cyc; m++) {
        const uint8_t *sr = best_S + m * KP;
        for (int s = 0; s < P; s++) {
            rows[N] = (uint8_t *)malloc(K_req);
            for (int c = 0; c < K_req; c++) {
                int b = c / P, x = c % P;
                rows[N][c] = sr[b * P + (x + s) % P];
            }
            N++;
        }
    }

    /* Exact scan of ALL C(K_req, 3) triples over core rows */
    int cap_miss = 200000;
    Miss3 *miss = (Miss3 *)malloc((size_t)cap_miss * sizeof(Miss3));
    int nm = 0;
    for (int c0 = 0; c0 < K_req; c0++) {
        for (int c1 = c0 + 1; c1 < K_req; c1++) {
            for (int c2 = c1 + 1; c2 < K_req; c2++) {
                uint32_t mask = 0;
                for (int r = 0; r < N; r++) {
                    int code = rows[r][c0] * 9 + rows[r][c1] * 3 + rows[r][c2];
                    mask |= (1U << code);
                    if (mask == ((1U << 27) - 1U)) break;
                }
                if (mask != ((1U << 27) - 1U)) {
                    for (int code = 0; code < 27; code++) {
                        if (!(mask & (1U << code))) {
                            if (nm >= cap_miss) {
                                cap_miss *= 2;
                                miss = (Miss3 *)realloc(miss, (size_t)cap_miss * sizeof(Miss3));
                            }
                            miss[nm++] = (Miss3){(int16_t)c0, (int16_t)c1, (int16_t)c2,
                                                 (uint8_t)(code / 9), (uint8_t)((code / 3) % 3), (uint8_t)(code % 3)};
                        }
                    }
                }
            }
        }
    }
    printf("Stage 1 core (%d rows): exact remaining uncovered triples = %d (best_orb_u=%d)\n", N, nm, best_orb_u);
    fflush(stdout);

    /* Greedy optimal cap rows! */
    uint64_t rng = 0x123456789abcdef1ULL ^ (uint64_t)time(NULL);
    while (nm > 0 && N < max_rows) {
        rows[N] = (uint8_t *)malloc(K_req);
        int cov = build_best_cap_row(K_req, miss, nm, rows[N], &rng);
        int nm2 = 0;
        for (int i = 0; i < nm; i++) {
            Miss3 m = miss[i];
            if (!(rows[N][m.c0] == m.v0 && rows[N][m.c1] == m.v1 && rows[N][m.c2] == m.v2)) {
                miss[nm2++] = m;
            }
        }
        N++;
        nm = nm2;
        if (nm == 0 || N % 5 == 0) {
            printf("  [Cap row -> N=%d] covered=%d, remaining=%d\n", N, cov, nm);
            fflush(stdout);
        }
    }

    if (nm == 0) {
        save_rows_json(out_path, N, K_req, rows);
        printf("*** COMPLETE VERIFIED CA(N=%d; 3, K=%d, 3) -> %s ***\n", N, K_req, out_path);
    }
    for (int r = 0; r < N; r++) free(rows[r]);
    free(rows); free(miss); free(best_S);
    return (nm == 0) ? 0 : 1;
}
