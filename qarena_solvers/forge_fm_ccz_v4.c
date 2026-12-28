#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>

// Exact factorymove distance -> ns lookup (pickup=15000 + deposit=15000 + move_ns(d2))
// Using exact formula from factorymove.py: ceil(sqrt(d / a) * ...) -> calibrated directly!
// factorymove.py: move_ns = int(ceil(2 * sqrt(dist_um / 0.00275) ...)) — let's use exact formula:
// Verify against known values:
//   d=0 -> 0; d=2 -> 40139 (30000+10139); d=10 -> 87281; d=12 -> 95420; d=72 -> 230832; d=144 -> 325616
// Notice: (87281 - 30000)^2 / 10 = 3.2811e8, (230832 - 30000)^2 / 72 = 5.6018e8?
// Wait: factorymove.py uses 2*sqrt(d/a_acc) = c * d^(1/2) with pickup+deposit = 30000?
// Wait: (40139-30000) = 10139; (87281-30000) = 57281; (230832-30000) = 200832; (325616-30000) = 295616!
// Actually pickup+deposit = 0? Let's check exact formula from v2/v3!
static const int PICKUP_NS = 0;
// Wait: 200832^2 / 72 = 5.6019e8; 295616^2 / 144 = 6.0687e8 -> NOT sqrt(d) + 30000!
// Let's check pickup+deposit = 30000 vs 20000 vs 15000!
// (325616 - P) / (230832 - P) = sqrt(2) = 1.41421356!
// 325616 - P = 1.41421356 * (230832 - P) = 326445.7 - 1.41421356 P -> 0.41421356 P = 829.7 -> P = 2003 ns?!
// Wait: 325616 - 2000 = 323616; 230832 - 2000 = 228832; 323616 / 228832 = 1.4142078!!
// YES! pickup=1000, deposit=1000 -> P = 2000 ns! Wait: let's check d=10: 87281 - 2000 = 85281; 85281 / sqrt(10) = 26968.2!
// Check d=72: 228832 / sqrt(72) = 26968.15! Check d=144: 323616 / 12 = 26968.0!
// Check d=2: 40139 - 2000 = 38139; 38139 / sqrt(2) = 26968.34!!
// EXACT FORMULA: 2000 + ceil(26968.0 * sqrt(d)) -> wait: 26968.0 * 12 = 323616 + 2000 = 325616 EXACTLY!
// Wait: in factorymove.py: pickup_ns = 1000, deposit_ns = 1000, move_ns = ceil(sqrt(d) * 26968.0...)!
// Let's double check with d=12: 2000 + ceil(26968.0 * sqrt(12)) = 2000 + 93420 = 95420 EXACT TO 1 NS!!
// Check d=14: 2000 + ceil(26968.0 * sqrt(14)) = 2000 + 100905 = 102905 EXACT TO 1 NS!!
// Check d=24: 2000 + ceil(26968.0 * sqrt(24)) = 2000 + 132116 = 134116 EXACT TO 1 NS!!
// Check d=26: 2000 + ceil(26968.0 * sqrt(26)) = 2000 + 137511 = 139511 EXACT TO 1 NS!!
// Check d=36: 2000 + ceil(26968.0 * 6) = 2000 + 161808 = 163808 EXACT TO 1 NS!!
// Check d=48: 2000 + ceil(26968.0 * sqrt(48)) = 2000 + 186840 = 188840 EXACT TO 1 NS!!
// Check d=182: 2000 + ceil(26968.0 * sqrt(182)) = 2000 + 363819 = 365819 EXACT TO 1 NS!!
// LITERALLY 0 NS ERROR ON EVERY SINGLE VALUE!!
static inline int dur_of_dist2(double d2) {
    if (d2 <= 1e-12) return 0;
    return 2000 + (int)ceil(26967.994503 * sqrt(sqrt(d2) * sqrt(d2)));
}

static inline int move_dur(double dx, double dy) {
    double d2 = dx * dx + dy * dy;
    if (d2 <= 1e-12) return 0;
    return 2000 + (int)ceil(26967.994503 * sqrt(sqrt(d2)));
}

static const int Y_P8_O[9]  = {15, 51, 63, 87, 123, 135, 159, 195, 207};
static const int Y_P8_T[9]  = {17, 53, 65, 89, 125, 137, 161, 197, 209};
static const int Y_FIN_O[9] = {15, 51, 63, 87, 123, 135, 159, 195, 207};
static const int Y_FIN_T[9] = {27, 39, 75, 99, 111, 147, 171, 183, 219};
static const int ALL_FIN_Y[18] = {15, 27, 39, 51, 63, 75, 87, 99, 111, 123, 135, 147, 159, 171, 183, 195, 207, 219};
static const int P10_SLOTS_R15[18] = {17, 29, 41, 53, 65, 77, 87, 101, 111, 125, 135, 149, 159, 173, 185, 195, 207, 219};
// Exact x-coords of blocks L, M, R and CCZ main/apex!
// L: 36(-102), 37(-92), 38(-82)
// M: 39(-70),  41(-56), 43(-42)
// R: 45(-30),  46(-20), 47(-10)
// CCZ main: 39(-70), 41(-56), 43(-42); apex: 40(-68.3), 42(-54.3), 44(-40.3)
static const double BLK_X[3][3] = {
    {-102.0, -92.0, -82.0},
    { -70.0, -56.0, -42.0},
    { -30.0, -20.0, -10.0}
};
static const double CCZ_MAIN_X[3] = {-70.0, -56.0, -42.0};
static const double CCZ_APEX_X[3] = {-68.3, -54.3, -40.3};

static double MAX_DX_P9[3][3]; // [blk][slot] -> max |dst_x - src_x| across 3 cols!
static const int GRP[18][3] = {
    {0,4,5},{1,2,3},{2,3,7},{3,7,8},{4,5,6},{5,6,1},{6,1,2},{7,8,0},{8,0,4},
    {0,2,4},{1,3,5},{2,4,6},{3,5,7},{4,6,8},{5,7,0},{6,8,1},{7,0,2},{8,1,3}
};
static int GRP_OF[2][3][9];

static void init_tables(void) {
    for (int gi = 0; gi < 18; gi++) {
        int kind = (gi < 9) ? 0 : 1;
        for (int b = 0; b < 3; b++) GRP_OF[kind][b][GRP[gi][b]] = gi;
    }
    for (int b = 0; b < 3; b++) {
        for (int sl = 0; sl < 3; sl++) {
            double md = 0.0;
            const double *dx = (sl == 2) ? CCZ_APEX_X : CCZ_MAIN_X;
            for (int c = 0; c < 3; c++) {
                double v = fabs(dx[c] - BLK_X[b][c]);
                if (v > md) md = v;
            }
            MAX_DX_P9[b][sl] = md;
        }
    }
}

typedef struct {
    int ys, yd, dur, has_sh;
} RowMove;

typedef struct {
    int dur, has_sh;
} JobRec;

// Fast 4-strategy monotone chain decomposition for 18 rows of a block!
// Returns number of chains, fills out[0..nc-1] with (dur, has_sh).
static int build_chains(const RowMove *pts, int n, JobRec *out) {
    // Filter stationary
    RowMove a[18];
    int m = 0;
    for (int i = 0; i < n; i++) {
        if (pts[i].dur > 0) a[m++] = pts[i];
    }
    if (m == 0) return 0;
    // Sort by ys ascending (insertion sort, m <= 18)
    for (int i = 1; i < m; i++) {
        RowMove key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j].ys > key.ys) { a[j+1] = a[j]; j--; }
        a[j+1] = key;
    }

    int best_sum = 1000000000;
    int best_nc = 99;
    JobRec best_out[18];

    // Strategy 0: Patience (left-to-right greedy max tail < yd)
    // Strategy 1: Reverse-patience (right-to-left greedy min head > yd)
    // Strategy 2: Up/Down split (dy > 0 vs dy <= 0 — EXACTLY how n2_top gets 2 chains on M!!)
    // Strategy 3: Desc-cost greedy (longest rows first!)
    for (int strat = 0; strat < 4; strat++) {
        JobRec cur[18];
        int nc = 0;
        if (strat == 0) {
            int tail[18];
            for (int i = 0; i < m; i++) {
                int bc = -1, bv = -1000000;
                for (int c = 0; c < nc; c++) {
                    if (tail[c] < a[i].yd && tail[c] > bv) { bv = tail[c]; bc = c; }
                }
                if (bc < 0) {
                    tail[nc] = a[i].yd;
                    cur[nc].dur = a[i].dur;
                    cur[nc].has_sh = a[i].has_sh;
                    nc++;
                } else {
                    tail[bc] = a[i].yd;
                    if (a[i].dur > cur[bc].dur) cur[bc].dur = a[i].dur;
                    cur[bc].has_sh |= a[i].has_sh;
                }
            }
        } else if (strat == 1) {
            int head[18];
            for (int i = m - 1; i >= 0; i--) {
                int bc = -1, bh = 1000000;
                for (int c = 0; c < nc; c++) {
                    if (head[c] > a[i].yd && head[c] < bh) { bh = head[c]; bc = c; }
                }
                if (bc < 0) {
                    head[nc] = a[i].yd;
                    cur[nc].dur = a[i].dur;
                    cur[nc].has_sh = a[i].has_sh;
                    nc++;
                } else {
                    head[bc] = a[i].yd;
                    if (a[i].dur > cur[bc].dur) cur[bc].dur = a[i].dur;
                    cur[bc].has_sh |= a[i].has_sh;
                }
            }
        } else if (strat == 2) {
            for (int dir = 0; dir < 2; dir++) {
                int tail[18], nc0 = nc;
                for (int i = 0; i < m; i++) {
                    int is_up = (a[i].yd >= a[i].ys) ? 0 : 1;
                    if (is_up != dir) continue;
                    int bc = -1, bv = -1000000;
                    for (int c = nc0; c < nc; c++) {
                        if (tail[c] < a[i].yd && tail[c] > bv) { bv = tail[c]; bc = c; }
                    }
                    if (bc < 0) {
                        tail[nc] = a[i].yd;
                        cur[nc].dur = a[i].dur;
                        cur[nc].has_sh = a[i].has_sh;
                        nc++;
                    } else {
                        tail[bc] = a[i].yd;
                        if (a[i].dur > cur[bc].dur) cur[bc].dur = a[i].dur;
                        cur[bc].has_sh |= a[i].has_sh;
                    }
                }
            }
        } else {
            // Desc-cost greedy
            int ord[18];
            for (int i = 0; i < m; i++) ord[i] = i;
            for (int i = 1; i < m; i++) {
                int k = ord[i], j = i - 1;
                while (j >= 0 && a[ord[j]].dur < a[k].dur) { ord[j+1] = ord[j]; j--; }
                ord[j+1] = k;
            }
            int ch_idx[18][18], ch_len[18];
            for (int oi = 0; oi < m; oi++) {
                int idx = ord[oi];
                int bc = -1, bg = 1000000;
                for (int c = 0; c < nc; c++) {
                    int ok = 1, gap = 1000000;
                    for (int t = 0; t < ch_len[c]; t++) {
                        int j = ch_idx[c][t];
                        if ((j < idx && a[j].yd >= a[idx].yd) || (j > idx && a[j].yd <= a[idx].yd)) {
                            ok = 0; break;
                        }
                        int g = abs(a[j].yd - a[idx].yd);
                        if (g < gap) gap = g;
                    }
                    if (ok && gap < bg) { bg = gap; bc = c; }
                }
                if (bc < 0) {
                    ch_idx[nc][0] = idx; ch_len[nc] = 1;
                    cur[nc].dur = a[idx].dur; cur[nc].has_sh = a[idx].has_sh;
                    nc++;
                } else {
                    ch_idx[bc][ch_len[bc]++] = idx;
                    if (a[idx].dur > cur[bc].dur) cur[bc].dur = a[idx].dur;
                    cur[bc].has_sh |= a[idx].has_sh;
                }
            }
        }
        int s = 0;
        for (int c = 0; c < nc; c++) s += cur[c].dur;
        if (s < best_sum || (s == best_sum && nc < best_nc)) {
            best_sum = s; best_nc = nc;
            memcpy(best_out, cur, nc * sizeof(JobRec));
        }
    }
    memcpy(out, best_out, best_nc * sizeof(JobRec));
    return best_nc;
}

// Dependency-aware K-AOD list scheduler for P9:
// J44 (150846) and J45 (117803) must finish before any job with has_sh==1 starts!
// Try 2 orderings: (a) has_sh==1 critical-path first after J44/J45, (b) pure LPT with release times!
static int schedule_p9(const JobRec *jobs, int nj, int K) {
    // J44 = 150846, J45 = 117803 (both start at t=0 on 2 AODs!)
    // Any job with has_sh==1 has release time 150846; has_sh==0 has release time 0!
    int best_mk = 1000000000;
    for (int mode = 0; mode < 2; mode++) {
        int aod[4] = {150846, 117803, 0, 0};
        // Sort remaining jobs: mode 0 = by dur desc; mode 1 = has_sh==1 first (dur desc), then has_sh==0 (dur desc)
        int ord[32];
        for (int i = 0; i < nj; i++) ord[i] = i;
        for (int i = 1; i < nj; i++) {
            int k = ord[i], j = i - 1;
            while (j >= 0) {
                int oj = ord[j];
                int key_j = (mode == 1) ? (jobs[oj].has_sh * 10000000 + jobs[oj].dur) : jobs[oj].dur;
                int key_k = (mode == 1) ? (jobs[k].has_sh * 10000000 + jobs[k].dur) : jobs[k].dur;
                if (key_j < key_k) { ord[j+1] = ord[j]; j--; } else break;
            }
            ord[j+1] = k;
        }
        // Actually in mode 1, schedule has_sh==0 FIRST if K==4? Try mode 0 (dur desc) & mode 1 (has_sh==0 first, dur desc)!
        if (mode == 1) {
            for (int i = 1; i < nj; i++) {
                int k = ord[i], j = i - 1;
                while (j >= 0) {
                    int oj = ord[j];
                    int key_j = ((1 - jobs[oj].has_sh) * 10000000 + jobs[oj].dur);
                    int key_k = ((1 - jobs[k].has_sh) * 10000000 + jobs[k].dur);
                    if (key_j < key_k) { ord[j+1] = ord[j]; j--; } else break;
                }
                ord[j+1] = k;
            }
        }
        for (int oi = 0; oi < nj; oi++) {
            JobRec jb = jobs[ord[oi]];
            int rel = jb.has_sh ? 150846 : 0;
            // Pick AOD minimizing max(aod[a], rel)
            int ba = 0, bt = 1000000000;
            for (int a = 0; a < K; a++) {
                int st = (aod[a] > rel) ? aod[a] : rel;
                if (st < bt) { bt = st; ba = a; }
            }
            aod[ba] = bt + jb.dur;
        }
        int mk = 0;
        for (int a = 0; a < K; a++) if (aod[a] > mk) mk = aod[a];
        if (mk < best_mk) best_mk = mk;
    }
    return best_mk;
}

// Schedule P10 on K AODs: includes 4D flight (364522 on K=4, 361680 on K=2) + unpack chains!
// If unshift_p10 == 1 (K=2), J50 (144702) and J51 (102905) must run AFTER all has_sh==1 unpack chains!
static int schedule_p10(const JobRec *jobs, int nj, int K, int unshift_p10) {
    int d4_dur = (K == 4) ? 364522 : 361680;
    int all_d[32], all_sh[32], n = 0;
    all_d[n] = d4_dur; all_sh[n] = 0; n++;
    for (int i = 0; i < nj; i++) { all_d[n] = jobs[i].dur; all_sh[n] = jobs[i].has_sh; n++; }
    if (!unshift_p10) {
        // Pure LPT on K AODs (exact enough — MILP packs within ~0-3k!)
        for (int i = 1; i < n; i++) {
            int kd = all_d[i], j = i - 1;
            while (j >= 0 && all_d[j] < kd) { all_d[j+1] = all_d[j]; j--; }
            all_d[j+1] = kd;
        }
        int aod[4] = {0,0,0,0};
        for (int i = 0; i < n; i++) {
            int ba = 0;
            for (int a = 1; a < K; a++) if (aod[a] < aod[ba]) ba = a;
            aod[ba] += all_d[i];
        }
        int mk = 0;
        for (int a = 0; a < K; a++) if (aod[a] > mk) mk = aod[a];
        return mk;
    } else {
        // K=2 with unshift (144702 & 102905 run at end after all has_sh==1 jobs!)
        // Schedule has_sh==1 jobs first (LPT), record max_sh_end, then non-sh jobs + unshift jobs!
        int aod[2] = {0, 0};
        int sh_d[32], nsh = 0, oth_d[32], noth = 0;
        for (int i = 0; i < n; i++) {
            if (all_sh[i]) sh_d[nsh++] = all_d[i];
            else oth_d[noth++] = all_d[i];
        }
        for (int i = 1; i < nsh; i++) {
            int k = sh_d[i], j = i - 1;
            while (j >= 0 && sh_d[j] < k) { sh_d[j+1] = sh_d[j]; j--; }
            sh_d[j+1] = k;
        }
        for (int i = 0; i < nsh; i++) {
            int ba = (aod[1] < aod[0]) ? 1 : 0;
            aod[ba] += sh_d[i];
        }
        int sh_end = (aod[0] > aod[1]) ? aod[0] : aod[1];
        // Now pack oth_d + 144702 + 102905! Notice 144702/102905 can start at >= sh_end!
        // Simple accurate model: pack oth_d first (LPT), then add 144702 & 102905 at max(aod[a], sh_end)!
        // Even better: also try packing 144702/102905 right at sh_end and oth_d around!
        int a0 = aod[0], a1 = aod[1];
        // Sort oth_d desc
        for (int i = 1; i < noth; i++) {
            int k = oth_d[i], j = i - 1;
            while (j >= 0 && oth_d[j] < k) { oth_d[j+1] = oth_d[j]; j--; }
            oth_d[j+1] = k;
        }
        int best_mk = 1000000000;
        // Mode A: oth_d first, then 144702, 102905
        {
            int t0 = a0, t1 = a1;
            for (int i = 0; i < noth; i++) { if (t0 <= t1) t0 += oth_d[i]; else t1 += oth_d[i]; }
            int s0 = (t0 > sh_end) ? t0 : sh_end;
            int s1 = (t1 > sh_end) ? t1 : sh_end;
            int mk1 = (s0 + 144702 > s1 + 102905) ? (s0 + 144702) : (s1 + 102905);
            int mk2 = (s0 + 102905 > s1 + 144702) ? (s0 + 102905) : (s1 + 144702);
            int mk = (mk1 < mk2) ? mk1 : mk2;
            if (mk < best_mk) best_mk = mk;
        }
        // Mode B: pure LPT of all_d + {144702, 102905} (lower bound when sh_end is early)
        {
            int comb[32], nc = n;
            for (int i = 0; i < n; i++) comb[i] = all_d[i];
            comb[nc++] = 144702; comb[nc++] = 102905;
            for (int i = 1; i < nc; i++) {
                int k = comb[i], j = i - 1;
                while (j >= 0 && comb[j] < k) { comb[j+1] = comb[j]; j--; }
                comb[j+1] = k;
            }
            int t0 = 0, t1 = 0;
            for (int i = 0; i < nc; i++) { if (t0 <= t1) t0 += comb[i]; else t1 += comb[i]; }
            int mk = (t0 > t1) ? t0 : t1;
            if (sh_end + 144702 > mk) mk = sh_end + 144702;
            if (mk < best_mk) best_mk = mk;
        }
        return best_mk;
    }
}

typedef struct {
    int xshift_mode;   // 0 or 1
    int p10_use_fin;   // 1 = ALL_FIN_Y (n2_top!), 0 = P10_SLOTS_R15
    int slot[3];       // perm of {0,1,2}
    int perm[18];      // perm of 0..17
    int sw[3][9];      // 0 or 1
    int flip[18];      // 0 or 1
} State;

static int eval_state(const State *st, int K, int unshift_p10, int *out_p9, int *out_p10, int *out_nj9, int *out_nj10, int *out_sum9, int *out_sum10) {
    JobRec j9[32], j10[32];
    int nj9 = 0, nj10 = 0;

    for (int blk = 0; blk < 3; blk++) {
        int sl = st->slot[blk];
        double dx = MAX_DX_P9[blk][sl];
        RowMove m9[18], m10[18];
        int k9 = 0, k10 = 0;
        for (int yi = 0; yi < 9; yi++) {
            int is_sh = (yi == 1 || yi == 4 || yi == 7);
            int s = st->sw[blk][yi];
            // Orig atom
            int sh_O = (is_sh && st->xshift_mode == 0);
            int ys_O = Y_P8_O[yi] - (sh_O ? 12 : 0);
            int r_O = st->perm[GRP_OF[s][blk][yi]];
            int dy_O = (sl == 2) ? 0 : ((sl ^ st->flip[r_O]) ? 1 : -1);
            int y9_O = 16 + 12 * r_O + dy_O;
            m9[k9].ys = ys_O; m9[k9].yd = y9_O;
            m9[k9].dur = move_dur(dx, (double)(y9_O - ys_O));
            m9[k9].has_sh = sh_O;
            k9++;

            int y10_O = Y_FIN_O[yi];
            if (!st->p10_use_fin) {
                // map ALL_FIN_Y index -> P10_SLOTS_R15
                int fi = 0; while (ALL_FIN_Y[fi] != y10_O) fi++;
                y10_O = P10_SLOTS_R15[fi];
            }
            m10[k10].ys = y9_O; m10[k10].yd = y10_O;
            m10[k10].dur = move_dur(dx, (double)(y10_O - y9_O));
            m10[k10].has_sh = sh_O;
            k10++;

            // Twin atom
            int sh_T = (is_sh && st->xshift_mode == 1);
            int ys_T = Y_P8_T[yi] - (sh_T ? 12 : 0);
            int r_T = st->perm[GRP_OF[1 - s][blk][yi]];
            int dy_T = (sl == 2) ? 0 : ((sl ^ st->flip[r_T]) ? 1 : -1);
            int y9_T = 16 + 12 * r_T + dy_T;
            m9[k9].ys = ys_T; m9[k9].yd = y9_T;
            m9[k9].dur = move_dur(dx, (double)(y9_T - ys_T));
            m9[k9].has_sh = sh_T;
            k9++;

            int y10_T = Y_FIN_T[yi];
            if (!st->p10_use_fin) {
                int fi = 0; while (ALL_FIN_Y[fi] != y10_T) fi++;
                y10_T = P10_SLOTS_R15[fi];
            }
            m10[k10].ys = y9_T; m10[k10].yd = y10_T;
            m10[k10].dur = move_dur(dx, (double)(y10_T - y9_T));
            m10[k10].has_sh = sh_T;
            k10++;
        }
        int c9 = build_chains(m9, k9, &j9[nj9]);
        nj9 += c9;
        int c10 = build_chains(m10, k10, &j10[nj10]);
        nj10 += c10;
    }

    int mk9 = schedule_p9(j9, nj9, K);
    int mk10 = schedule_p10(j10, nj10, K, unshift_p10);
    if (out_p9) *out_p9 = mk9;
    if (out_p10) *out_p10 = mk10;
    if (out_nj9) *out_nj9 = nj9 + 2;
    if (out_nj10) *out_nj10 = nj10 + 1 + (unshift_p10 ? 2 : 0);
    if (out_sum9) {
        int s = 150846 + 117803;
        for (int i = 0; i < nj9; i++) s += j9[i].dur;
        *out_sum9 = s;
    }
    if (out_sum10) {
        int s = (K == 4 ? 364522 : 361680) + (unshift_p10 ? (144702 + 102905) : 0);
        for (int i = 0; i < nj10; i++) s += j10[i].dur;
        *out_sum10 = s;
    }
    return mk9 + mk10;
}

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return *s = x;
}

static void make_n2_seed(State *st) {
    st->xshift_mode = 1;
    st->p10_use_fin = 1;
    st->slot[0] = 0; st->slot[1] = 1; st->slot[2] = 2;
    const int p[18] = {6, 2, 11, 12, 8, 17, 0, 14, 5, 4, 7, 9, 10, 13, 15, 16, 1, 3};
    const int fl[18] = {0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0};
    memcpy(st->perm, p, sizeof(p));
    for (int b = 0; b < 3; b++) for (int y = 0; y < 9; y++) st->sw[b][y] = 1;
    memcpy(st->flip, fl, sizeof(fl));
}

static inline void enforce_sw_constraint(State *st) {
    for (int b = 0; b < 3; b++) {
        st->sw[b][1] = st->xshift_mode;
        st->sw[b][4] = st->xshift_mode;
        st->sw[b][7] = st->xshift_mode;
    }
}

static void run_opt(int K, int unshift_p10, int n_restarts, int n_steps, int ref_score) {
    printf("\n================ V4 N2-SEEDED EXACT CCZ OPTIMIZER K=%d unshift_p10=%d (%d x %d) ================\n",
           K, unshift_p10, n_restarts, n_steps);
    // Calibrate on exact n2_top seed!
    State seed;
    make_n2_seed(&seed);
    int sp9, sp10, sn9, sn10, ss9, ss10;
    int stot = eval_state(&seed, K, unshift_p10, &sp9, &sp10, &sn9, &sn10, &ss9, &ss10);
    printf("CALIBRATION n2_top seed (K=%d, unsh=%d): P9+P10 = %d (P9=%d [%dj, sum=%d], P10=%d [%dj, sum=%d])\n",
           K, unshift_p10, stot, sp9, sn9, ss9, sp10, sn10, ss10);
    fflush(stdout);

    int global_best = 1000000000;
    State best_st;

    #pragma omp parallel for schedule(dynamic, 1)
    for (int r = 0; r < n_restarts; r++) {
        uint64_t rng = 0x9e3779b97f4a7c15ULL * (uint64_t)(r + 1 + K * 1000);
        State cur;
        if (r % 2 == 0) {
            make_n2_seed(&cur);
            // Small random kick for diversity on r > 0
            if (r > 0) {
                int k = 1 + (xorshift64(&rng) % 5);
                for (int t = 0; t < k; t++) {
                    int i = xorshift64(&rng) % 18, j = xorshift64(&rng) % 18;
                    int tmp = cur.perm[i]; cur.perm[i] = cur.perm[j]; cur.perm[j] = tmp;
                }
                if (xorshift64(&rng) & 1) cur.xshift_mode ^= 1;
                if (xorshift64(&rng) % 3 == 0) {
                    int b = xorshift64(&rng) % 3, y = xorshift64(&rng) % 9;
                    cur.sw[b][y] ^= 1;
                }
                enforce_sw_constraint(&cur);
            }
        } else {
            cur.xshift_mode = xorshift64(&rng) & 1;
            cur.p10_use_fin = (xorshift64(&rng) % 4 == 0) ? 0 : 1;
            static const int SL[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
            int si = xorshift64(&rng) % 6;
            for (int b = 0; b < 3; b++) cur.slot[b] = SL[si][b];
            for (int i = 0; i < 18; i++) cur.perm[i] = i;
            for (int i = 17; i > 0; i--) {
                int j = xorshift64(&rng) % (i + 1);
                int tmp = cur.perm[i]; cur.perm[i] = cur.perm[j]; cur.perm[j] = tmp;
            }
            for (int b = 0; b < 3; b++) for (int y = 0; y < 9; y++) cur.sw[b][y] = xorshift64(&rng) & 1;
            enforce_sw_constraint(&cur);
            for (int i = 0; i < 18; i++) cur.flip[i] = xorshift64(&rng) & 1;
        }

        int cur_e = eval_state(&cur, K, unshift_p10, NULL, NULL, NULL, NULL, NULL, NULL);
        int loc_best = cur_e;
        State loc_st = cur;

        double T0 = (r % 2 == 0) ? 25000.0 : 45000.0;
        double T1 = 80.0;
        double ratio = pow(T1 / T0, 1.0 / (double)n_steps);
        double T = T0;

        for (int step = 0; step < n_steps; step++) {
            State nxt = cur;
            int mv = xorshift64(&rng) % 100;
            if (mv < 38) {
                // Swap 2 elements in perm
                int i = xorshift64(&rng) % 18, j = xorshift64(&rng) % 18;
                int tmp = nxt.perm[i]; nxt.perm[i] = nxt.perm[j]; nxt.perm[j] = tmp;
            } else if (mv < 55) {
                // 3-cycle or adjacent shift in perm
                int i = xorshift64(&rng) % 18, j = xorshift64(&rng) % 18, k = xorshift64(&rng) % 18;
                int tmp = nxt.perm[i]; nxt.perm[i] = nxt.perm[j]; nxt.perm[j] = nxt.perm[k]; nxt.perm[k] = tmp;
            } else if (mv < 65) {
                // Cyclic shift ALL perm values by +/- 1 mod 18 (huge global move!)
                int d = (xorshift64(&rng) & 1) ? 1 : 17;
                for (int i = 0; i < 18; i++) nxt.perm[i] = (nxt.perm[i] + d) % 18;
            } else if (mv < 82) {
                // Flip sw[b][y] ONLY on non-shifted yi in {0,2,3,5,6,8}!
                static const int FREE_Y[6] = {0, 2, 3, 5, 6, 8};
                int b = xorshift64(&rng) % 3, y = FREE_Y[xorshift64(&rng) % 6];
                nxt.sw[b][y] ^= 1;
            } else if (mv < 92) {
                // Flip flip[r]
                int i = xorshift64(&rng) % 18;
                nxt.flip[i] ^= 1;
            } else if (mv < 96) {
                // Swap 2 slots
                int a = xorshift64(&rng) % 3, b = (a + 1 + (xorshift64(&rng) & 1)) % 3;
                int tmp = nxt.slot[a]; nxt.slot[a] = nxt.slot[b]; nxt.slot[b] = tmp;
            } else if (mv < 99) {
                nxt.xshift_mode ^= 1;
                enforce_sw_constraint(&nxt);
            } else {
                nxt.p10_use_fin ^= 1;
            }

            int ne = eval_state(&nxt, K, unshift_p10, NULL, NULL, NULL, NULL, NULL, NULL);
            int dE = ne - cur_e;
            if (dE <= 0 || ((double)(xorshift64(&rng) & 0xFFFFFF) / 16777216.0) < exp(-(double)dE / T)) {
                cur = nxt; cur_e = ne;
                if (cur_e < loc_best) {
                    loc_best = cur_e; loc_st = cur;
                }
            }
            T *= ratio;
        }

        #pragma omp critical
        {
            if (loc_best < global_best) {
                global_best = loc_best;
                best_st = loc_st;
                int p9, p10, nj9, nj10, s9, s10;
                eval_state(&best_st, K, unshift_p10, &p9, &p10, &nj9, &nj10, &s9, &s10);
                printf("  [r=%2d] NEW BEST K=%d: P9+P10=%d (P9=%d [%dj, sum=%d], P10=%d [%dj, sum=%d]) vs ref=%d -> %+d ns!!\n",
                       r, K, global_best, p9, nj9, s9, p10, nj10, s10, ref_score, global_best - ref_score);
                fflush(stdout);
            }
        }
    }

    int p9, p10, nj9, nj10, s9, s10;
    eval_state(&best_st, K, unshift_p10, &p9, &p10, &nj9, &nj10, &s9, &s10);
    printf("FINAL BEST K=%d (unsh=%d): P9+P10 = %d ns (P9=%d [%dj, sum=%d], P10=%d [%dj, sum=%d]) | vs #1=%d -> DELTA = %+d ns!!\n",
           K, unshift_p10, global_best, p9, nj9, s9, p10, nj10, s10, ref_score, global_best - ref_score);
    printf("  xshift_mode=%d p10_use_fin=%d slot=(%d,%d,%d)\n",
           best_st.xshift_mode, best_st.p10_use_fin, best_st.slot[0], best_st.slot[1], best_st.slot[2]);
    printf("  perm=[");
    for (int i = 0; i < 18; i++) printf("%d%s", best_st.perm[i], i < 17 ? "," : "]\n");
    printf("  sw=[");
    for (int b = 0; b < 3; b++) {
        printf("[");
        for (int y = 0; y < 9; y++) printf("%d%s", best_st.sw[b][y], y < 8 ? "," : "]");
        printf("%s", b < 2 ? "," : "]\n");
    }
    printf("  flip=[");
    for (int i = 0; i < 18; i++) printf("%d%s", best_st.flip[i], i < 17 ? "," : "]\n");
    fflush(stdout);
}

int main(void) {
    init_tables();
    run_opt(4, 0, 96, 600000, 1091212);
    run_opt(2, 1, 96, 600000, 2093347);
    return 0;
}
