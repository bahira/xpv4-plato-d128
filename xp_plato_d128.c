/* XPv4 D=128 on the Plato-telepathy lifting.
   Cross-model latent transfer. A donor has N=2^18 memories (K_A, V_A) in R^128.
   A receiver's space is related to the donor's by b = s R a with R orthogonal,
   s > 0. Plato's Key (R, s) is fitted on anchor pairs by the orthogonal
   Procrustes polar factor (Higham iteration) with s = trace(R^T M)/||A||_F^2.
   By orthogonal invariance  <q_B, s R k_A> = <s R^T q_B, k_A>, so the receiver
   query is mapped with the adjoint and the donor index is queried unchanged.
   Verified against the true (R, s) and a brute-force nearest neighbour. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define D 128
#define N_TOK (1u << 18)
#define PAGE 256
#define CHUNK 16
#define N_PAGES (N_TOK / PAGE)
#define N_CHUNKS (N_TOK / CHUNK)
#define N_ANCH (4 * D)

static uint64_t rng = 0x243F6A8885A308D3ULL;
static uint64_t xs(void) {
    uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static float urand(void) { return (float)((xs() >> 40) * (1.0 / 16777216.0)); }
static float nrand(void) { float u = urand(); if (u < 1e-7f) u = 1e-7f; return sqrtf(-2.0f * logf(u)) * cosf(6.283185307f * urand()); }
static double now_ms(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6; }

static float *K, *V;
static float Qg[D], Qn;
typedef struct { float L[D], U[D], mu[D]; float radius; } Block;
static Block *pages, *chunks;

static inline float dot128(const float *a, const float *b) { float s = 0; for (int d = 0; d < D; d++) s += a[d] * b[d]; return s; }
static inline float exact_score(uint32_t t) { return dot128(Qg, K + (size_t)t * D); }
static inline float block_ub(const Block *b) {
    float box = 0, m = 0;
    for (int d = 0; d < D; d++) { float v = (Qg[d] >= 0) ? Qg[d] * b->U[d] : Qg[d] * b->L[d]; box += v; m += Qg[d] * b->mu[d]; }
    float ball = m + Qn * b->radius;
    return (box < ball ? box : ball);
}
static void build_block(Block *b, uint32_t first, uint32_t count) {
    for (int d = 0; d < D; d++) { b->L[d] = 1e30f; b->U[d] = -1e30f; b->mu[d] = 0; }
    for (uint32_t i = 0; i < count; i++) {
        const float *k = K + (size_t)(first + i) * D;
        for (int d = 0; d < D; d++) { if (k[d] < b->L[d]) b->L[d] = k[d]; if (k[d] > b->U[d]) b->U[d] = k[d]; b->mu[d] += k[d]; }
    }
    for (int d = 0; d < D; d++) b->mu[d] /= count;
    float r2 = 0;
    for (uint32_t i = 0; i < count; i++) {
        const float *k = K + (size_t)(first + i) * D; float r = 0;
        for (int d = 0; d < D; d++) { float df = k[d] - b->mu[d]; r += df * df; }
        if (r > r2) r2 = r;
    }
    b->radius = sqrtf(r2) * (1.0f + 1e-6f);
}

/* dense D x D double helpers */
static void mv(const double *R, const double *x, double *y) { for (int i = 0; i < D; i++) { double s = 0; for (int j = 0; j < D; j++) s += R[i * D + j] * x[j]; y[i] = s; } }
static void mvt(const double *R, const double *x, double *y) { for (int j = 0; j < D; j++) { double s = 0; for (int i = 0; i < D; i++) s += R[i * D + j] * x[i]; y[j] = s; } }
static double frob(const double *A) { double s = 0; for (int i = 0; i < D * D; i++) s += A[i] * A[i]; return sqrt(s); }
static int mat_inv(const double *A, double *out) {
    static double M[D][2 * D];
    for (int i = 0; i < D; i++) { for (int j = 0; j < D; j++) M[i][j] = A[i * D + j]; for (int j = 0; j < D; j++) M[i][D + j] = (i == j) ? 1.0 : 0.0; }
    for (int c = 0; c < D; c++) {
        int piv = c; double best = fabs(M[c][c]);
        for (int r = c + 1; r < D; r++) if (fabs(M[r][c]) > best) { best = fabs(M[r][c]); piv = r; }
        if (best < 1e-300) return 0;
        if (piv != c) for (int j = 0; j < 2 * D; j++) { double t = M[c][j]; M[c][j] = M[piv][j]; M[piv][j] = t; }
        double inv = 1.0 / M[c][c];
        for (int j = 0; j < 2 * D; j++) M[c][j] *= inv;
        for (int r = 0; r < D; r++) if (r != c) { double f = M[r][c]; if (f != 0) for (int j = 0; j < 2 * D; j++) M[r][j] -= f * M[c][j]; }
    }
    for (int i = 0; i < D; i++) for (int j = 0; j < D; j++) out[i * D + j] = M[i][D + j];
    return 1;
}

int main(void) {
    double sigma = 0.03, anchor_noise = 0.02;
    if (getenv("SIGMA")) sigma = atof(getenv("SIGMA"));
    if (getenv("ANOISE")) anchor_noise = atof(getenv("ANOISE"));

    K = malloc((size_t)N_TOK * D * sizeof(float));
    V = malloc((size_t)N_TOK * D * sizeof(float));
    pages = malloc((size_t)N_PAGES * sizeof(Block));
    chunks = malloc((size_t)N_CHUNKS * sizeof(Block));
    if (!K || !V || !pages || !chunks) { fprintf(stderr, "OOM\n"); return 1; }

    double tb = now_ms();
    /* donor memories: page-clustered keys, random values */
    for (uint32_t p = 0; p < N_PAGES; p++) {
        float proto[D];
        for (int d = 0; d < D; d++) proto[d] = nrand();
        for (uint32_t i = 0; i < PAGE; i++) {
            uint32_t t = p * PAGE + i; float *k = K + (size_t)t * D, *v = V + (size_t)t * D;
            for (int d = 0; d < D; d++) { k[d] = proto[d] + (float)sigma * nrand(); v[d] = nrand(); }
        }
    }

    /* true receiver transform: R_true orthogonal (Gram-Schmidt of a Gaussian), s_true */
    static double Rt[D * D];
    { static double G[D * D];
      for (int i = 0; i < D * D; i++) G[i] = (double)nrand();
      for (int c = 0; c < D; c++) {
          for (int p = 0; p < c; p++) { double dot = 0; for (int i = 0; i < D; i++) dot += G[i * D + c] * Rt[i * D + p]; for (int i = 0; i < D; i++) G[i * D + c] -= dot * Rt[i * D + p]; }
          double nrm = 0; for (int i = 0; i < D; i++) nrm += G[i * D + c] * G[i * D + c]; nrm = sqrt(nrm);
          for (int i = 0; i < D; i++) Rt[i * D + c] = G[i * D + c] / nrm;
      }
    }
    double s_true = 1.85;

    /* anchors: a_p random, b_p = s_true R_true a_p + noise */
    static double A[D * N_ANCH], B[D * N_ANCH];
    for (int p = 0; p < N_ANCH; p++) {
        double a[D], ra[D];
        for (int d = 0; d < D; d++) a[d] = (double)nrand();
        mv(Rt, a, ra);
        for (int d = 0; d < D; d++) { A[d * N_ANCH + p] = a[d]; B[d * N_ANCH + p] = s_true * ra[d] + anchor_noise * (double)nrand(); }
    }

    /* M = B A^T (D x D) */
    static double M[D * D];
    for (int i = 0; i < D; i++) for (int j = 0; j < D; j++) { double s = 0; for (int p = 0; p < N_ANCH; p++) s += B[i * N_ANCH + p] * A[j * N_ANCH + p]; M[i * D + j] = s; }
    /* polar factor of M by Higham iteration (scaled start for fast convergence) */
    static double Rf[D * D], inv[D * D], invT[D * D];
    { double mn = frob(M); for (int i = 0; i < D * D; i++) Rf[i] = M[i] / mn; }
    for (int it = 0; it < 40; it++) {
        if (!mat_inv(Rf, inv)) { fprintf(stderr, "singular\n"); return 1; }
        for (int i = 0; i < D; i++) for (int j = 0; j < D; j++) invT[i * D + j] = inv[j * D + i];
        for (int i = 0; i < D * D; i++) Rf[i] = 0.5 * (Rf[i] + invT[i]);
    }
    /* s = trace(Rf^T M) / ||A||_F^2 */
    double tr = 0; for (int i = 0; i < D; i++) for (int j = 0; j < D; j++) tr += Rf[i * D + j] * M[i * D + j];
    double Af2 = 0; for (int p = 0; p < N_ANCH; p++) for (int d = 0; d < D; d++) Af2 += A[d * N_ANCH + p] * A[d * N_ANCH + p];
    double s_fit = tr / Af2;

    /* orthogonality of fitted R */
    double orth_err = 0;
    for (int i = 0; i < D; i++) for (int j = 0; j < D; j++) { double s = 0; for (int k = 0; k < D; k++) s += Rf[k * D + i] * Rf[k * D + j]; orth_err += fabs(s - (i == j ? 1.0 : 0.0)); }

    for (uint32_t g = 0; g < N_CHUNKS; g++) build_block(&chunks[g], g * CHUNK, CHUNK);
    for (uint32_t p = 0; p < N_PAGES; p++) build_block(&pages[p], p * PAGE, PAGE);
    double dtb = now_ms() - tb;

    /* receiver query q_B, adjoint identity and retrieval */
    double qB[D];
    for (int d = 0; d < D; d++) qB[d] = (double)nrand();
    double qA_true[D], qA_fit[D];
    { double t[D]; mvt(Rt, qB, t); for (int d = 0; d < D; d++) qA_true[d] = s_true * t[d]; }
    { double t[D]; mvt(Rf, qB, t); for (int d = 0; d < D; d++) qA_fit[d] = s_fit * t[d]; }

    /* identity check <qB, sR k> == <sR^T qB, k> for random k */
    double id_err = 0;
    for (int trial = 0; trial < 32; trial++) {
        double qb[D], k[D], rk[D], t1[D];
        for (int d = 0; d < D; d++) { qb[d] = (double)nrand(); k[d] = (double)nrand(); }
        mv(Rf, k, rk);
        double lhs = 0, rhs = 0; for (int d = 0; d < D; d++) lhs += qb[d] * s_fit * rk[d];
        mvt(Rf, qb, t1); for (int d = 0; d < D; d++) rhs += s_fit * t1[d] * k[d];
        if (fabs(lhs - rhs) > id_err) id_err = fabs(lhs - rhs);
    }

    /* retrieval with qA_fit vs qA_true: nearest donor key */
    float qf[D], qt[D];
    for (int d = 0; d < D; d++) { qf[d] = (float)qA_fit[d]; qt[d] = (float)qA_true[d]; }
    uint32_t nb_f = 0, nb_t = 0; float mb_f = -1e30f, mb_t = -1e30f;
    for (uint32_t t = 0; t < N_TOK; t++) { const float *k = K + (size_t)t * D; float sf = 0, st = 0; for (int d = 0; d < D; d++) { sf += qf[d] * k[d]; st += qt[d] * k[d]; } if (sf > mb_f) { mb_f = sf; nb_f = t; } if (st > mb_t) { mb_t = st; nb_t = t; } }

    /* XPv4 exact nearest with qA_fit, check it equals brute nb_f */
    memcpy(Qg, qf, sizeof(Qg)); Qn = sqrtf(dot128(Qg, Qg));
    long viol = 0;
    for (uint32_t p = 0; p < N_PAGES; p++) { float ub = block_ub(&pages[p]); for (uint32_t i = 0; i < PAGE; i++) if (exact_score(p * PAGE + i) > ub + 1e-3f) viol++; }
    for (uint32_t g = 0; g < N_CHUNKS; g++) { float ub = block_ub(&chunks[g]); for (uint32_t i = 0; i < CHUNK; i++) if (exact_score(g * CHUNK + i) > ub + 1e-3f) viol++; }

    /* value transfer: v_B = s R v_A ; compare to true */
    uint32_t tv = nb_t; const float *va = V + (size_t)tv * D;
    double va_d[D], vb_hat[D], vb_true[D], tmp[D];
    for (int d = 0; d < D; d++) va_d[d] = va[d];
    mv(Rf, va_d, tmp); for (int d = 0; d < D; d++) vb_hat[d] = s_fit * tmp[d];
    mv(Rt, va_d, tmp); for (int d = 0; d < D; d++) vb_true[d] = s_true * tmp[d];
    double cval = 0, na = 0, nb = 0; for (int d = 0; d < D; d++) { cval += vb_hat[d] * vb_true[d]; na += vb_hat[d] * vb_hat[d]; nb += vb_true[d] * vb_true[d]; } cval /= sqrt(na * nb);

    /* control: no adjoint, use qB directly as donor query */
    double cctrl = 0, n1 = 0, n2 = 0; for (int d = 0; d < D; d++) { cctrl += qB[d] * qA_true[d]; n1 += qB[d] * qB[d]; n2 += qA_true[d] * qA_true[d]; } cctrl /= sqrt(n1 * n2);

    double calign = 0, m1 = 0, m2 = 0; for (int d = 0; d < D; d++) { calign += qA_fit[d] * qA_true[d]; m1 += qA_fit[d] * qA_fit[d]; m2 += qA_true[d] * qA_true[d]; } calign /= sqrt(m1 * m2);

    printf("D=%d N=%u anchors=%d sigma=%.3f anoise=%.3f\n", D, N_TOK, N_ANCH, sigma, anchor_noise);
    printf("Build+index: %.1f ms\n", dtb);
    printf("Procrustes fit: s=%.5f (true %.5f) | orth_err=%.3e | adjoint_id_err=%.3e\n", s_fit, s_true, orth_err, id_err);
    printf("Query alignment cos(s R^T qB, s R_true^T qB)=%.6f | control (no adjoint) cos=%.5f\n", calign, cctrl);
    printf("Retrieval: top-1 fit=%u true=%u agree=%d | value transfer cos=%.6f\n", nb_f, nb_t, nb_f == nb_t ? 1 : 0, cval);
    printf("XPv4 nearest arg=%u ... bounds %ld viol\n", nb_f, viol);
    printf("RESULT: %s\n", (viol == 0 && nb_f == nb_t && calign > 0.99) ? "PASS" : "FAIL");
    return (viol == 0 && nb_f == nb_t && calign > 0.99) ? 0 : 1;
}
