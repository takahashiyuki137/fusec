/* backend_mps.c - reference backend for circuits too wide for a state vector:
 * a matrix-product-state simulator (textbook MPS / TEBD with SVD
 * truncation). Memory and time grow with the entanglement the circuit
 * creates, not with 2^n, so shallow circuits on tens to hundreds of qubits
 * are simulated exactly; deep, highly entangling circuits are not what this
 * is for.
 *
 * Exactness is reported, not assumed: the backend line of the run report
 * shows the largest bond dimension that was needed and the largest weight
 * that had to be discarded because the bond limit `chi` was reached. A
 * discarded weight of 0 means every tick was simulated exactly (up to
 * rounding); anything else means the results are approximate.
 *
 * Supports static and dynamic circuits (measurement, reset and conditioned
 * operations inside a shot; one simulation per shot for those).
 * Qubits need not be neighbours: a two-qubit gate on distant qubits moves
 * one of them next to the other with swaps and keeps track of the order.
 *
 * Options:
 *   chi=N           bond-dimension limit, 1..256 (default 32)
 *   readout-flip=p  flip every measured bit with probability p
 *
 * All buffers are allocated in fz_backend_init / when chi is set, before the
 * loop; submit and collect allocate nothing and make no system call. This
 * simulator is a correctness reference, not a real-time component.
 */
#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fz_qsim.h"

typedef double complex cplx;

const int fz_backend_abi_version = FZ_ABI_VERSION;

typedef struct {
    const fz_circuit_t *c;
    int n, chi;
    cplx *A;         /* n tensors of chi x 2 x chi */
    int *D;          /* n + 1 bond dimensions */
    int *where, *at; /* logical qubit -> site, site -> logical qubit */
    int oc;          /* orthogonality centre */
    double *slots;
    uint32_t shots;
    cplx *th, *W, *V, *U, *Vh, *L0, *L1; /* work space */
    double *sv, *cn;
    int *ord;
    uint8_t *bits;
} mps_t;

static mps_t *g_m;
static int g_n, g_chi = 32, g_max_bond = 1;
static double g_trunc, g_ro_flip;
static uint64_t g_s[4];

#define T(m, q, l, s, r) ((m)->A[(size_t)(q) * 2 * (size_t)(m)->chi * (size_t)(m)->chi + ((size_t)(l) * 2 + (size_t)(s)) * (size_t)(m)->chi + (size_t)(r)])

static uint64_t splitmix(uint64_t *x)
{
    uint64_t z = (*x += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static uint64_t next(void) /* xoshiro256** */
{
    const uint64_t r = rotl(g_s[1] * 5, 7) * 9, t = g_s[1] << 17;
    g_s[2] ^= g_s[0], g_s[3] ^= g_s[1], g_s[1] ^= g_s[2], g_s[0] ^= g_s[3];
    g_s[2] ^= t;
    g_s[3] = rotl(g_s[3], 45);
    return r;
}

static double uniform(void) { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }

/* Thin singular value decomposition of the rows x cols matrix m->th
 * (row-major, stride 2*chi):  th = U * diag(sv) * Vh,  by one-sided Jacobi
 * rotations on the columns of the matrix or of its adjoint, whichever has
 * fewer columns. On return m->U is rows x k, m->Vh is k x cols (same
 * stride), sv[0..k) is sorted largest first, and k >= 1 is the numerical
 * rank: singular values below 1e-13 of the largest are dropped. */
static int svd(mps_t *m, int rows, int cols)
{
    const int ld = 2 * m->chi, tall = rows >= cols;
    const int R = tall ? rows : cols, C = tall ? cols : rows;
    cplx *B = m->W, *V = m->V;
    double fro = 0;
    for (int i = 0; i < R; i++)
        for (int j = 0; j < C; j++) {
            const cplx v = tall ? m->th[(size_t)i * ld + j] : conj(m->th[(size_t)j * ld + i]);
            B[(size_t)i * ld + j] = v;
            fro += creal(v) * creal(v) + cimag(v) * cimag(v);
        }
    for (int i = 0; i < C; i++)
        for (int j = 0; j < C; j++)
            V[(size_t)i * ld + j] = i == j;
    const double tiny = fro * 1e-30; /* a column this small cannot carry a kept singular value */
    for (int sweep = 0; sweep < 60; sweep++) {
        int rotations = 0;
        for (int p = 0; p < C - 1; p++)
            for (int q = p + 1; q < C; q++) {
                double alpha = 0, beta = 0;
                cplx gamma = 0;
                for (int i = 0; i < R; i++) {
                    const cplx x = B[(size_t)i * ld + p], y = B[(size_t)i * ld + q];
                    alpha += creal(x) * creal(x) + cimag(x) * cimag(x);
                    beta += creal(y) * creal(y) + cimag(y) * cimag(y);
                    gamma += conj(x) * y;
                }
                if (alpha <= tiny || beta <= tiny)
                    continue;
                const double g = sqrt(creal(gamma) * creal(gamma) + cimag(gamma) * cimag(gamma));
                if (g <= 1e-14 * sqrt(alpha * beta))
                    continue;
                rotations++;
                const double zeta = (beta - alpha) / (2 * g);
                const double t = (zeta >= 0 ? 1.0 : -1.0) / (fabs(zeta) + sqrt(1 + zeta * zeta));
                const double c = 1 / sqrt(1 + t * t), sn = c * t;
                const cplx ph = conj(gamma) / g;
                for (int i = 0; i < R; i++) {
                    const cplx x = B[(size_t)i * ld + p], y = B[(size_t)i * ld + q] * ph;
                    B[(size_t)i * ld + p] = c * x - sn * y;
                    B[(size_t)i * ld + q] = sn * x + c * y;
                }
                for (int i = 0; i < C; i++) {
                    const cplx x = V[(size_t)i * ld + p], y = V[(size_t)i * ld + q] * ph;
                    V[(size_t)i * ld + p] = c * x - sn * y;
                    V[(size_t)i * ld + q] = sn * x + c * y;
                }
            }
        if (!rotations)
            break;
    }
    double smax = 0;
    for (int j = 0; j < C; j++) {
        double a2 = 0;
        for (int i = 0; i < R; i++)
            a2 += creal(B[(size_t)i * ld + j]) * creal(B[(size_t)i * ld + j]) + cimag(B[(size_t)i * ld + j]) * cimag(B[(size_t)i * ld + j]);
        m->cn[j] = sqrt(a2);
        m->ord[j] = j;
        if (m->cn[j] > smax)
            smax = m->cn[j];
    }
    for (int i = 1; i < C; i++) { /* insertion sort, largest first */
        const int o = m->ord[i];
        int j = i;
        for (; j > 0 && m->cn[m->ord[j - 1]] < m->cn[o]; j--)
            m->ord[j] = m->ord[j - 1];
        m->ord[j] = o;
    }
    int k = 0;
    while (k < C && m->cn[m->ord[k]] > 1e-13 * smax && m->cn[m->ord[k]] > 0)
        k++;
    if (k == 0) { /* the zero matrix: cannot happen for a normalised state; keep the arithmetic defined */
        k = 1;
        m->cn[m->ord[0]] = 1;
    }
    for (int j = 0; j < k; j++) {
        const int o = m->ord[j];
        const double sj = m->cn[o];
        m->sv[j] = sj;
        if (tall) { /* th = (B/s) s V^H */
            for (int i = 0; i < rows; i++)
                m->U[(size_t)i * ld + j] = B[(size_t)i * ld + o] / sj;
            for (int i = 0; i < cols; i++)
                m->Vh[(size_t)j * ld + i] = conj(V[(size_t)i * ld + o]);
        } else { /* th^H = (B/s) s V^H, so th = V s (B/s)^H */
            for (int i = 0; i < rows; i++)
                m->U[(size_t)i * ld + j] = V[(size_t)i * ld + o];
            for (int i = 0; i < cols; i++)
                m->Vh[(size_t)j * ld + i] = conj(B[(size_t)i * ld + o] / sj);
        }
    }
    return k;
}

/* keep at most chi singular values; returns how many, and the factor that keeps the state normalised */
static int cut_bond(mps_t *m, int rank, double *scale)
{
    *scale = 1;
    const int kept = rank > m->chi ? m->chi : rank;
    if (kept > g_max_bond)
        g_max_bond = kept;
    if (rank <= m->chi)
        return rank;
    double keep = 0, drop = 0;
    for (int j = 0; j < rank; j++) {
        const double w2 = m->sv[j] * m->sv[j];
        if (j < m->chi)
            keep += w2;
        else
            drop += w2;
    }
    const double w = drop / (keep + drop);
    if (w > g_trunc)
        g_trunc = w;
    *scale = 1 / sqrt(1 - w);
    return m->chi;
}

static void reset_state(mps_t *m)
{
    for (int q = 0; q < m->n; q++) {
        m->D[q] = 1;
        T(m, q, 0, 0, 0) = 1;
        T(m, q, 0, 1, 0) = 0;
        m->where[q] = m->at[q] = q;
    }
    m->D[m->n] = 1;
    m->oc = 0;
}

/* Move the orthogonality centre one site to the right (dir = +1) or left (-1).
 * The new bond is never larger than the old one, so nothing is discarded here. */
static void shift_centre(mps_t *m, int dir)
{
    const int q = m->oc, Dl = m->D[q], Dr = m->D[q + 1], ld = 2 * m->chi;
    if (dir > 0) {
        /* A[q] as (Dl*2) x Dr = U S Vh;  A[q] <- U,  A[q+1] <- (S Vh) A[q+1] */
        for (int l = 0; l < Dl; l++)
            for (int s = 0; s < 2; s++)
                for (int r = 0; r < Dr; r++)
                    m->th[(size_t)(l * 2 + s) * ld + r] = T(m, q, l, s, r);
        const int k = svd(m, Dl * 2, Dr);
        for (int j = 0; j < k; j++)
            for (int l = 0; l < Dl; l++)
                for (int s = 0; s < 2; s++)
                    T(m, q, l, s, j) = m->U[(size_t)(l * 2 + s) * ld + j];
        const int Dn = m->D[q + 2];
        for (int s = 0; s < 2; s++)
            for (int r = 0; r < Dn; r++) {
                for (int j = 0; j < k; j++) {
                    cplx a = 0;
                    for (int x = 0; x < Dr; x++)
                        a += m->Vh[(size_t)j * ld + x] * T(m, q + 1, x, s, r);
                    m->L0[j] = m->sv[j] * a;
                }
                for (int j = 0; j < k; j++)
                    T(m, q + 1, j, s, r) = m->L0[j];
            }
        m->D[q + 1] = k;
        m->oc = q + 1;
    } else {
        /* A[q] as Dl x (2*Dr) = U S Vh;  A[q] <- Vh,  A[q-1] <- A[q-1] (U S) */
        for (int l = 0; l < Dl; l++)
            for (int s = 0; s < 2; s++)
                for (int r = 0; r < Dr; r++)
                    m->th[(size_t)l * ld + (s * Dr + r)] = T(m, q, l, s, r);
        const int k = svd(m, Dl, 2 * Dr);
        const int Dp = m->D[q - 1];
        for (int l = 0; l < Dp; l++)
            for (int s = 0; s < 2; s++) {
                for (int j = 0; j < k; j++) {
                    cplx a = 0;
                    for (int x = 0; x < Dl; x++)
                        a += T(m, q - 1, l, s, x) * m->U[(size_t)x * ld + j];
                    m->L0[j] = m->sv[j] * a;
                }
                for (int j = 0; j < k; j++)
                    T(m, q - 1, l, s, j) = m->L0[j];
            }
        for (int j = 0; j < k; j++)
            for (int s = 0; s < 2; s++)
                for (int r = 0; r < Dr; r++)
                    T(m, q, j, s, r) = m->Vh[(size_t)j * ld + (s * Dr + r)];
        m->D[q] = k;
        m->oc = q - 1;
    }
}

static void move_centre(mps_t *m, int target)
{
    while (m->oc < target)
        shift_centre(m, +1);
    while (m->oc > target)
        shift_centre(m, -1);
}

/* Apply a permutation of the four bit patterns of sites (p, p + 1):
 * new[perm[s1 * 2 + s2]] = old[s1 * 2 + s2]. Covers CX (either direction) and SWAP. */
static void two_site(mps_t *m, int p, const int perm[4])
{
    move_centre(m, p);
    const int Dl = m->D[p], Dm = m->D[p + 1], Dr = m->D[p + 2], ld = 2 * m->chi;
    double scale;
    for (int l = 0; l < Dl; l++)
        for (int s1 = 0; s1 < 2; s1++)
            for (int s2 = 0; s2 < 2; s2++) {
                const int t = perm[s1 * 2 + s2], a = t >> 1, b = t & 1;
                for (int r = 0; r < Dr; r++) {
                    cplx v = 0;
                    for (int x = 0; x < Dm; x++)
                        v += T(m, p, l, s1, x) * T(m, p + 1, x, s2, r);
                    m->th[(size_t)(l * 2 + a) * ld + (b * Dr + r)] = v;
                }
            }
    const int k = cut_bond(m, svd(m, Dl * 2, 2 * Dr), &scale);
    for (int j = 0; j < k; j++) {
        for (int l = 0; l < Dl; l++)
            for (int s = 0; s < 2; s++)
                T(m, p, l, s, j) = m->U[(size_t)(l * 2 + s) * ld + j];
        for (int s = 0; s < 2; s++)
            for (int r = 0; r < Dr; r++)
                T(m, p + 1, j, s, r) = m->sv[j] * scale * m->Vh[(size_t)j * ld + (s * Dr + r)];
    }
    m->D[p + 1] = k;
    m->oc = p + 1;
}

static void gate1(mps_t *m, int q, const cplx g[4])
{
    const int p = m->where[q], Dl = m->D[p], Dr = m->D[p + 1];
    for (int l = 0; l < Dl; l++)
        for (int r = 0; r < Dr; r++) {
            const cplx a0 = T(m, p, l, 0, r), a1 = T(m, p, l, 1, r);
            T(m, p, l, 0, r) = g[0] * a0 + g[1] * a1;
            T(m, p, l, 1, r) = g[2] * a0 + g[3] * a1;
        }
}

static void gate_cx(mps_t *m, int c, int t)
{
    static const int SWAP[4] = {0, 2, 1, 3}, CXL[4] = {0, 1, 3, 2}, CXR[4] = {0, 3, 2, 1};
    /* bring the control next to the target, remembering the new order */
    while (abs(m->where[c] - m->where[t]) > 1) {
        const int pc = m->where[c], lo = m->where[t] > pc ? pc : pc - 1;
        two_site(m, lo, SWAP);
        const int a = m->at[lo], b = m->at[lo + 1];
        m->at[lo] = b, m->at[lo + 1] = a;
        m->where[a] = lo + 1, m->where[b] = lo;
    }
    if (m->where[c] < m->where[t])
        two_site(m, m->where[c], CXL); /* control on the left site */
    else
        two_site(m, m->where[t], CXR);
}

/* measure the qubit at logical index q: returns the outcome and collapses the state */
static int measure(mps_t *m, int q)
{
    const int p = m->where[q];
    move_centre(m, p);
    const int Dl = m->D[p], Dr = m->D[p + 1];
    double pr[2] = {0, 0};
    for (int s = 0; s < 2; s++)
        for (int l = 0; l < Dl; l++)
            for (int r = 0; r < Dr; r++)
                pr[s] += creal(T(m, p, l, s, r)) * creal(T(m, p, l, s, r)) + cimag(T(m, p, l, s, r)) * cimag(T(m, p, l, s, r));
    const int v = uniform() * (pr[0] + pr[1]) >= pr[0] && pr[1] > 0;
    const double sc = 1 / sqrt(pr[v]);
    for (int l = 0; l < Dl; l++)
        for (int r = 0; r < Dr; r++) {
            T(m, p, l, v, r) *= sc;
            T(m, p, l, !v, r) = 0;
        }
    return v;
}

static void run_gate(mps_t *m, const fz_qop_t *o)
{
    if (o->kind == FZQ_CX)
        gate_cx(m, o->q0, o->q1);
    else {
        cplx g[4];
        fzq_matrix(o->kind, o->slot >= 0 ? m->slots[o->slot] : o->angle, g);
        gate1(m, o->q0, g);
    }
}

static int alloc_one(mps_t *m)
{
    const size_t chi = (size_t)m->chi, n = (size_t)m->n;
    free(m->A), free(m->th), free(m->W), free(m->V), free(m->U), free(m->Vh), free(m->L0), free(m->L1), free(m->sv), free(m->cn), free(m->ord);
    m->A = calloc(n * 2 * chi * chi, sizeof *m->A);
    m->th = calloc(4 * chi * chi, sizeof *m->th);
    m->W = calloc(4 * chi * chi, sizeof *m->W);
    m->V = calloc(4 * chi * chi, sizeof *m->V);
    m->U = calloc(4 * chi * chi, sizeof *m->U);
    m->Vh = calloc(4 * chi * chi, sizeof *m->Vh);
    m->L0 = calloc(2 * chi, sizeof *m->L0);
    m->L1 = calloc(2 * chi, sizeof *m->L1);
    m->sv = calloc(2 * chi, sizeof *m->sv);
    m->cn = calloc(2 * chi, sizeof *m->cn);
    m->ord = calloc(2 * chi, sizeof *m->ord);
    return m->A && m->th && m->W && m->V && m->U && m->Vh && m->L0 && m->L1 && m->sv && m->cn && m->ord ? 0 : -1;
}

int fz_backend_init(const fz_circuit_t *circ, int ncirc, uint64_t seed)
{
    g_m = calloc((size_t)(ncirc > 0 ? ncirc : 1), sizeof *g_m);
    if (!g_m)
        return -1;
    g_n = ncirc;
    for (int i = 0; i < ncirc; i++) {
        mps_t *m = &g_m[i];
        m->c = &circ[i];
        m->n = (int)circ[i].nq;
        m->chi = g_chi;
        m->D = calloc((size_t)m->n + 2, sizeof *m->D);
        m->where = calloc((size_t)m->n + 1, sizeof *m->where);
        m->at = calloc((size_t)m->n + 1, sizeof *m->at);
        m->slots = calloc(circ[i].nslots + 1, sizeof *m->slots);
        m->bits = calloc((size_t)m->n + 1, 1);
        if (!m->D || !m->where || !m->at || !m->slots || !m->bits || alloc_one(m) != 0) {
            fprintf(stderr, "backend mps: out of memory for circuit '%s' (chi=%d)\n", circ[i].name, g_chi);
            return -1;
        }
        reset_state(m);
    }
    fz_backend_reset(seed);
    return 0;
}

void fz_backend_reset(uint64_t seed)
{
    uint64_t x = seed ^ 0x6d7073ull;
    for (int i = 0; i < 4; i++)
        g_s[i] = splitmix(&x);
    g_max_bond = 1;
    g_trunc = 0;
}

void fz_backend_submit(int circ, const double *slots, uint32_t shots)
{
    mps_t *m = &g_m[circ];
    memcpy(m->slots, slots, m->c->nslots * sizeof *slots);
    m->shots = shots;
}

static void put_bit(uint64_t *row, uint32_t b, int v)
{
    if (g_ro_flip > 0 && uniform() < g_ro_flip)
        v = !v;
    if (v)
        row[b >> 6] |= 1ull << (b & 63);
    else
        row[b >> 6] &= ~(1ull << (b & 63));
}

void fz_backend_collect(int circ, uint64_t *words)
{
    mps_t *m = &g_m[circ];
    const fz_circuit_t *c = m->c;
    const uint32_t W = (c->nc + 63) / 64, shots = m->shots;
    memset(words, 0, (size_t)shots * W * sizeof *words);

    if (c->flags & FZ_CIRC_DYNAMIC) {
        for (uint32_t k = 0; k < shots; k++) {
            uint64_t *row = words + (size_t)k * W;
            reset_state(m);
            for (uint32_t i = 0; i < c->nops; i++) {
                const fz_qop_t *o = &c->ops[i];
                if (o->cbit >= 0 && (int)((row[o->cbit >> 6] >> (o->cbit & 63)) & 1) != (int)o->cval)
                    continue;
                if (o->kind == FZQ_MEASURE)
                    put_bit(row, (uint32_t)o->mbit, measure(m, o->q0));
                else if (o->kind == FZQ_RESET) {
                    if (measure(m, o->q0)) {
                        cplx x[4];
                        fzq_matrix(FZQ_X, 0, x);
                        gate1(m, o->q0, x);
                    }
                } else
                    run_gate(m, o);
            }
        }
        return;
    }
    reset_state(m);
    for (uint32_t i = 0; i < c->nops; i++)
        run_gate(m, &c->ops[i]);
    /* right-canonical form, then sample site by site from the left */
    move_centre(m, 0);
    for (uint32_t k = 0; k < shots; k++) {
        int Dl = 1;
        m->L0[0] = 1;
        for (int p = 0; p < m->n; p++) {
            const int Dr = m->D[p + 1];
            double pr[2] = {0, 0};
            cplx *v[2] = {m->th, m->th + m->chi};
            for (int s = 0; s < 2; s++)
                for (int r = 0; r < Dr; r++) {
                    cplx a = 0;
                    for (int l = 0; l < Dl; l++)
                        a += m->L0[l] * T(m, p, l, s, r);
                    v[s][r] = a;
                    pr[s] += creal(a) * creal(a) + cimag(a) * cimag(a);
                }
            const int s = uniform() * (pr[0] + pr[1]) >= pr[0] && pr[1] > 0;
            const double sc = 1 / sqrt(pr[s]);
            for (int r = 0; r < Dr; r++)
                m->L0[r] = v[s][r] * sc;
            Dl = Dr;
            m->bits[m->at[p]] = (uint8_t)s;
        }
        uint64_t *row = words + (size_t)k * W;
        for (uint32_t b = 0; b < c->nc; b++)
            if (c->meas[b] >= 0)
                put_bit(row, b, m->bits[c->meas[b]]);
    }
}

/* Test hooks, not part of fz_abi.h. fz_mps_run prepares the final state of a
 * static circuit with the slots of the last submit; fz_mps_probability then
 * returns the probability of one complete outcome (bits[q] = value of logical
 * qubit q) by contracting the chain. */
void fz_mps_run(int circ)
{
    mps_t *m = &g_m[circ];
    reset_state(m);
    for (uint32_t i = 0; i < m->c->nops; i++)
        run_gate(m, &m->c->ops[i]);
}

double fz_mps_probability(int circ, const uint8_t *bits)
{
    mps_t *m = &g_m[circ];
    int Dl = 1;
    m->L0[0] = 1;
    for (int p = 0; p < m->n; p++) {
        const int Dr = m->D[p + 1], s = bits[m->at[p]];
        for (int r = 0; r < Dr; r++) {
            cplx a = 0;
            for (int l = 0; l < Dl; l++)
                a += m->L0[l] * T(m, p, l, s, r);
            m->L1[r] = a;
        }
        for (int r = 0; r < Dr; r++)
            m->L0[r] = m->L1[r];
        Dl = Dr;
    }
    return creal(m->L0[0]) * creal(m->L0[0]) + cimag(m->L0[0]) * cimag(m->L0[0]);
}

int fz_mps_max_bond(void) { return g_max_bond; }
double fz_mps_discarded(void) { return g_trunc; }

const char *fz_backend_name(void)
{
    static char name[200];
    snprintf(name, sizeof name, "mps (matrix product state, chi=%d; largest bond used %d; largest discarded weight %.3g%s", g_chi, g_max_bond,
             g_trunc, g_trunc > 0 ? " - RESULTS ARE APPROXIMATE, raise chi" : " - exact");
    if (g_ro_flip > 0)
        snprintf(name + strlen(name), sizeof name - strlen(name), "; readout-flip=%g", g_ro_flip);
    snprintf(name + strlen(name), sizeof name - strlen(name), ")");
    return name;
}

int fz_backend_option(const char *key, const char *value)
{
    char *end;
    if (!strcmp(key, "chi")) {
        const long v = strtol(value, &end, 10);
        if (end == value || *end || v < 1 || v > 256)
            return -1;
        g_chi = (int)v;
        for (int i = 0; i < g_n; i++) {
            g_m[i].chi = g_chi;
            if (alloc_one(&g_m[i]) != 0)
                return -1;
            reset_state(&g_m[i]);
        }
        return 0;
    }
    if (!strcmp(key, "readout-flip")) {
        const double v = strtod(value, &end);
        if (end == value || *end || !(v >= 0 && v <= 1))
            return -1;
        g_ro_flip = v;
        return 0;
    }
    return -1;
}
