/* backend_sim.c - reference backend: exact state-vector simulation with
 * shot sampling. Deterministic for a given seed. All buffers are allocated
 * in fz_backend_init; submit/collect allocate nothing and make no system
 * call, so the hot-loop guard can stay on with this backend.
 *
 * Static circuits are simulated once per submit and sampled `shots` times.
 * Dynamic circuits (mid-circuit measurement, reset, classically conditioned
 * operations) are simulated once per shot: each measurement draws an
 * outcome, collapses the state and records the bit; conditioned operations
 * look at the bits recorded so far in that shot.
 *
 * Options:
 *   sample-mode=joint     (default) sample bit strings from |psi|^2
 *   sample-mode=marginal  sample every bit independently from its marginal:
 *                         same single-bit statistics, correlations removed
 *   readout-flip=p        flip every measured bit with probability p
 *   depol1=p              after every single-qubit gate except rz/p/id, apply
 *                         a uniformly random Pauli (X, Y or Z) with probability p
 *   depol2=p              after every cx, apply one of the 15 non-identity
 *                         two-qubit Paulis, chosen uniformly, with probability p
 *
 * The noise options are a generic stochastic-Pauli model for experiments.
 * They do not describe any device. With depol1/depol2 the circuit is
 * simulated once per shot (one random trajectory per shot).
 * sample-mode=marginal is only defined for static circuits.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fz_qsim.h"

#define SIM_MAX_QUBITS 26

typedef struct {
    const fz_circuit_t *c;
    double complex *psi;
    double *slots, *u, *p1;
    uint64_t *idx;
    uint32_t shots;
} sim_t;

const int fz_backend_abi_version = FZ_ABI_VERSION;

static sim_t *g_sim;
static int g_n, g_marginal, g_any_dynamic;
static double g_ro_flip, g_dep1, g_dep2;
static uint64_t g_s[4];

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

static void sift(double *a, uint32_t i, uint32_t n)
{
    for (;;) {
        uint32_t l = 2 * i + 1, r = l + 1, m = i;
        if (l < n && a[l] > a[m])
            m = l;
        if (r < n && a[r] > a[m])
            m = r;
        if (m == i)
            return;
        double t = a[i];
        a[i] = a[m], a[m] = t;
        i = m;
    }
}

static void sort_doubles(double *a, uint32_t n) /* in place, no allocation */
{
    if (n <= 32) {
        for (uint32_t i = 1; i < n; i++) {
            double v = a[i];
            uint32_t j = i;
            for (; j > 0 && a[j - 1] > v; j--)
                a[j] = a[j - 1];
            a[j] = v;
        }
        return;
    }
    for (uint32_t i = n / 2; i-- > 0;)
        sift(a, i, n);
    for (uint32_t end = n - 1; end > 0; end--) {
        double t = a[0];
        a[0] = a[end], a[end] = t;
        sift(a, 0, end);
    }
}

int fz_backend_init(const fz_circuit_t *circ, int ncirc, uint64_t seed)
{
    g_sim = calloc((size_t)(ncirc > 0 ? ncirc : 1), sizeof *g_sim);
    if (!g_sim)
        return -1;
    g_n = ncirc;
    for (int i = 0; i < ncirc; i++) {
        sim_t *s = &g_sim[i];
        s->c = &circ[i];
        if (circ[i].nq > SIM_MAX_QUBITS) {
            fprintf(stderr, "backend sim: circuit '%s' has %u qubits; the state-vector reference backend stops at %d (use the null backend)\n",
                    circ[i].name, circ[i].nq, SIM_MAX_QUBITS);
            return -1;
        }
        s->psi = malloc(sizeof *s->psi << circ[i].nq);
        s->slots = calloc(circ[i].nslots + 1, sizeof *s->slots);
        s->u = calloc(circ[i].max_shots + 1, sizeof *s->u);
        s->idx = calloc(circ[i].max_shots + 1, sizeof *s->idx);
        s->p1 = calloc(circ[i].nq + 1, sizeof *s->p1);
        if (!s->psi || !s->slots || !s->u || !s->idx || !s->p1)
            return -1;
        memset(s->psi, 0, sizeof *s->psi << circ[i].nq); /* touch every page now */
        g_any_dynamic |= (circ[i].flags & FZ_CIRC_DYNAMIC) != 0;
    }
    fz_backend_reset(seed);
    return 0;
}

void fz_backend_reset(uint64_t seed)
{
    uint64_t x = seed ^ 0x73696dull;
    for (int i = 0; i < 4; i++)
        g_s[i] = splitmix(&x);
}

void fz_backend_submit(int circ, const double *slots, uint32_t shots)
{
    sim_t *s = &g_sim[circ];
    memcpy(s->slots, slots, s->c->nslots * sizeof *slots);
    s->shots = shots;
}

static void pauli(double complex *psi, int n, int q, int which)
{
    double complex m[4];
    if (which == 0)
        return;
    fzq_matrix(which == 1 ? FZQ_X : which == 2 ? FZQ_Y : FZQ_Z, 0, m);
    fzq_apply1(psi, n, q, m);
}

/* One noisy trajectory: the circuit with random Paulis inserted. */
static void run_trajectory(sim_t *s)
{
    const fz_circuit_t *c = s->c;
    const int n = (int)c->nq;
    const size_t dim = (size_t)1 << n;
    for (size_t i = 0; i < dim; i++)
        s->psi[i] = 0;
    s->psi[0] = 1;
    for (uint32_t k = 0; k < c->nops; k++) {
        const fz_qop_t *o = &c->ops[k];
        if (o->kind == FZQ_CX) {
            fzq_applycx(s->psi, n, o->q0, o->q1);
            if (g_dep2 > 0 && uniform() < g_dep2) {
                const int r = 1 + (int)(next() % 15);
                pauli(s->psi, n, o->q0, r & 3);
                pauli(s->psi, n, o->q1, r >> 2);
            }
        } else {
            double complex m[4];
            fzq_matrix(o->kind, o->slot >= 0 ? s->slots[o->slot] : o->angle, m);
            fzq_apply1(s->psi, n, o->q0, m);
            if (g_dep1 > 0 && o->kind != FZQ_RZ && o->kind != FZQ_P && o->kind != FZQ_ID && uniform() < g_dep1)
                pauli(s->psi, n, o->q0, 1 + (int)(next() % 3));
        }
    }
}

/* One shot of a dynamic circuit; row receives the classical bits. */
static void run_dynamic(sim_t *s, uint64_t *row)
{
    const fz_circuit_t *c = s->c;
    const int n = (int)c->nq;
    const size_t dim = (size_t)1 << n;
    for (size_t i = 0; i < dim; i++)
        s->psi[i] = 0;
    s->psi[0] = 1;
    for (uint32_t k = 0; k < c->nops; k++) {
        const fz_qop_t *o = &c->ops[k];
        if (o->cbit >= 0 && (int)((row[o->cbit >> 6] >> (o->cbit & 63)) & 1) != (int)o->cval)
            continue;
        if (o->kind == FZQ_MEASURE || o->kind == FZQ_RESET) {
            const double p1 = fzq_prob1(s->psi, n, o->q0);
            const int v = uniform() < p1;
            fzq_collapse(s->psi, n, o->q0, v, v ? p1 : 1.0 - p1);
            if (o->kind == FZQ_RESET) {
                if (v)
                    pauli(s->psi, n, o->q0, 1);
                continue;
            }
            const int rec = (g_ro_flip > 0 && uniform() < g_ro_flip) ? !v : v;
            const uint64_t bit = 1ull << (o->mbit & 63);
            if (rec)
                row[o->mbit >> 6] |= bit;
            else
                row[o->mbit >> 6] &= ~bit;
        } else if (o->kind == FZQ_CX) {
            fzq_applycx(s->psi, n, o->q0, o->q1);
            if (g_dep2 > 0 && uniform() < g_dep2) {
                const int r = 1 + (int)(next() % 15);
                pauli(s->psi, n, o->q0, r & 3);
                pauli(s->psi, n, o->q1, r >> 2);
            }
        } else {
            double complex m[4];
            fzq_matrix(o->kind, o->slot >= 0 ? s->slots[o->slot] : o->angle, m);
            fzq_apply1(s->psi, n, o->q0, m);
            if (g_dep1 > 0 && o->kind != FZQ_RZ && o->kind != FZQ_P && o->kind != FZQ_ID && uniform() < g_dep1)
                pauli(s->psi, n, o->q0, 1 + (int)(next() % 3));
        }
    }
}

static void marginals(sim_t *s)
{
    const fz_circuit_t *c = s->c;
    const size_t dim = (size_t)1 << c->nq;
    for (uint32_t q = 0; q < c->nq; q++)
        s->p1[q] = 0;
    for (size_t i = 0; i < dim; i++) {
        const double p = creal(s->psi[i]) * creal(s->psi[i]) + cimag(s->psi[i]) * cimag(s->psi[i]);
        for (uint32_t q = 0; q < c->nq; q++)
            if ((i >> q) & 1)
                s->p1[q] += p;
    }
}

static void set_bits(const fz_circuit_t *c, uint64_t *row, uint64_t pattern)
{
    for (uint32_t b = 0; b < c->nc; b++) {
        const int32_t q = c->meas[b];
        if (q >= 0 && ((pattern >> q) & 1))
            row[b >> 6] |= 1ull << (b & 63);
    }
}

static void set_bits_marginal(const sim_t *s, uint64_t *row)
{
    const fz_circuit_t *c = s->c;
    for (uint32_t b = 0; b < c->nc; b++) {
        const int32_t q = c->meas[b];
        if (q >= 0 && uniform() < s->p1[q])
            row[b >> 6] |= 1ull << (b & 63);
    }
}

void fz_backend_collect(int circ, uint64_t *words)
{
    sim_t *s = &g_sim[circ];
    const fz_circuit_t *c = s->c;
    const uint32_t W = (c->nc + 63) / 64, shots = s->shots;
    const size_t dim = (size_t)1 << c->nq;

    memset(words, 0, (size_t)shots * W * sizeof *words);

    if (c->flags & FZ_CIRC_DYNAMIC) {
        for (uint32_t k = 0; k < shots; k++)
            run_dynamic(s, words + (size_t)k * W);
        return; /* readout-flip was applied where each bit was recorded */
    }
    if (g_dep1 > 0 || g_dep2 > 0) {
        /* gate noise: one trajectory and one outcome per shot */
        for (uint32_t k = 0; k < shots; k++) {
            run_trajectory(s);
            if (g_marginal) {
                marginals(s);
                set_bits_marginal(s, words + (size_t)k * W);
                continue;
            }
            const double u = uniform();
            double cum = 0;
            size_t pick = 0, last = 0;
            for (size_t i = 0; i < dim; i++) {
                const double p = creal(s->psi[i]) * creal(s->psi[i]) + cimag(s->psi[i]) * cimag(s->psi[i]);
                if (p > 0)
                    last = i;
                cum += p;
                if (u < cum) {
                    pick = i;
                    break;
                }
                pick = last;
            }
            set_bits(c, words + (size_t)k * W, pick);
        }
    } else {
        fzq_run(s->psi, (int)c->nq, c->ops, (int)c->nops, s->slots);
        if (g_marginal) {
            marginals(s);
            for (uint32_t k = 0; k < shots; k++)
                set_bits_marginal(s, words + (size_t)k * W);
        } else {
            /* joint sampling: sorted uniforms against the cumulative distribution */
            for (uint32_t k = 0; k < shots; k++)
                s->u[k] = uniform();
            sort_doubles(s->u, shots);
            double cum = 0;
            uint32_t j = 0;
            size_t last = 0;
            for (size_t i = 0; i < dim && j < shots; i++) {
                const double p = creal(s->psi[i]) * creal(s->psi[i]) + cimag(s->psi[i]) * cimag(s->psi[i]);
                if (p > 0)
                    last = i;
                cum += p;
                while (j < shots && s->u[j] < cum)
                    s->idx[j++] = i;
            }
            while (j < shots)
                s->idx[j++] = last;
            for (uint32_t i = shots; i-- > 1;) { /* undo the ordering introduced by sorting */
                const uint32_t r = (uint32_t)(next() % (i + 1));
                const uint64_t t = s->idx[i];
                s->idx[i] = s->idx[r], s->idx[r] = t;
            }
            for (uint32_t k = 0; k < shots; k++)
                set_bits(c, words + (size_t)k * W, s->idx[k]);
        }
    }
    if (g_ro_flip > 0)
        for (uint32_t k = 0; k < shots; k++)
            for (uint32_t b = 0; b < c->nc; b++)
                if (c->meas[b] >= 0 && uniform() < g_ro_flip)
                    words[(size_t)k * W + (b >> 6)] ^= 1ull << (b & 63);
}

const char *fz_backend_name(void)
{
    static char name[160];
    snprintf(name, sizeof name, "sim (state vector%s", g_marginal ? ", marginal sampling" : "");
    if (g_ro_flip > 0 || g_dep1 > 0 || g_dep2 > 0)
        snprintf(name + strlen(name), sizeof name - strlen(name), ", generic noise: readout-flip=%g depol1=%g depol2=%g", g_ro_flip, g_dep1,
                 g_dep2);
    snprintf(name + strlen(name), sizeof name - strlen(name), ")");
    return name;
}

int fz_backend_option(const char *key, const char *value)
{
    if (!strcmp(key, "sample-mode")) {
        if (!strcmp(value, "joint"))
            g_marginal = 0;
        else if (!strcmp(value, "marginal") && !g_any_dynamic)
            g_marginal = 1;
        else
            return -1;
        return 0;
    }
    double *dst = !strcmp(key, "readout-flip") ? &g_ro_flip : !strcmp(key, "depol1") ? &g_dep1 : !strcmp(key, "depol2") ? &g_dep2 : 0;
    if (dst) {
        char *end;
        const double v = strtod(value, &end);
        if (end == value || *end || !(v >= 0 && v <= 1))
            return -1;
        *dst = v;
        return 0;
    }
    return -1;
}
