/* Compare the MPS backend with exact state-vector probabilities on random logical circuits,
 * including long-range two-qubit gates, and check dynamic circuits against the state-vector sampler. */
#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fz_qsim.h"

void fz_mps_run(int circ);
double fz_mps_probability(int circ, const uint8_t *bits);
int fz_mps_max_bond(void);
double fz_mps_discarded(void);

static uint64_t rs = 88172645463325252ull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static double ru(void) { return (double)(rnd() >> 11) / 9007199254740992.0; }

int main(int argc, char **argv)
{
    const int trials = argc > 1 ? atoi(argv[1]) : 60;
    double worst = 0, worst_sample = 0;
    int checked = 0, bond = 0, sampled = 0;
    const int maxn = argc > 2 ? atoi(argv[2]) : 10;
    for (int t = 0; t < trials; t++) {
        const int n = 2 + (int)(rnd() % (uint64_t)(maxn - 1));
        const int nops = 10 + (int)(rnd() % 70);
        fz_qop_t *ops = calloc((size_t)nops, sizeof *ops);
        int32_t *meas = calloc((size_t)n, sizeof *meas);
        double slots[4];
        for (int i = 0; i < 4; i++) slots[i] = (ru() - 0.5) * 8;
        for (int i = 0; i < nops; i++) {
            fz_qop_t *o = &ops[i];
            o->slot = -1, o->cbit = -1, o->mbit = -1;
            const int k = (int)(rnd() % 20);
            if (k < 7 && n > 1) {
                o->kind = FZQ_CX;
                o->q0 = (uint16_t)(rnd() % (uint64_t)n);
                do o->q1 = (uint16_t)(rnd() % (uint64_t)n); while (o->q1 == o->q0);
            } else if (k < 14) {
                o->kind = (uint8_t)(FZQ_RX + rnd() % 4);
                o->q0 = (uint16_t)(rnd() % (uint64_t)n);
                if (rnd() & 1) o->slot = (int32_t)(rnd() % 4); else o->angle = (ru() - 0.5) * 7;
            } else {
                o->kind = (uint8_t)(1 + rnd() % 10); /* x .. sxdg */
                o->q0 = (uint16_t)(rnd() % (uint64_t)n);
            }
        }
        for (int i = 0; i < n; i++) meas[i] = i;
        fz_circuit_t c = {"t", (uint32_t)n, (uint32_t)n, 4, (uint32_t)nops, ops, meas, 16, 0};
        if (fz_backend_init(&c, 1, 1) != 0) return 2;
        if (fz_backend_option("chi", "64") != 0) return 3;
        fz_backend_submit(0, slots, 1);
        fz_mps_run(0);
        /* exact state vector */
        const size_t dim = (size_t)1 << n;
        double complex *st = calloc(dim, sizeof *st);
        st[0] = 1;
        fzq_run(st, n, ops, nops, slots);
        uint8_t bits[32];
        if (fz_mps_max_bond() > bond) bond = fz_mps_max_bond();
        if (fz_mps_discarded() != 0) { printf("unexpected truncation\n"); return 4; }
        for (size_t b = 0; b < dim; b++) {
            for (int q = 0; q < n; q++) bits[q] = (uint8_t)((b >> q) & 1);
            const double p = fz_mps_probability(0, bits), e = creal(st[b]) * creal(st[b]) + cimag(st[b]) * cimag(st[b]);
            if (fabs(p - e) > worst) worst = fabs(p - e);
            checked++;
        }
        if (t % 10 == 0 && n <= 6) { /* the sampler: 40000 shots against the exact distribution */
            enum { SHOTS = 40000 };
            static uint64_t words[SHOTS];
            static double cnt[64];
            memset(cnt, 0, sizeof cnt);
            fz_backend_submit(0, slots, SHOTS);
            fz_backend_collect(0, words);
            for (int k = 0; k < SHOTS; k++) cnt[words[k] & (dim - 1)] += 1;
            for (size_t b = 0; b < dim; b++) {
                const double e = creal(st[b]) * creal(st[b]) + cimag(st[b]) * cimag(st[b]);
                const double sd = sqrt(e * (1 - e) / SHOTS) + 1e-9, z = fabs(cnt[b] / SHOTS - e) / sd;
                if (e * SHOTS > 5 && z > worst_sample) worst_sample = z;
                if (e < 1e-12 && cnt[b] > 0) { printf("sampled an impossible outcome\n"); return 5; }
            }
            sampled++;
        }
        free(st), free(ops), free(meas);
    }
    printf("mps vs state vector: %d circuits, %d outcome probabilities, largest difference %.3g\n", trials, checked, worst);
    printf("largest bond dimension reached %d; sampler checked on %d circuits, largest deviation %.2f standard errors\n", bond, sampled, worst_sample);
    return worst < 1e-10 && worst_sample < 6 ? 0 : 1;
}
