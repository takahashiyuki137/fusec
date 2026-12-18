/* backend_null.c - no quantum simulation: every measured bit is an
 * independent coin flip with probability p (option p=..., default 0.5).
 * Use it to measure the classical side alone, or for circuits too large
 * for the state-vector reference backend. */
#include <stdlib.h>
#include <string.h>

#include "fz_abi.h"

const int fz_backend_abi_version = FZ_ABI_VERSION;

static const fz_circuit_t *g_circ;
static int g_ncirc;
static uint32_t g_shots[256];
static uint64_t g_s[4];
static double g_p = 0.5;

static uint64_t splitmix(uint64_t *x)
{
    uint64_t z = (*x += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static uint64_t next(void)
{
    const uint64_t r = rotl(g_s[1] * 5, 7) * 9, t = g_s[1] << 17;
    g_s[2] ^= g_s[0], g_s[3] ^= g_s[1], g_s[1] ^= g_s[2], g_s[0] ^= g_s[3];
    g_s[2] ^= t;
    g_s[3] = rotl(g_s[3], 45);
    return r;
}

int fz_backend_init(const fz_circuit_t *circ, int ncirc, uint64_t seed)
{
    if (ncirc > 256)
        return -1;
    g_circ = circ;
    g_ncirc = ncirc;
    fz_backend_reset(seed);
    return 0;
}

void fz_backend_reset(uint64_t seed)
{
    uint64_t x = seed ^ 0x6e756c6cull;
    for (int i = 0; i < 4; i++)
        g_s[i] = splitmix(&x);
}

void fz_backend_submit(int circ, const double *slots, uint32_t shots)
{
    (void)slots;
    g_shots[circ] = shots;
}

void fz_backend_collect(int circ, uint64_t *words)
{
    const fz_circuit_t *c = &g_circ[circ];
    const uint32_t W = (c->nc + 63) / 64, shots = g_shots[circ];
    memset(words, 0, (size_t)shots * W * sizeof *words);
    for (uint32_t s = 0; s < shots; s++)
        for (uint32_t b = 0; b < c->nc; b++)
            if ((double)(next() >> 11) * (1.0 / 9007199254740992.0) < g_p)
                words[(size_t)s * W + (b >> 6)] |= 1ull << (b & 63);
}

const char *fz_backend_name(void) { return "null (independent coin flips)"; }

int fz_backend_option(const char *key, const char *value)
{
    if (!strcmp(key, "p")) {
        g_p = atof(value);
        return g_p >= 0 && g_p <= 1 ? 0 : -1;
    }
    return -1;
}
