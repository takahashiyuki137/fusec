/* ports_loopback.c - reference port transport for layer 1.
 * recv delivers a deterministic pseudo-random stream in [0, 1); send folds
 * the data into a checksum. No system calls, no allocation. A real
 * transport (shared memory, RDMA, ...) implements the same five functions. */
#include "fz_abi.h"

static uint64_t g_seed, g_count[64], g_sum;

static uint64_t mix(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

void fz_ports_reset(uint64_t seed)
{
    g_seed = seed;
    g_sum = 1469598103934665603ull;
    for (int i = 0; i < 64; i++)
        g_count[i] = 0;
}

void fz_port_recv(int port, double *dst, uint32_t n)
{
    uint64_t base = mix(g_seed ^ mix((uint64_t)port + 0x51ull)) + g_count[port & 63]++ * 0x9E3779B97F4A7C15ull;
    for (uint32_t i = 0; i < n; i++)
        dst[i] = (double)(mix(base + i) >> 11) * (1.0 / 9007199254740992.0);
}

static void fold(const void *p, uint64_t n)
{
    const unsigned char *b = (const unsigned char *)p;
    for (uint64_t i = 0; i < n; i++)
        g_sum = (g_sum ^ b[i]) * 1099511628211ull;
}

void fz_port_send_f64(int port, const double *src, uint32_t n)
{
    fold(&port, sizeof port);
    fold(src, (uint64_t)n * sizeof *src);
}

void fz_port_send_bits(int port, const uint64_t *words, uint32_t nbits)
{
    fold(&port, sizeof port);
    fold(words, (uint64_t)((nbits + 63) / 64) * sizeof *words);
}

uint64_t fz_ports_checksum(void) { return g_sum; }

const char *fz_ports_name(void) { return "loopback (deterministic input stream, outputs folded into a checksum)"; }

int fz_ports_option(const char *key, const char *value)
{
    (void)key, (void)value;
    return -1;
}
