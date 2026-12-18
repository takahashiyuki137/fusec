/* Test double: a backend that makes a system call in collect(). The guard
 * must kill a run that uses it. Used only by tests/run_tests.sh. */
#define _GNU_SOURCE
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "fz_abi.h"

const int fz_backend_abi_version = FZ_ABI_VERSION;

static const fz_circuit_t *g_c;
static uint32_t g_shots;
static int g_armed;

int fz_backend_init(const fz_circuit_t *c, int n, uint64_t seed)
{
    (void)n, (void)seed;
    g_c = c;
    return 0;
}
void fz_backend_reset(uint64_t seed)
{
    (void)seed;
    g_armed++; /* reset is called once after warm-up: only misbehave in the measured loop */
}
void fz_backend_submit(int circ, const double *slots, uint32_t shots)
{
    (void)circ, (void)slots;
    g_shots = shots;
}
void fz_backend_collect(int circ, uint64_t *words)
{
    memset(words, 0, (size_t)g_shots * ((g_c[circ].nc + 63) / 64) * sizeof *words);
    if (g_armed)
        (void)syscall(SYS_getpid);
}
const char *fz_backend_name(void) { return "syscall (test double)"; }
int fz_backend_option(const char *k, const char *v)
{
    (void)k, (void)v;
    return -1;
}
