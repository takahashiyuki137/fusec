/* backend_shm.c - forwards submit/collect to another process through the
 * mailboxes of fz_shm.h. Start the server first:
 *     ./model_sim --serve /dev/shm/fz_demo
 *     FZ_SHM=/dev/shm/fz_demo ./model_shm --ticks 1000 --guard
 * After fz_backend_init the client makes no system call. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "fz_abi.h"
#include "fz_shm.h"

const int fz_backend_abi_version = FZ_ABI_VERSION;

static fz_shm_t *g_shm;
static const fz_circuit_t *g_circ;
static uint32_t g_shots[FZ_SHM_MAX_CIRC];

static void relax(void)
{
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}

static void wait_resp(fz_mailbox_t *b)
{
    const uint64_t want = atomic_load_explicit(&b->req_seq, memory_order_relaxed);
    while (atomic_load_explicit(&b->resp_seq, memory_order_acquire) != want)
        relax();
}

int fz_backend_init(const fz_circuit_t *circ, int ncirc, uint64_t seed)
{
    const char *path = getenv("FZ_SHM");
    if (!path || !*path)
        path = "/dev/shm/fz_mailbox";
    if (ncirc > FZ_SHM_MAX_CIRC) {
        fprintf(stderr, "backend shm: at most %d circuits\n", FZ_SHM_MAX_CIRC);
        return -1;
    }
    for (int i = 0; i < ncirc; i++)
        if (circ[i].nslots > FZ_SHM_MAX_SLOTS || (uint64_t)circ[i].max_shots * ((circ[i].nc + 63) / 64) > FZ_SHM_MAX_WORDS) {
            fprintf(stderr, "backend shm: circuit '%s' does not fit the mailbox\n", circ[i].name);
            return -1;
        }
    g_circ = circ;
    struct timespec t0, t;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (;;) { /* wait up to 10 s for the server */
        g_shm = fz_shm_map(path, 0);
        if (g_shm && g_shm->magic == FZ_SHM_MAGIC && atomic_load(&g_shm->server_ready))
            break;
        if (g_shm) {
            munmap(g_shm, sizeof *g_shm);
            g_shm = 0;
        }
        clock_gettime(CLOCK_MONOTONIC, &t);
        if (t.tv_sec - t0.tv_sec > 10) {
            fprintf(stderr, "backend shm: no server at '%s' (start one with --serve)\n", path);
            return -1;
        }
        struct timespec nap = {0, 10000000};
        nanosleep(&nap, 0);
    }
    fz_backend_reset(seed);
    return 0;
}

void fz_backend_reset(uint64_t seed)
{
    fz_mailbox_t *b = &g_shm->box[0];
    b->op = 1;
    b->seed = seed;
    atomic_fetch_add_explicit(&b->req_seq, 1, memory_order_release);
    wait_resp(b);
}

void fz_backend_submit(int circ, const double *slots, uint32_t shots)
{
    fz_mailbox_t *b = &g_shm->box[circ];
    b->op = 0;
    b->shots = shots;
    b->nslots = g_circ[circ].nslots;
    memcpy(b->slots, slots, g_circ[circ].nslots * sizeof *slots);
    g_shots[circ] = shots;
    atomic_fetch_add_explicit(&b->req_seq, 1, memory_order_release);
}

void fz_backend_collect(int circ, uint64_t *words)
{
    fz_mailbox_t *b = &g_shm->box[circ];
    wait_resp(b);
    memcpy(words, b->words, (size_t)g_shots[circ] * ((g_circ[circ].nc + 63) / 64) * sizeof *words);
}

const char *fz_backend_name(void) { return "shm (remote process through shared-memory mailboxes)"; }

int fz_backend_option(const char *key, const char *value)
{
    (void)key, (void)value;
    return -1;
}
