/* ports_fanout.c - port transport for other classical sites (for example a
 * group of GPU nodes) that must never be able to slow the tick down.
 *
 * Every port is a block in one shared-memory file (layout and protocol:
 * fz_fanout.h). The tick loop is the only writer of its output ports and a
 * reader of its input ports:
 *
 *   send : two counter stores and one copy. Independent of the number and
 *          the state of the readers.
 *   recv : at most FZ_FANOUT_TRIES attempts to take a consistent copy of the
 *          latest value. If the other site is in the middle of a write every
 *          time, or has not written since the last tick, the port keeps its
 *          previous value and the event is counted. recv never waits.
 *
 * The file is created and mapped once, before the loop; send and recv make
 * no system call and allocate nothing.
 *
 * Options:
 *   path=FILE   the shared file (default /dev/shm/fz_ports)
 *
 * Counters (in the run report): sends, fresh / stale / busy receives.
 * Not provided: delivery of every tick to every reader (a reader that polls
 * too slowly skips ticks, by design), and transport between machines. For
 * the latter, a process on this node reads the block and forwards it with
 * whatever the cluster uses; that forwarder is outside layer 1.
 */
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "fz_abi.h"
#include "fz_fanout.h"

#ifndef FZ_FANOUT_TRIES
#define FZ_FANOUT_TRIES 4
#endif

static char g_path[256] = "/dev/shm/fz_ports";
static fzf_header_t *g_hdr;
static fzf_block_t *g_blk[FZF_MAX_PORTS];
static uint32_t g_bytes[FZF_MAX_PORTS];
static uint64_t g_last[FZF_MAX_PORTS];
static uint64_t g_sum, g_sends, g_fresh, g_stale, g_busy;
static int g_failed;

static void fold(const void *p, uint64_t n)
{
    const unsigned char *b = (const unsigned char *)p;
    for (uint64_t i = 0; i < n; i++)
        g_sum = (g_sum ^ b[i]) * 1099511628211ull;
}

static void map_file(void)
{
    if (fz_port_count > FZF_MAX_PORTS) {
        fprintf(stderr, "ports fanout: %d ports, at most %d are supported\n", fz_port_count, FZF_MAX_PORTS);
        g_failed = 1;
        return;
    }
    uint64_t off = (sizeof(fzf_header_t) + 63) & ~63ull, offs[FZF_MAX_PORTS];
    for (int i = 0; i < fz_port_count; i++) {
        const fz_port_info_t *p = &fz_port_table[i];
        g_bytes[i] = p->bits ? ((p->n + 63) / 64) * 8 : p->n * 8;
        offs[i] = off;
        off += 64 + ((g_bytes[i] + 63) & ~63u);
    }
    const int fd = open(g_path, O_RDWR | O_CREAT, 0600);
    if (fd < 0 || ftruncate(fd, (off_t)off) != 0) {
        perror(g_path);
        g_failed = 1;
        if (fd >= 0)
            close(fd);
        return;
    }
    void *m = mmap(NULL, off, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) {
        perror("ports fanout: mmap");
        g_failed = 1;
        return;
    }
    (void)mlock(m, off); /* best effort: keep the pages resident */
    g_hdr = m;
    g_hdr->version = FZF_VERSION;
    g_hdr->nport = (uint32_t)fz_port_count;
    g_hdr->total_bytes = off;
    for (int i = 0; i < fz_port_count; i++) {
        const fz_port_info_t *p = &fz_port_table[i];
        fzf_port_t *d = &g_hdr->port[i];
        memset(d->name, 0, sizeof d->name);
        strncpy(d->name, p->name, sizeof d->name - 1);
        d->out = p->out, d->bits = p->bits, d->n = p->n, d->bytes = g_bytes[i], d->offset = offs[i];
        g_blk[i] = (fzf_block_t *)((char *)m + offs[i]);
        /* a writer killed between its two counter stores leaves the counter odd; even it so readers keep the right parity */
        const uint64_t s = atomic_load_explicit(&g_blk[i]->seq, memory_order_relaxed);
        if (s & 1)
            atomic_store_explicit(&g_blk[i]->seq, s + 1, memory_order_release);
    }
    g_hdr->magic = FZF_MAGIC; /* last: a reader that sees the magic sees a complete header */
}

void fz_ports_reset(uint64_t seed)
{
    (void)seed;
    if (!g_hdr && !g_failed)
        map_file();
    g_sum = 1469598103934665603ull;
    g_sends = g_fresh = g_stale = g_busy = 0;
    for (int i = 0; i < FZF_MAX_PORTS; i++)
        g_last[i] = 0;
}

void fz_port_recv(int port, double *dst, uint32_t n)
{
    static double tmp[4096];
    if (!g_hdr || n > 4096)
        return;
    uint64_t tick = 0;
    if (!fzf_read(g_blk[port], tmp, n * 8, FZ_FANOUT_TRIES, &tick)) {
        g_busy++; /* the other site was writing every time: keep the previous value */
        return;
    }
    if (tick == g_last[port]) {
        g_stale++; /* nothing new since the last tick: keep the previous value */
        return;
    }
    g_last[port] = tick;
    g_fresh++;
    memcpy(dst, tmp, (size_t)n * 8);
}

void fz_port_send_f64(int port, const double *src, uint32_t n)
{
    fold(&port, sizeof port);
    fold(src, (uint64_t)n * sizeof *src);
    if (g_hdr)
        fzf_write(g_blk[port], src, n * 8);
    g_sends++;
}

void fz_port_send_bits(int port, const uint64_t *words, uint32_t nbits)
{
    const uint32_t bytes = ((nbits + 63) / 64) * 8;
    fold(&port, sizeof port);
    fold(words, bytes);
    if (g_hdr)
        fzf_write(g_blk[port], words, bytes);
    g_sends++;
}

uint64_t fz_ports_checksum(void) { return g_sum; }

const char *fz_ports_name(void)
{
    static char name[420];
    if (g_failed)
        snprintf(name, sizeof name, "fanout (FAILED to map %s: nothing was published)", g_path);
    else
        snprintf(name, sizeof name, "fanout (shared memory %s; %llu sends; receives: %llu fresh, %llu stale, %llu busy)", g_path,
                 (unsigned long long)g_sends, (unsigned long long)g_fresh, (unsigned long long)g_stale, (unsigned long long)g_busy);
    return name;
}

int fz_ports_option(const char *key, const char *value)
{
    if (!strcmp(key, "path") && strlen(value) < sizeof g_path) {
        strcpy(g_path, value);
        return 0;
    }
    return -1;
}
