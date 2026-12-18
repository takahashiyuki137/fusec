/* fz_fanout.h - the shared-memory layout of the fan-out port transport and
 * the two functions every participant uses to read and write a port.
 *
 * One file, one block per port. A block is a sequence counter, a tick
 * counter and the payload. The side that owns a port (the tick loop for an
 * output port, the other site for an input port) is its only writer; any
 * number of processes may read it.
 *
 *   writer:  seq <- odd; copy payload; seq <- even        (never waits)
 *   reader:  read seq; copy payload; read seq again;
 *            the copy is valid if both reads gave the same even number
 *
 * So a write costs two counter stores and one copy whatever the readers do:
 * a reader that is slow, stopped or dead cannot delay the tick, and adding
 * readers adds nothing to the writer's path. The price is "latest value"
 * semantics: a reader that polls more slowly than the tick rate skips
 * ticks. The tick counter in each block lets it see how many.
 *
 * Include this file in the consumer (C or C++, also the host side of a GPU
 * program), map the file read-only, and call fzf_read. Python: tools/fz_fanout.py.
 */
#ifndef FZ_FANOUT_H
#define FZ_FANOUT_H

#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

#define FZF_MAGIC 0x54554f4e41465a46ull /* "FZFANOUT" */
#define FZF_VERSION 1u
#define FZF_MAX_PORTS 32
#define FZF_NAME_LEN 32

typedef struct {
    char name[FZF_NAME_LEN];
    uint32_t out;    /* 1: written by the tick loop, 0: written by the other site */
    uint32_t bits;   /* 1: payload is packed bits (uint64 words), 0: doubles */
    uint32_t n;      /* elements (bits or doubles) */
    uint32_t bytes;  /* payload size */
    uint64_t offset; /* of the block, from the start of the file */
} fzf_port_t;

typedef struct {
    uint64_t magic;
    uint32_t version, nport;
    uint64_t total_bytes;
    uint64_t reserved;
    fzf_port_t port[FZF_MAX_PORTS];
} fzf_header_t;

typedef struct {
    _Atomic uint64_t seq; /* even: stable, odd: being written */
    uint64_t tick;        /* writes so far (for an output port: ticks) */
    /* payload follows, 64-byte aligned */
} fzf_block_t;

#define FZF_PAYLOAD(b) ((void *)((char *)(b) + 64))

/* Writer side. Only the owner of the port may call this. */
static inline void fzf_write(fzf_block_t *b, const void *src, uint32_t bytes)
{
    const uint64_t s = atomic_load_explicit(&b->seq, memory_order_relaxed);
    atomic_store_explicit(&b->seq, s + 1, memory_order_relaxed);
    atomic_thread_fence(memory_order_seq_cst);
    memcpy(FZF_PAYLOAD(b), src, bytes);
    b->tick++;
    atomic_thread_fence(memory_order_seq_cst);
    atomic_store_explicit(&b->seq, s + 2, memory_order_release);
}

/* Reader side. Tries at most `tries` times and never waits. Returns 1 and
 * the tick counter when a consistent copy was taken, 0 otherwise (dst is
 * then unspecified; keep the previous value). */
static inline int fzf_read(const fzf_block_t *b, void *dst, uint32_t bytes, int tries, uint64_t *tick)
{
    fzf_block_t *bb = (fzf_block_t *)(uintptr_t)b; /* atomic loads only */
    for (int t = 0; t < tries; t++) {
        const uint64_t s0 = atomic_load_explicit(&bb->seq, memory_order_acquire);
        if (s0 & 1)
            continue;
        atomic_thread_fence(memory_order_seq_cst);
        memcpy(dst, FZF_PAYLOAD(b), bytes);
        const uint64_t k = b->tick;
        atomic_thread_fence(memory_order_seq_cst);
        if (atomic_load_explicit(&bb->seq, memory_order_acquire) == s0) {
            if (tick)
                *tick = k;
            return 1;
        }
    }
    return 0;
}

#endif
