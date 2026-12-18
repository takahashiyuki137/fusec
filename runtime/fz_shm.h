/* fz_shm.h - one request/response mailbox per circuit in a shared mapping.
 * The client (the control loop) and the server (a stand-in for a remote
 * quantum site) are separate processes. After setup neither side makes a
 * system call: both poll the sequence counters. This is the layer-1 stand-in
 * for a kernel-bypass transport; a real one keeps the same fz_abi.h calls. */
#ifndef FZ_SHM_H
#define FZ_SHM_H

#include <fcntl.h>
#include <stdatomic.h>
#include <stdint.h>
#include <sys/mman.h>
#include <unistd.h>

#define FZ_SHM_MAX_CIRC 8
#define FZ_SHM_MAX_SLOTS 4096
#define FZ_SHM_MAX_WORDS 65536
#define FZ_SHM_MAGIC 0x667a6d6278303031ull

typedef struct {
    _Atomic uint64_t req_seq;  /* bumped by the client after a request is written */
    _Atomic uint64_t resp_seq; /* set to req_seq by the server after the response is written */
    uint32_t op;               /* 0 sample, 1 reset */
    uint32_t shots, nslots, nwords;
    uint64_t seed;
    double slots[FZ_SHM_MAX_SLOTS];
    uint64_t words[FZ_SHM_MAX_WORDS];
} fz_mailbox_t;

typedef struct {
    uint64_t magic;
    _Atomic uint32_t server_ready, quit;
    fz_mailbox_t box[FZ_SHM_MAX_CIRC];
} fz_shm_t;

static inline fz_shm_t *fz_shm_map(const char *path, int create)
{
    int fd = open(path, create ? (O_RDWR | O_CREAT) : O_RDWR, 0600);
    if (fd < 0)
        return 0;
    if (create && ftruncate(fd, (off_t)sizeof(fz_shm_t)) != 0) {
        close(fd);
        return 0;
    }
    void *p = mmap(0, sizeof(fz_shm_t), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    return p == MAP_FAILED ? 0 : (fz_shm_t *)p;
}

#endif
