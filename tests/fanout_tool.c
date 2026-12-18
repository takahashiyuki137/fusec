/* Reader / writer for the fan-out port test.
 *   fanout_tool read  FILE PORT MILLISECONDS   read an output port as fast as possible; every copy
 *                                              must be consistent (all elements equal)
 *   fanout_tool write FILE PORT MILLISECONDS   publish increasing values on an input port
 */
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "fz_fanout.h"

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

int main(int argc, char **argv)
{
    if (argc != 5)
        return 2;
    const int writing = !strcmp(argv[1], "write");
    const double ms = atof(argv[4]);
    int fd = -1;
    struct stat st;
    for (int i = 0; i < 200; i++) { /* wait for the program to create the file */
        fd = open(argv[2], writing ? O_RDWR : O_RDONLY);
        if (fd >= 0 && fstat(fd, &st) == 0 && st.st_size >= (off_t)sizeof(fzf_header_t))
            break;
        if (fd >= 0)
            close(fd);
        fd = -1;
        usleep(10000);
    }
    if (fd < 0)
        return 3;
    const fzf_header_t *h = mmap(NULL, (size_t)st.st_size, writing ? PROT_READ | PROT_WRITE : PROT_READ, MAP_SHARED, fd, 0);
    if (h == MAP_FAILED || h->magic != FZF_MAGIC)
        return 4;
    const fzf_port_t *p = NULL;
    for (uint32_t i = 0; i < h->nport; i++)
        if (!strcmp(h->port[i].name, argv[3]))
            p = &h->port[i];
    if (!p || p->bits || p->n > 4096)
        return 5;
    fzf_block_t *b = (fzf_block_t *)((char *)(uintptr_t)h + p->offset);
    static double buf[4096];
    const double t0 = now_ms();
    unsigned long long n = 0, busy = 0, torn = 0, fresh = 0;
    uint64_t last = 0;
    if (writing) {
        if (p->out)
            return 6;
        while (now_ms() - t0 < ms) {
            for (uint32_t i = 0; i < p->n; i++)
                buf[i] = (double)(n % 1000 + 1);
            fzf_write(b, buf, p->bytes);
            n++;
            usleep(50);
        }
        printf("wrote %llu values\n", n);
        return 0;
    }
    while (now_ms() - t0 < ms) {
        uint64_t tick;
        if (!fzf_read(b, buf, p->bytes, 1, &tick)) {
            busy++;
            continue;
        }
        n++;
        fresh += tick != last;
        last = tick;
        for (uint32_t i = 1; i < p->n; i++)
            if (buf[i] != buf[0]) {
                torn++;
                break;
            }
    }
    printf("reads %llu, distinct ticks seen %llu, attempts that met a write in progress %llu, inconsistent copies %llu\n", n, fresh, busy, torn);
    return torn ? 1 : 0;
}
