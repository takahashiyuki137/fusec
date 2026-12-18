/* rt_probe.c - how much time does the environment take away from one core?
 *
 *   cc -std=c11 -O2 -o build/rt_probe bench/rt_probe.c
 *   ./build/rt_probe --cpu 9 --rt 80 --seconds 120
 *
 * Spins on one core reading the CPU counter and records every gap between two
 * consecutive reads that is longer than a threshold. A gap is time the core
 * spent on something other than this loop: an interrupt, another thread, or a
 * hypervisor that stopped the virtual CPU. Nothing in the spinning loop makes a
 * system call, touches new memory or takes a lock, so every gap comes from
 * outside the program.
 *
 * Any tick loop placed on the same core inherits these gaps: the largest gap is
 * a lower bound on the worst tick that the environment can produce, whatever
 * the generated code does. The probe says nothing about what the environment
 * might do in a longer run than the one measured.
 *
 * Linux only (affinity, SCHED_FIFO, mlockall). x86-64 reads the TSC; other
 * CPUs fall back to clock_gettime, which is a vDSO call and much slower.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#if defined(__x86_64__)
#include <x86intrin.h>
static inline uint64_t now_ticks(void) { return __rdtsc(); }
#else
static inline uint64_t now_ticks(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}
#endif

/* counter rate in Hz, measured against CLOCK_MONOTONIC over 200 ms */
static double counter_hz(void)
{
    struct timespec a, b;
    double ns;
    clock_gettime(CLOCK_MONOTONIC, &a);
    const uint64_t t0 = now_ticks();
    do {
        clock_gettime(CLOCK_MONOTONIC, &b);
        ns = (double)(b.tv_sec - a.tv_sec) * 1e9 + (double)(b.tv_nsec - a.tv_nsec);
    } while (ns < 200e6);
    return (double)(now_ticks() - t0) / (ns * 1e-9);
}

static const double edges_us[] = {1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 5000};
#define NEDGE (int)(sizeof edges_us / sizeof edges_us[0])
#define MAXBIG 256 /* gaps longer than 100 us whose time is kept */

int main(int argc, char **argv)
{
    int cpu = -1, rtprio = 0;
    double seconds = 60, thr_us = 1.0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--cpu") && i + 1 < argc)
            cpu = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--rt") && i + 1 < argc)
            rtprio = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seconds") && i + 1 < argc)
            seconds = atof(argv[++i]);
        else if (!strcmp(argv[i], "--threshold-us") && i + 1 < argc)
            thr_us = atof(argv[++i]);
        else {
            fprintf(stderr, "usage: %s [--cpu C] [--rt PRIO] [--seconds S] [--threshold-us T]\n", argv[0]);
            return 2;
        }
    }
    const char *pin = "not requested", *fifo = "not requested", *lock = "FAILED";
    char pin_err[64] = "", fifo_err[64] = "";
    if (cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        if (sched_setaffinity(0, sizeof set, &set) == 0)
            pin = "ok";
        else
            snprintf(pin_err, sizeof pin_err, "FAILED (%s)", strerror(errno)), pin = pin_err;
    }
    if (rtprio > 0) {
        struct sched_param sp;
        memset(&sp, 0, sizeof sp);
        sp.sched_priority = rtprio;
        if (sched_setscheduler(0, SCHED_FIFO, &sp) == 0)
            fifo = "ok";
        else
            snprintf(fifo_err, sizeof fifo_err, "FAILED (%s)", strerror(errno)), fifo = fifo_err;
    }
    static uint64_t count[NEDGE], big_at[MAXBIG], big_len[MAXBIG];
    if (mlockall(MCL_CURRENT | MCL_FUTURE) == 0)
        lock = "ok";
    const double hz = counter_hz();
    uint64_t lim[NEDGE];
    for (int e = 0; e < NEDGE; e++)
        lim[e] = (uint64_t)(edges_us[e] * 1e-6 * hz);
    const uint64_t thr = (uint64_t)(thr_us * 1e-6 * hz), lim100 = (uint64_t)(100e-6 * hz);
    uint64_t nbig = 0, ngaps = 0, maxgap = 0, lost = 0, reads = 0;
    memset(count, 0, sizeof count);

    /* ---- spinning loop: no system call until the end ---- */
    const uint64_t start = now_ticks(), end = start + (uint64_t)(seconds * hz);
    uint64_t prev = start;
    for (;;) {
        const uint64_t t = now_ticks();
        const uint64_t d = t - prev;
        reads++;
        if (d > thr) {
            ngaps++;
            lost += d;
            if (d > maxgap)
                maxgap = d;
            for (int e = NEDGE - 1; e >= 0; e--)
                if (d > lim[e]) {
                    count[e]++;
                    break;
                }
            if (d > lim100) {
                if (nbig < MAXBIG)
                    big_at[nbig] = t - start, big_len[nbig] = d;
                nbig++;
            }
        }
        prev = t;
        if (t >= end)
            break;
    }
    /* ---- end ---- */

    const double us = 1e6 / hz, total_s = (double)(prev - start) / hz;
    printf("rt_probe         cpu %d, SCHED_FIFO %d\n", cpu, rtprio);
    printf("setup            cpu pin: %s; SCHED_FIFO: %s; mlockall: %s\n", pin, fifo, lock);
    printf("counter          %.3f MHz; %.1f s spun; %llu reads (%.1f ns per read)\n", hz * 1e-6, total_s, (unsigned long long)reads,
           total_s * 1e9 / (double)(reads ? reads : 1));
    printf("gaps > %g us      %llu; largest %.3f us; time taken away %.6f %% of the run\n", thr_us, (unsigned long long)ngaps, (double)maxgap * us,
           100.0 * (double)lost / (double)(prev - start));
    printf("gaps by size     ");
    for (int e = 0; e < NEDGE; e++) {
        if (e + 1 < NEDGE)
            printf(" %g-%gus:%llu", edges_us[e], edges_us[e + 1], (unsigned long long)count[e]);
        else
            printf(" >%gus:%llu", edges_us[e], (unsigned long long)count[e]);
    }
    printf("\n");
    printf("gaps > 100 us    %llu; when (s from start) and how long, first 20:", (unsigned long long)nbig);
    for (uint64_t i = 0; i < nbig && i < MAXBIG && i < 20; i++)
        printf(" %.2f(%.0fus)", (double)big_at[i] / hz, (double)big_len[i] * us);
    printf("\n");
    return 0;
}
