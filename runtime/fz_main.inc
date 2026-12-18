/* fz_main.inc - run harness, included at the end of every generated program.
 *
 * Everything that may call the operating system happens before the loop:
 * argument parsing, affinity, scheduling class, memory locking, backend
 * initialisation, measuring the clock rate, warm-up. The loop itself reads a CPU
 * counter, calls fz_tick() and stores one integer per tick.
 *
 * --guard runs the loop in a child process under a seccomp filter that
 * kills the process on any system call other than exit. A run that finishes
 * under the guard has therefore made no system call in the hot loop.
 */
#include <errno.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#if defined(__linux__)
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#define FZ_HAVE_GUARD 1
#ifndef SECCOMP_RET_KILL_PROCESS
#define SECCOMP_RET_KILL_PROCESS SECCOMP_RET_KILL
#endif
#endif
#include "fz_shm.h"

typedef struct {
    int64_t ticks;
    uint64_t seed;
    int cpu, rtprio, emulate, guard, ftz, stress;
    double period_us;
    const char *trace, *serve, *stop, *record;
    const char *optk[16], *optv[16];
    int nopt;
} fz_opts_t;

typedef struct {
    int64_t ticks_done, period_misses;
    double clock_hz;
    uint64_t checksum, ports_checksum, t_begin, t_end;
    int affinity, rtprio, mlock, ftz, guard; /* 1 ok, 0 not requested, -1 failed */
    int err_affinity, err_rt, err_mlock, err_guard;
    int have_ru1;
    struct rusage ru0, ru1;
    char backend_note[200]; /* fz_backend_name() as seen by the process that ran the loop */
    char ports_note[420];   /* fz_ports_name(), likewise */
} fz_shared_t;

/* --record: per tick, the slots sent and the shots received by every sample statement */
static int fz_rec_nslots(void)
{
    int n = 0;
    for (int i = 0; i < FZ_NSAMPLE; i++)
        n += fz_samples[i].nslots;
    return n;
}

static int fz_rec_nwords(void)
{
    int n = 0;
    for (int i = 0; i < FZ_NSAMPLE; i++)
        n += fz_samples[i].nwords;
    return n;
}

static inline void fz_rec_copy(double *rs, uint64_t *rw)
{
    for (int i = 0; i < FZ_NSAMPLE; i++) {
        for (int j = 0; j < fz_samples[i].nslots; j++)
            *rs++ = fz_samples[i].slots[j];
        for (int j = 0; j < fz_samples[i].nwords; j++)
            *rw++ = fz_samples[i].words[j];
    }
}

static double fz_calibrate(void)
{
#ifdef FZ_CLOCK_MAY_SYSCALL
    return 1e9;
#else
    struct timespec a, b;
    double ns;
    clock_gettime(CLOCK_MONOTONIC, &a);
    const uint64_t t0 = fz_now();
    do {
        clock_gettime(CLOCK_MONOTONIC, &b);
        ns = (double)(b.tv_sec - a.tv_sec) * 1e9 + (double)(b.tv_nsec - a.tv_nsec);
    } while (ns < 50e6);
    return (double)(fz_now() - t0) / (ns * 1e-9);
#endif
}

/* Flush-to-zero / denormals-are-zero: subnormal operands cost tens to
 * hundreds of cycles each on common CPUs, and decaying state variables
 * produce them. Returns 1 if set, 0 if left alone, -1 if unsupported. */
static int fz_set_ftz(int on)
{
    if (!on)
        return 0;
#if defined(__x86_64__)
    __builtin_ia32_ldmxcsr(__builtin_ia32_stmxcsr() | 0x8040u);
    return 1;
#elif defined(__aarch64__)
    uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    fpcr |= 1ull << 24;
    __asm__ volatile("msr fpcr, %0" : : "r"(fpcr));
    return 1;
#else
    return -1;
#endif
}

static int fz_guard_install(void)
{
#ifdef FZ_HAVE_GUARD
    struct sock_filter filt[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, (uint32_t)offsetof(struct seccomp_data, nr)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_exit_group, 1, 0),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_exit, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
    };
    struct sock_fprog prog = {(unsigned short)(sizeof filt / sizeof filt[0]), filt};
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0)
        return errno ? errno : EPERM;
    if (prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog) != 0)
        return errno ? errno : EPERM;
    return 0;
#else
    return ENOSYS;
#endif
}

static int fz_apply_options(const fz_opts_t *o)
{
    for (int i = 0; i < o->nopt; i++)
        if (fz_backend_option(o->optk[i], o->optv[i]) != 0 && fz_ports_option(o->optk[i], o->optv[i]) != 0) {
            fprintf(stderr, "%s: neither the backend (%s) nor the ports (%s) accept option %s=%s\n", FZ_MODEL_NAME, fz_backend_name(),
                    fz_ports_name(), o->optk[i], o->optv[i]);
            return -1;
        }
    return 0;
}

static void fz_pin(const fz_opts_t *o, fz_shared_t *sh)
{
#if defined(__linux__)
    if (o->cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(o->cpu, &set);
        if (sched_setaffinity(0, sizeof set, &set) == 0)
            sh->affinity = 1;
        else
            sh->affinity = -1, sh->err_affinity = errno;
    }
    if (o->rtprio > 0) {
        struct sched_param sp;
        memset(&sp, 0, sizeof sp);
        sp.sched_priority = o->rtprio;
        if (sched_setscheduler(0, SCHED_FIFO, &sp) == 0)
            sh->rtprio = 1;
        else
            sh->rtprio = -1, sh->err_rt = errno;
    }
#else
    if (o->cpu >= 0)
        sh->affinity = -1, sh->err_affinity = ENOSYS;
    if (o->rtprio > 0)
        sh->rtprio = -1, sh->err_rt = ENOSYS;
#endif
}

static int fz_run(const fz_opts_t *o, fz_shared_t *sh, uint64_t *dur, double *trace, double *rec_s, uint64_t *rec_w)
{
    const int rns = fz_rec_nslots(), rnw = fz_rec_nwords();
    fz_pin(o, sh);
    sh->ftz = fz_set_ftz(o->ftz);
    sh->clock_hz = fz_calibrate();
    if (fz_backend_abi_version != FZ_ABI_VERSION) {
        fprintf(stderr, "%s: the backend was built for interface version %d, this program for %d\n", FZ_MODEL_NAME, fz_backend_abi_version,
                FZ_ABI_VERSION);
        return 3;
    }
    if (fz_backend_init(fz_circuits, FZ_NCIRC, o->seed) != 0)
        return 3;
    if (fz_apply_options(o) != 0)
        return 3;
    fz_ports_reset(o->seed);
    fz_init(o->seed);
    fz_g_emu = o->emulate;
    fz_g_stress = o->stress;
    for (int i = 0; i < FZ_NSAMPLE; i++)
        fz_g_emu_ticks[i] = (uint64_t)(fz_emu_sec[i] * sh->clock_hz);

    /* warm-up: touch code and data once, then restore the initial state */
    const int64_t warm = o->ticks < 16 ? o->ticks : 16;
    for (int64_t k = 0; k < warm; k++)
        fz_tick(k);
    memset(dur, 0, (size_t)o->ticks * sizeof *dur);
    if (trace) {
        memset(trace, 0, (size_t)o->ticks * FZ_RECORD_LEN * sizeof *trace);
        fz_record(trace);
    }
    fz_init(o->seed);
    fz_backend_reset(o->seed);
    fz_ports_reset(o->seed);

    if (mlockall(MCL_CURRENT | MCL_FUTURE) == 0)
        sh->mlock = 1;
    else
        sh->mlock = -1, sh->err_mlock = errno;
    getrusage(RUSAGE_SELF, &sh->ru0);
    if (o->guard) {
        const int e = fz_guard_install();
        if (e) {
            sh->guard = -1, sh->err_guard = e;
            return 4;
        }
        sh->guard = 1;
    }

    /* ---- the hot loop: no system calls from here to the end of the loop ---- */
    const uint64_t period = (uint64_t)(o->period_us * 1e-6 * sh->clock_hz);
    uint64_t next = fz_now() + period;
    int64_t misses = 0;
    sh->t_begin = fz_now();
    for (int64_t k = 0; k < o->ticks; k++) {
        const uint64_t t0 = fz_now();
        fz_tick(k);
        dur[k] = fz_now() - t0;
        if (trace)
            fz_record(trace + (size_t)k * FZ_RECORD_LEN);
        if (rec_s)
            fz_rec_copy(rec_s + (size_t)k * (size_t)rns, rec_w + (size_t)k * (size_t)rnw);
        if (period) {
            const uint64_t now = fz_now();
            if (now > next) {
                misses++;
                next = now + period;
            } else {
                fz_spin_until(next);
                next += period;
            }
        }
    }
    sh->t_end = fz_now();
    /* ---- end of the hot loop ---- */

    sh->period_misses = misses;
    {
        const char *nm = fz_backend_name();
        size_t i = 0;
        for (; nm[i] && i + 1 < sizeof sh->backend_note; i++)
            sh->backend_note[i] = nm[i];
        sh->backend_note[i] = 0;
        const char *pn = fz_ports_name();
        size_t j = 0;
        for (; pn[j] && j + 1 < sizeof sh->ports_note; j++)
            sh->ports_note[j] = pn[j];
        sh->ports_note[j] = 0;
    }
    sh->checksum = fz_checksum();
    sh->ports_checksum = fz_ports_checksum();
    sh->ticks_done = o->ticks;
    if (!o->guard) {
        getrusage(RUSAGE_SELF, &sh->ru1);
        sh->have_ru1 = 1;
    }
    return 0;
}

static int fz_cmp_u64(const void *a, const void *b)
{
    const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static const char *fz_flag(int v, int err, const char *ok)
{
    static char buf[4][96];
    static int n;
    char *b = buf[n++ & 3];
    if (v > 0)
        snprintf(b, 96, "%s", ok);
    else if (v == 0)
        snprintf(b, 96, "not requested");
    else
        snprintf(b, 96, "FAILED (%s)", err ? strerror(err) : "unsupported here");
    return b;
}

static int fz_report(const fz_opts_t *o, const fz_shared_t *sh, const uint64_t *dur, uint64_t *s, const double *trace, const double *rec_s,
                     const uint64_t *rec_w, int status, int by_guard)
{
    printf("model            %s\n", FZ_MODEL_NAME);
    printf("backend          %s\n", sh->backend_note[0] ? sh->backend_note : fz_backend_name());
    printf("ports            %s\n", sh->ports_note[0] ? sh->ports_note : fz_ports_name());
    printf("math             %s\n", FZ_MATH_NAME);
    printf("setup            cpu pin: %s; SCHED_FIFO: %s; mlockall: %s; flush-to-zero: %s\n",
           fz_flag(sh->affinity, sh->err_affinity, "ok"), fz_flag(sh->rtprio, sh->err_rt, "ok"), fz_flag(sh->mlock, sh->err_mlock, "ok"),
           sh->ftz > 0 ? "on" : sh->ftz == 0 ? "off" : "unsupported on this CPU");
    if (by_guard) {
        printf("hot loop         FAILED: the process was killed by the guard: a system call was made inside the loop\n");
        return 5;
    }
    if (status == 4) {
        printf("hot loop         guard could not be installed (%s); nothing was run\n", strerror(sh->err_guard));
        return 4;
    }
    if (status != 0 || sh->ticks_done != o->ticks) {
        printf("run              FAILED (status %d)\n", status);
        return status ? status : 1;
    }
    const int64_t n = o->ticks;
    const double us = 1e6 / sh->clock_hz;
    memcpy(s, dur, (size_t)n * sizeof *s); /* s: scratch inside the result mapping, so reporting allocates nothing */
    qsort(s, (size_t)n, sizeof *s, fz_cmp_u64);
    double mean = 0;
    for (int64_t i = 0; i < n; i++)
        mean += (double)dur[i];
    mean = n ? mean / (double)n : 0;
#define FZ_Q(q) ((double)s[(size_t)((double)(n - 1) * (q))] * us)
    printf("ticks            %lld (dt %g s, seed %llu)\n", (long long)n, FZ_DT, (unsigned long long)o->seed);
    printf("clock            %s, %.3f MHz\n", FZ_CLOCK_NAME, sh->clock_hz * 1e-6);
    if (n > 0)
        printf("tick time [us]   min %.3f  p50 %.3f  p99 %.3f  p99.9 %.3f  max %.3f  mean %.3f\n", FZ_Q(0.0), FZ_Q(0.5), FZ_Q(0.99),
               FZ_Q(0.999), FZ_Q(1.0), mean * us);
    if (o->stress && n > 0)
        printf("stress mode      all neurons spike every tick (results are not a simulation). Host work: static bound %d abstract\n"
               "                 operations; measured p99.9 gives %.3f ns per operation (the model file assumes %.3f ns)\n",
               FZ_STATIC_OPS, FZ_Q(0.999) * 1e3 / (FZ_STATIC_OPS > 0 ? FZ_STATIC_OPS : 1), FZ_OP_COST_SEC * 1e9);
    printf("modelled tick    %.3f us from the latency model%s\n", FZ_MODEL_LATENCY_SEC * 1e6,
           o->emulate ? " (remote part emulated by busy waiting: included in the tick time above)"
                      : " (remote part NOT included in the tick time above; use --emulate)");
    if (FZ_BUDGET_SEC > 0) {
        int64_t over = 0;
        for (int64_t i = 0; i < n; i++)
            over += (double)dur[i] * us > FZ_BUDGET_SEC * 1e6;
        printf("budget           %.3f us: %lld of %lld ticks over budget\n", FZ_BUDGET_SEC * 1e6, (long long)over, (long long)n);
    }
    if (o->period_us > 0)
        printf("period           %.3f us: %lld late tick%s\n", o->period_us, (long long)sh->period_misses, sh->period_misses == 1 ? "" : "s");
    printf("hot loop         %s\n", sh->guard > 0 ? "no system call was made (the loop ran to completion under the seccomp guard)"
                                                  : "system calls not checked (run with --guard)");
    if (sh->have_ru1)
        printf("interference     %s: minor faults %ld, major faults %ld, involuntary switches %ld, voluntary switches %ld\n",
               sh->guard > 0 ? "loop and process exit" : "during the loop", sh->ru1.ru_minflt - sh->ru0.ru_minflt, sh->ru1.ru_majflt - sh->ru0.ru_majflt, sh->ru1.ru_nivcsw - sh->ru0.ru_nivcsw,
               sh->ru1.ru_nvcsw - sh->ru0.ru_nvcsw);
    printf("state checksum   %016llx\n", (unsigned long long)sh->checksum);
    if (FZ_NPORT > 0)
        printf("ports checksum   %016llx\n", (unsigned long long)sh->ports_checksum);

    if (o->trace) {
        FILE *f = fopen(o->trace, "w");
        if (!f) {
            fprintf(stderr, "%s: cannot write '%s'\n", FZ_MODEL_NAME, o->trace);
            return 1;
        }
        fputs("tick", f);
        for (int r = 0; r < FZ_NRECORD; r++)
            for (int i = 0; i < fz_rec_len[r]; i++)
                fprintf(f, ",%s[%d]", fz_rec_name[r], i);
        fputc('\n', f);
        for (int64_t k = 0; k < n; k++) {
            fprintf(f, "%lld", (long long)k);
            for (int i = 0; i < FZ_RECORD_LEN; i++)
                fprintf(f, ",%.17g", trace[(size_t)k * FZ_RECORD_LEN + (size_t)i]);
            fputc('\n', f);
        }
        if (fclose(f) != 0)
            return 1;
        printf("trace            %s (%d columns)\n", o->trace, FZ_RECORD_LEN);
    }
    if (o->record) {
        /* fzrec 1: text, one S line (slots sent, as C99 hex floats) and one B line (shots received, as
         * bit strings c[nc-1] ... c[0]) per tick and sample statement, in collection order */
        FILE *f = fopen(o->record, "w");
        if (!f) {
            fprintf(stderr, "%s: cannot write '%s'\n", FZ_MODEL_NAME, o->record);
            return 1;
        }
        const int rns = fz_rec_nslots(), rnw = fz_rec_nwords();
        fprintf(f, "fzrec 1\nmodel %s\nticks %lld\nseed %llu\nsamples %d\n", FZ_MODEL_NAME, (long long)n, (unsigned long long)o->seed, FZ_NSAMPLE);
        for (int i = 0; i < FZ_NSAMPLE; i++)
            fprintf(f, "sample %d circuit %d shots %d nc %u nslots %d\n", i, fz_samples[i].circ, fz_samples[i].shots,
                    fz_circuits[fz_samples[i].circ].nc, fz_samples[i].nslots);
        for (int64_t k = 0; k < n; k++)
            for (int oi = 0; oi < FZ_NSAMPLE; oi++) {
                const int id = fz_collect_order[oi];
                size_t so = 0, wo = 0;
                for (int i = 0; i < id; i++)
                    so += (size_t)fz_samples[i].nslots, wo += (size_t)fz_samples[i].nwords;
                const fz_circuit_t *c = &fz_circuits[fz_samples[id].circ];
                const uint32_t W = (c->nc + 63) / 64;
                fprintf(f, "S %lld %d", (long long)k, id);
                for (int j = 0; j < fz_samples[id].nslots; j++)
                    fprintf(f, " %a", rec_s[(size_t)k * (size_t)rns + so + (size_t)j]);
                fprintf(f, "\nB %lld %d", (long long)k, id);
                for (int sh_i = 0; sh_i < fz_samples[id].shots; sh_i++) {
                    fputc(' ', f);
                    for (uint32_t b = c->nc; b-- > 0;)
                        fputc('0' + (int)((rec_w[(size_t)k * (size_t)rnw + wo + (size_t)sh_i * W + (b >> 6)] >> (b & 63)) & 1), f);
                }
                fputc('\n', f);
            }
        fprintf(f, "checksum %016llx\n", (unsigned long long)sh->checksum);
        if (fclose(f) != 0)
            return 1;
        printf("record           %s (%d sample statement(s) per tick)\n", o->record, FZ_NSAMPLE);
    }
    return 0;
}

/* ---- server mode: stand-in for a remote quantum site (see fz_shm.h) ---- */
static volatile sig_atomic_t fz_stop_flag;
static void fz_on_signal(int s)
{
    (void)s;
    fz_stop_flag = 1;
}

static int fz_serve(const fz_opts_t *o)
{
    fz_shared_t dummy;
    memset(&dummy, 0, sizeof dummy);
    if (FZ_NCIRC > FZ_SHM_MAX_CIRC) {
        fprintf(stderr, "%s: --serve supports at most %d circuits\n", FZ_MODEL_NAME, FZ_SHM_MAX_CIRC);
        return 1;
    }
    fz_shm_t *shm = fz_shm_map(o->serve, 1);
    if (!shm) {
        fprintf(stderr, "%s: cannot create '%s': %s\n", FZ_MODEL_NAME, o->serve, strerror(errno));
        return 1;
    }
    memset(shm, 0, sizeof *shm);
    fz_pin(o, &dummy);
    if (fz_backend_init(fz_circuits, FZ_NCIRC, o->seed) != 0 || fz_apply_options(o) != 0)
        return 3;
    signal(SIGINT, fz_on_signal);
    signal(SIGTERM, fz_on_signal);
    shm->magic = FZ_SHM_MAGIC;
    atomic_store(&shm->server_ready, 1);
    fprintf(stderr, "%s: serving %d circuit(s) at %s with backend %s\n", FZ_MODEL_NAME, FZ_NCIRC, o->serve, fz_backend_name());
    unsigned long long served = 0;
    while (!fz_stop_flag && !atomic_load_explicit(&shm->quit, memory_order_relaxed)) {
        int any = 0;
        for (int c = 0; c < FZ_NCIRC; c++) {
            fz_mailbox_t *b = &shm->box[c];
            const uint64_t req = atomic_load_explicit(&b->req_seq, memory_order_acquire);
            if (req == atomic_load_explicit(&b->resp_seq, memory_order_relaxed))
                continue;
            any = 1;
            if (b->op == 1)
                fz_backend_reset(b->seed);
            else {
                fz_backend_submit(c, b->slots, b->shots);
                fz_backend_collect(c, b->words);
            }
            atomic_store_explicit(&b->resp_seq, req, memory_order_release);
            served++;
        }
        if (!any)
            fz_relax();
    }
    atomic_store(&shm->server_ready, 0);
    unlink(o->serve);
    fprintf(stderr, "%s: served %llu request(s)\n", FZ_MODEL_NAME, served);
    return 0;
}

static void fz_usage(void)
{
    printf("%s - generated by fusec; one tick = dt = %g s\n\n"
           "options:\n"
           "  --ticks N         number of ticks (default 1000)\n"
           "  --seed S          seed for the backend, the ports and rand() in init blocks (default 1)\n"
           "  --cpu C           pin to CPU C\n"
           "  --rt PRIO         request SCHED_FIFO with this priority (needs privilege)\n"
           "  --period-us P     start one tick every P microseconds, by busy waiting\n"
           "  --emulate         busy-wait for the modelled remote latency of each sample statement\n"
           "  --guard           kill the run if the loop makes any system call (Linux seccomp)\n"
           "  --stress          force every neuron to spike on every tick: measures the longest path\n"
           "  --trace FILE      write the recorded vectors as CSV after the run\n"
           "  --record FILE     write the slots sent and the shots received by every sample statement (fzrec text);\n"
           "                    a program built with --backend replay runs from such a file\n"
           "  --no-ftz          keep subnormal numbers (default: flush to zero)\n"
           "  --describe        print the circuits, sample statements and ports of this program and exit\n"
           "  --opt KEY=VALUE   backend or port option (sim: sample-mode=joint|marginal, readout-flip=, depol1=, depol2=;\n"
           "                    mps: chi=N; null: p=0.5; replay: file=PATH, check-slots=1; fanout ports: path=PATH)\n"
           "  --serve PATH      act as the remote site for a program built with --backend shm\n"
           "  --stop PATH       ask the server at PATH to exit\n",
           FZ_MODEL_NAME, FZ_DT);
}

int main(int argc, char **argv)
{
    fz_opts_t o;
    memset(&o, 0, sizeof o);
    o.ticks = 1000, o.seed = 1, o.cpu = -1, o.ftz = 1;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
#define FZ_ARG() (i + 1 < argc ? argv[++i] : (fprintf(stderr, "%s: option %s needs a value\n", FZ_MODEL_NAME, a), exit(1), ""))
        if (!strcmp(a, "--describe")) { /* the interface of this program, in the notation of the record file */
            printf("model %s\ndt %.17g\nabi %d\n", FZ_MODEL_NAME, FZ_DT, FZ_ABI_VERSION);
            for (int c = 0; c < FZ_NCIRC; c++)
                printf("circuit %d name %s nq %u nc %u nslots %u nops %u dynamic %u\n", c, fz_circuits[c].name, fz_circuits[c].nq,
                       fz_circuits[c].nc, fz_circuits[c].nslots, fz_circuits[c].nops, fz_circuits[c].flags & FZ_CIRC_DYNAMIC);
            for (int s = 0; s < FZ_NSAMPLE; s++)
                printf("sample %d circuit %d shots %d nc %u nslots %d\n", s, fz_samples[s].circ, fz_samples[s].shots,
                       fz_circuits[fz_samples[s].circ].nc, fz_samples[s].nslots);
            for (int q = 0; q < fz_port_count; q++)
                printf("port %d name %s direction %s format %s n %u\n", q, fz_port_table[q].name, fz_port_table[q].out ? "out" : "in",
                       fz_port_table[q].bits ? "bits" : "f64", fz_port_table[q].n);
            return 0;
        }
        if (!strcmp(a, "--help") || !strcmp(a, "-h")) {
            fz_usage();
            return 0;
        } else if (!strcmp(a, "--ticks"))
            o.ticks = strtoll(FZ_ARG(), 0, 10);
        else if (!strcmp(a, "--seed"))
            o.seed = strtoull(FZ_ARG(), 0, 10);
        else if (!strcmp(a, "--cpu"))
            o.cpu = atoi(FZ_ARG());
        else if (!strcmp(a, "--rt"))
            o.rtprio = atoi(FZ_ARG());
        else if (!strcmp(a, "--period-us"))
            o.period_us = atof(FZ_ARG());
        else if (!strcmp(a, "--emulate"))
            o.emulate = 1;
        else if (!strcmp(a, "--guard"))
            o.guard = 1;
        else if (!strcmp(a, "--stress"))
            o.stress = 1;
        else if (!strcmp(a, "--no-ftz"))
            o.ftz = 0;
        else if (!strcmp(a, "--trace"))
            o.trace = FZ_ARG();
        else if (!strcmp(a, "--record"))
            o.record = FZ_ARG();
        else if (!strcmp(a, "--serve"))
            o.serve = FZ_ARG();
        else if (!strcmp(a, "--stop"))
            o.stop = FZ_ARG();
        else if (!strcmp(a, "--opt")) {
            char *kv = FZ_ARG(), *eq = strchr(kv, '=');
            if (!eq || o.nopt >= 16) {
                fprintf(stderr, "%s: --opt expects KEY=VALUE\n", FZ_MODEL_NAME);
                return 1;
            }
            *eq = 0;
            o.optk[o.nopt] = kv, o.optv[o.nopt] = eq + 1, o.nopt++;
        } else {
            fprintf(stderr, "%s: unknown option %s (try --help)\n", FZ_MODEL_NAME, a);
            return 1;
        }
#undef FZ_ARG
    }
    if (o.stop) {
        fz_shm_t *shm = fz_shm_map(o.stop, 0);
        if (!shm || shm->magic != FZ_SHM_MAGIC) {
            fprintf(stderr, "%s: no server at '%s'\n", FZ_MODEL_NAME, o.stop);
            return 1;
        }
        atomic_store(&shm->quit, 1);
        return 0;
    }
    if (o.serve)
        return fz_serve(&o);
    if (o.ticks < 0 || o.ticks > 100000000) {
        fprintf(stderr, "%s: --ticks must be between 0 and 100000000\n", FZ_MODEL_NAME);
        return 1;
    }
    if (o.trace && FZ_RECORD_LEN == 0) {
        fprintf(stderr, "%s: --trace needs a 'record' statement in the model\n", FZ_MODEL_NAME);
        return 1;
    }
#ifdef FZ_CLOCK_MAY_SYSCALL
    if (o.guard) {
        fprintf(stderr, "%s: --guard needs a CPU counter clock, which this build does not have\n", FZ_MODEL_NAME);
        return 4;
    }
#endif
    const size_t nrec = o.trace ? (size_t)o.ticks * FZ_RECORD_LEN : 0;
    const size_t nrs = o.record ? (size_t)o.ticks * (size_t)fz_rec_nslots() : 0, nrw = o.record ? (size_t)o.ticks * (size_t)fz_rec_nwords() : 0;
    const size_t bytes = sizeof(fz_shared_t) + 2 * ((size_t)o.ticks + 1) * sizeof(uint64_t) + (nrec + 1) * sizeof(double) +
                         (nrs + 1) * sizeof(double) + (nrw + 1) * sizeof(uint64_t);
    fz_shared_t *sh = mmap(0, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (sh == MAP_FAILED) {
        fprintf(stderr, "%s: cannot allocate result buffers: %s\n", FZ_MODEL_NAME, strerror(errno));
        return 1;
    }
    uint64_t *dur = (uint64_t *)(sh + 1), *sorted = dur + o.ticks + 1;
    double *trace_mem = (double *)(sorted + o.ticks + 1), *trace = o.trace ? trace_mem : 0;
    double *rec_s_mem = trace_mem + nrec + 1, *rec_s = o.record ? rec_s_mem : 0;
    uint64_t *rec_w = o.record ? (uint64_t *)(rec_s_mem + nrs + 1) : 0;
    int status, by_guard = 0;
    if (o.guard) {
        fflush(0);
        const pid_t pid = fork();
        if (pid < 0) {
            fprintf(stderr, "%s: fork failed: %s\n", FZ_MODEL_NAME, strerror(errno));
            return 1;
        }
        if (pid == 0)
            _exit(fz_run(&o, sh, dur, trace, rec_s, rec_w));
        int st = 0;
        struct rusage ru;
        memset(&ru, 0, sizeof ru);
        if (wait4(pid, &st, 0, &ru) < 0) {
            fprintf(stderr, "%s: wait failed: %s\n", FZ_MODEL_NAME, strerror(errno));
            return 1;
        }
        if (WIFSIGNALED(st)) {
            status = 128 + WTERMSIG(st);
            by_guard = WTERMSIG(st) == SIGSYS;
        } else
            status = WEXITSTATUS(st);
        sh->ru1 = ru;
        sh->have_ru1 = 1;
    } else
        status = fz_run(&o, sh, dur, trace, rec_s, rec_w);
    return fz_report(&o, sh, dur, sorted, trace, rec_s, rec_w, status, by_guard);
}
