/* fz_rt.h - support code included by every generated program.
 * Everything here is static inline: the generated program is one
 * translation unit and the tick loop makes no indirect calls.
 *
 * Build switches:
 *   FZ_MATH_PORTABLE  use runtime/fz_math.h instead of the C library, so that
 *                     results are bit-identical across machines
 *   FZ_FREESTANDING   no C library at all (implies FZ_MATH_PORTABLE); used by
 *                     the wasm32 target
 */
#ifndef FZ_RT_H
#define FZ_RT_H

#include <stddef.h>
#include <stdint.h>

#include "fz_abi.h"

#ifdef FZ_FREESTANDING
#ifndef FZ_MATH_PORTABLE
#define FZ_MATH_PORTABLE 1
#endif
#else
#include <math.h>
#include <string.h>
#endif

#if defined(__GNUC__)
#define FZ_ALIGNED __attribute__((aligned(64)))
#define FZ_HOT __attribute__((hot))
#define FZ_UNUSED __attribute__((unused))
#else
#define FZ_ALIGNED
#define FZ_HOT
#define FZ_UNUSED
#endif

#define FZ_NEVER (INT64_MIN / 4)
#define FZ_INF __builtin_inf()
#define FZ_NAN __builtin_nan("")

/* ---- elementary functions: the C library, or the reproducible set ---- */
#ifdef FZ_MATH_PORTABLE
#include "fz_math.h"
#define FZ_MATH_NAME "portable (runtime/fz_math.h, bit-reproducible)"
#else
#define FZ_MATH_NAME "C library"
static inline double fz_m_exp(double x) { return exp(x); }
static inline double fz_m_expm1(double x) { return expm1(x); }
static inline double fz_m_log(double x) { return log(x); }
static inline double fz_m_log10(double x) { return log10(x); }
static inline double fz_m_log1p(double x) { return log1p(x); }
static inline double fz_m_sin(double x) { return sin(x); }
static inline double fz_m_cos(double x) { return cos(x); }
static inline double fz_m_tan(double x) { return tan(x); }
static inline double fz_m_asin(double x) { return asin(x); }
static inline double fz_m_acos(double x) { return acos(x); }
static inline double fz_m_atan(double x) { return atan(x); }
static inline double fz_m_atan2(double y, double x) { return atan2(y, x); }
static inline double fz_m_sinh(double x) { return sinh(x); }
static inline double fz_m_cosh(double x) { return cosh(x); }
static inline double fz_m_tanh(double x) { return tanh(x); }
static inline double fz_m_pow(double x, double y) { return pow(x, y); }
#endif

/* ---- arithmetic helpers used by generated expressions ---- */
static inline double fz_sq(double x) { return x * x; }
static inline double fz_sign(double x) { return (double)((x > 0) - (x < 0)); }
static inline double fz_clip(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }
static inline double fz_sigmoid(double x) { return 1.0 / (1.0 + fz_m_exp(-x)); }
static inline double fz_exprel(double x) { return __builtin_fabs(x) < 1e-16 ? 1.0 : fz_m_expm1(x) / x; }
static inline double fz_mod(double a, double b) { return a - b * __builtin_floor(a / b); }
/* min/max with a fixed answer for every input (NaN loses, like fmin/fmax) */
static inline double fz_fmin(double a, double b) { return a != a ? b : (b != b ? a : (a < b ? a : b)); }
static inline double fz_fmax(double a, double b) { return a != a ? b : (b != b ? a : (a > b ? a : b)); }

static inline uint64_t fz_mix64(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

/* ---- counter-based random numbers: pure functions of their arguments, so
 * the value of a draw does not depend on evaluation order, thread count or
 * execution target ---- */
static inline uint64_t fz_rand_bits(uint64_t seed, uint32_t tag, uint64_t idx)
{
    return fz_mix64(fz_mix64(seed) ^ fz_mix64(((uint64_t)tag << 40) ^ idx));
}

/* uniform in [0, 1): rand() in init code */
static inline double fz_rand01(uint64_t seed, uint32_t tag, uint64_t idx)
{
    return (double)(fz_rand_bits(seed, tag, idx) >> 11) * (1.0 / 9007199254740992.0);
}

static inline uint64_t fz_tick_seed(uint64_t seed, int64_t k) { return seed ^ fz_mix64(0x7469636b00000000ull + (uint64_t)k); }

/* uniform in [0, 1): rand() evaluated during a tick */
static inline double fz_rand01_t(uint64_t seed, uint32_t tag, int64_t k, uint64_t idx)
{
    return fz_rand01(fz_tick_seed(seed, k), tag, idx);
}

/* standard normal (Box-Muller on two independent counter streams) */
static inline double fz_randn(uint64_t seed, uint32_t tag, uint64_t idx)
{
    const double u1 = ((double)(fz_rand_bits(seed, tag, idx) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    const double u2 = (double)(fz_rand_bits(seed ^ 0x6e6f726d616c3231ull, tag, idx) >> 11) * (1.0 / 9007199254740992.0);
    return __builtin_sqrt(-2.0 * fz_m_log(u1)) * fz_m_cos(0x1.921fb54442d18p+2 * u2);
}

static inline double fz_randn_t(uint64_t seed, uint32_t tag, int64_t k, uint64_t idx)
{
    return fz_randn(fz_tick_seed(seed, k), tag, idx);
}

static inline uint64_t fz_fnv(uint64_t h, const void *p, size_t n)
{
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++)
        h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

/* ---- --stress: every neuron with a threshold spikes on every tick, so the
 * loop takes its longest path (all synaptic pathways run). The dynamics are
 * meaningless in this mode; it exists to measure the worst case. ---- */
static int __attribute__((unused)) fz_g_stress;
static uint64_t __attribute__((unused)) fz_g_seed;

#ifndef FZ_NO_CLOCK
/* ---- time base: a CPU counter, so reading the time is not a system call ---- */
#if defined(__x86_64__) || defined(__i386__)
static inline uint64_t fz_now(void) { return __builtin_ia32_rdtsc(); }
static inline void fz_relax(void) { __builtin_ia32_pause(); }
#define FZ_CLOCK_NAME "tsc"
#elif defined(__aarch64__)
static inline uint64_t fz_now(void)
{
    uint64_t v;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
}
static inline void fz_relax(void) { __asm__ volatile("yield"); }
#define FZ_CLOCK_NAME "cntvct_el0"
#else
#include <time.h>
static inline uint64_t fz_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
static inline void fz_relax(void) {}
#define FZ_CLOCK_NAME "clock_gettime"
#define FZ_CLOCK_MAY_SYSCALL 1
#endif

static inline void fz_spin_until(uint64_t t)
{
    while (fz_now() < t)
        fz_relax();
}

/* ---- optional emulation of the modelled remote latency (--emulate) ---- */
#ifndef FZ_NSAMPLE
#define FZ_NSAMPLE 0
#endif
static int __attribute__((unused)) fz_g_emu;
static uint64_t __attribute__((unused)) fz_g_emu_t0[FZ_NSAMPLE + 1], fz_g_emu_ticks[FZ_NSAMPLE + 1];
#define FZ_EMU_MARK(id)                 \
    do {                                \
        if (fz_g_emu)                   \
            fz_g_emu_t0[id] = fz_now(); \
    } while (0)
#define FZ_EMU_WAIT(id)                                              \
    do {                                                             \
        if (fz_g_emu)                                                \
            fz_spin_until(fz_g_emu_t0[id] + fz_g_emu_ticks[id]);     \
    } while (0)
#else
#define FZ_EMU_MARK(id) ((void)0)
#define FZ_EMU_WAIT(id) ((void)0)
#endif

#endif
