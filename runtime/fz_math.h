/* fz_math.h - elementary functions with bit-reproducible results.
 *
 * Used when the program is built with FZ_MATH_PORTABLE (fusec --math
 * portable). Every function here is a fixed sequence of IEEE-754 double
 * additions, multiplications and divisions (plus sqrt, which IEEE defines
 * exactly), so the result is the same bit pattern on every conforming
 * target as long as the compiler does not contract a*b+c into a fused
 * operation (-ffp-contract=off, which fusec always passes) and the rounding
 * mode is the default. tools/fz_math.py is a line-by-line transliteration
 * and the test suite compares the two bit for bit. Measured exceptions
 * (docs/VERIFICATION.md chapter 12): the sign of a NaN result can differ
 * between x86-64 and AArch64, and with flush-to-zero on (the default of the
 * generated program) a pow result at the edge of the subnormal range can
 * differ between them; with --no-ftz they agree.
 *
 * These are not correctly rounded functions. Largest error measured against
 * mpmath on 10^6 inputs each: exp 0.94, expm1 1.64, log 1.95, log10 4.39,
 * sin 2.15, cos 2.28, tan 3.46, sinh 2.12, cosh 1.34, tanh 2.30 units in the
 * last place; pow is much worse (up to about 1600 for large exponents).
 * For |x| above about 1.6e6, sin/cos/tan can return values outside [-1, 1],
 * inf or NaN. sinh/cosh overflow early (inf for 709.78 < |x| <= 710.48).
 */
#ifndef FZ_MATH_H
#define FZ_MATH_H

#include <stdint.h>

#define FZM_INF __builtin_inf()
#define FZM_NAN __builtin_nan("")
#define FZM_LN2_HI 0x1.62e42fee00000p-1
#define FZM_LN2_LO 0x1.a39ef35793c76p-33
#define FZM_INV_LN2 0x1.71547652b82fep+0
#define FZM_INV_LN10 0x1.bcb7b1526e50ep-2
#define FZM_SQRT2 0x1.6a09e667f3bcdp+0
#define FZM_PIO2_1 0x1.921fb54400000p+0
#define FZM_PIO2_2 0x1.0b4611a600000p-34
#define FZM_PIO2_3 0x1.3198a2e037073p-69
#define FZM_INV_PIO2 0x1.45f306dc9c883p-1
#define FZM_TWO_PI 0x1.921fb54442d18p+2

/* 2^k for -1022 <= k <= 1023 */
static inline double fzm_p2(int k)
{
    union {
        uint64_t u;
        double d;
    } v;
    v.u = (uint64_t)(k + 1023) << 52;
    return v.d;
}

/* x * 2^k using multiplications by exact powers of two only */
static inline double fzm_scalb(double x, int k)
{
    if (k > 1023) {
        x *= fzm_p2(1023);
        k -= 1023;
        if (k > 1023)
            k = 1023;
    } else if (k < -1022) {
        x *= fzm_p2(-1022);
        k += 1022;
        if (k < -1022)
            k = -1022;
    }
    return x * fzm_p2(k);
}

static inline double fz_m_exp(double x)
{
    if (x != x)
        return x;
    if (x > 709.782712893384)
        return FZM_INF;
    if (x < -745.1332191019412)
        return 0.0;
    const double kf = __builtin_floor(x * FZM_INV_LN2 + 0.5);
    const double r = (x - kf * FZM_LN2_HI) - kf * FZM_LN2_LO;
    double p = 1.0 / 6227020800.0;
    p = p * r + 1.0 / 479001600.0;
    p = p * r + 1.0 / 39916800.0;
    p = p * r + 1.0 / 3628800.0;
    p = p * r + 1.0 / 362880.0;
    p = p * r + 1.0 / 40320.0;
    p = p * r + 1.0 / 5040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 1.0 / 2.0;
    return fzm_scalb(1.0 + (r + r * r * p), (int)kf);
}

static inline double fz_m_expm1(double x)
{
    if (x != x || x == 0.0)
        return x;
    if (x > -0.5 && x < 0.5) {
        double p = 1.0 / 355687428096000.0;
        p = p * x + 1.0 / 20922789888000.0;
        p = p * x + 1.0 / 1307674368000.0;
        p = p * x + 1.0 / 87178291200.0;
        p = p * x + 1.0 / 6227020800.0;
        p = p * x + 1.0 / 479001600.0;
        p = p * x + 1.0 / 39916800.0;
        p = p * x + 1.0 / 3628800.0;
        p = p * x + 1.0 / 362880.0;
        p = p * x + 1.0 / 40320.0;
        p = p * x + 1.0 / 5040.0;
        p = p * x + 1.0 / 720.0;
        p = p * x + 1.0 / 120.0;
        p = p * x + 1.0 / 24.0;
        p = p * x + 1.0 / 6.0;
        p = p * x + 1.0 / 2.0;
        return x + x * x * p;
    }
    return fz_m_exp(x) - 1.0;
}

static inline double fz_m_log(double x)
{
    if (x != x)
        return x;
    if (x < 0.0)
        return FZM_NAN;
    if (x == 0.0)
        return -FZM_INF;
    if (x == FZM_INF)
        return x;
    union {
        double d;
        uint64_t u;
    } v;
    int e = 0;
    v.d = x;
    if ((v.u >> 52) == 0) { /* subnormal: scale by 2^54 */
        v.d = x * 18014398509481984.0;
        e = -54;
    }
    e += (int)((v.u >> 52) & 0x7ff) - 1023;
    v.u = (v.u & 0x000fffffffffffffull) | 0x3ff0000000000000ull;
    double m = v.d; /* [1, 2) */
    if (m > FZM_SQRT2) {
        m *= 0.5;
        e += 1;
    }
    const double s = (m - 1.0) / (m + 1.0), z = s * s;
    double p = 1.0 / 23.0;
    p = p * z + 1.0 / 21.0;
    p = p * z + 1.0 / 19.0;
    p = p * z + 1.0 / 17.0;
    p = p * z + 1.0 / 15.0;
    p = p * z + 1.0 / 13.0;
    p = p * z + 1.0 / 11.0;
    p = p * z + 1.0 / 9.0;
    p = p * z + 1.0 / 7.0;
    p = p * z + 1.0 / 5.0;
    p = p * z + 1.0 / 3.0;
    const double lm = 2.0 * s + 2.0 * s * z * p;
    const double ef = (double)e;
    return ef * FZM_LN2_HI + (lm + ef * FZM_LN2_LO);
}

static inline double fz_m_log10(double x) { return fz_m_log(x) * FZM_INV_LN10; }

/* r = x - n * pi/2 with |r| <= pi/4 (about); returns n mod 4 */
static inline int fzm_rem_pio2(double x, double *r)
{
    if (x > 1.6e6 || x < -1.6e6) /* outside the range where the reduction below is accurate */
        x = x - FZM_TWO_PI * __builtin_floor(x / FZM_TWO_PI);
    const double nf = __builtin_floor(x * FZM_INV_PIO2 + 0.5);
    *r = ((x - nf * FZM_PIO2_1) - nf * FZM_PIO2_2) - nf * FZM_PIO2_3;
    return (int)(nf - 4.0 * __builtin_floor(nf * 0.25));
}

static inline double fzm_ksin(double r)
{
    const double z = r * r;
    double p = -1.0 / 355687428096000.0;
    p = p * z + 1.0 / 1307674368000.0;
    p = p * z - 1.0 / 6227020800.0;
    p = p * z + 1.0 / 39916800.0;
    p = p * z - 1.0 / 362880.0;
    p = p * z + 1.0 / 5040.0;
    p = p * z - 1.0 / 120.0;
    p = p * z + 1.0 / 6.0;
    return r - r * z * p;
}

static inline double fzm_kcos(double r)
{
    const double z = r * r;
    double p = 1.0 / 6402373705728000.0;
    p = p * z - 1.0 / 20922789888000.0;
    p = p * z + 1.0 / 87178291200.0;
    p = p * z - 1.0 / 479001600.0;
    p = p * z + 1.0 / 3628800.0;
    p = p * z - 1.0 / 40320.0;
    p = p * z + 1.0 / 720.0;
    p = p * z - 1.0 / 24.0;
    return 1.0 - (0.5 * z + z * z * p);
}

static inline double fz_m_sin(double x)
{
    double r;
    if (x == 0.0)
        return x; /* keep the sign of zero (C99 F.10.1.6) */
    if (x != x || x == FZM_INF || x == -FZM_INF)
        return FZM_NAN;
    switch (fzm_rem_pio2(x, &r)) {
    case 0: return fzm_ksin(r);
    case 1: return fzm_kcos(r);
    case 2: return -fzm_ksin(r);
    default: return -fzm_kcos(r);
    }
}

static inline double fz_m_cos(double x)
{
    double r;
    if (x != x || x == FZM_INF || x == -FZM_INF)
        return FZM_NAN;
    switch (fzm_rem_pio2(x, &r)) {
    case 0: return fzm_kcos(r);
    case 1: return -fzm_ksin(r);
    case 2: return -fzm_kcos(r);
    default: return fzm_ksin(r);
    }
}

static inline double fz_m_tan(double x) { return fz_m_sin(x) / fz_m_cos(x); }

static inline double fz_m_sinh(double x)
{
    if (x != x || x == 0.0)
        return x;
    const double a = x < 0 ? -x : x;
    double v;
    if (a < 22.0) {
        const double t = fz_m_expm1(a);
        v = 0.5 * (t + t / (t + 1.0));
    } else
        v = 0.5 * fz_m_exp(a);
    return x < 0 ? -v : v;
}

static inline double fz_m_cosh(double x)
{
    if (x != x)
        return x;
    const double a = x < 0 ? -x : x, e = fz_m_exp(a);
    return 0.5 * e + 0.5 / e;
}

static inline double fz_m_tanh(double x)
{
    if (x != x || x == 0.0)
        return x;
    const double a = x < 0 ? -x : x;
    double v;
    if (a < 20.0) {
        const double t = fz_m_expm1(2.0 * a);
        v = t / (t + 2.0);
    } else
        v = 1.0;
    return x < 0 ? -v : v;
}

/* pow: exact repeated multiplication for integer exponents up to 1024 in
 * magnitude, exp(y * log(x)) otherwise (the least accurate function here). */
static inline double fz_m_pow(double x, double y)
{
    if (y == 0.0)
        return 1.0;
    if (x == 1.0)
        return 1.0; /* C99 F.10.4.4: pow(+1, y) = 1 for any y, even NaN */
    if (y == FZM_INF || y == -FZM_INF) {
        if (x != x)
            return FZM_NAN;
        const double ax = x < 0 ? -x : x;
        if (ax == 1.0)
            return 1.0;
        return (ax < 1.0) == (y > 0) ? 0.0 : FZM_INF;
    }
    if (x != x || y != y)
        return FZM_NAN;
    if (y == __builtin_floor(y) && y >= -1024.0 && y <= 1024.0) {
        int n = (int)(y < 0 ? -y : y);
        double b = x, r = 1.0;
        while (n) {
            if (n & 1)
                r *= b;
            b *= b;
            n >>= 1;
        }
        return y < 0 ? 1.0 / r : r;
    }
    if (x < 0.0)
        return FZM_NAN;
    if (x == 0.0)
        return y > 0 ? 0.0 : FZM_INF;
    return fz_m_exp(y * fz_m_log(x));
}

#endif
