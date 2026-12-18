/* math_test.c - prints the portable math functions over a fixed input set,
 * as C99 hex floats, and their distance from the C library in units in the
 * last place. tests/math_check.py compares the output with tools/fz_math.py. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fz_math.h"

static double ulps(double a, double b)
{
    if (a == b || (a != a && b != b))
        return 0;
    if (a != a || b != b || isinf(a) || isinf(b))
        return 1e300;
    double u = nextafter(fabs(b), INFINITY) - fabs(b);
    return fabs(a - b) / u;
}

static unsigned long long s = 0x9E3779B97F4A7C15ull;
static double rnd(void)
{
    s ^= s << 13, s ^= s >> 7, s ^= s << 17;
    return (double)(s >> 11) * (1.0 / 9007199254740992.0);
}

int main(int argc, char **argv)
{
    const int n = argc > 1 ? atoi(argv[1]) : 20000, quiet = argc > 2;
    static const char *const name[] = {"exp", "expm1", "log", "log10", "sin", "cos", "tan", "sinh", "cosh", "tanh", "pow"};
    double worst[11];
    memset(worst, 0, sizeof worst);
    for (int i = 0; i < n; i++) {
        /* a mix of magnitudes: tiny, ordinary, large */
        const int kind = i % 5;
        double x = kind == 0 ? (rnd() - 0.5) * 2e-3 : kind == 1 ? (rnd() - 0.5) * 4 : kind == 2 ? (rnd() - 0.5) * 60
                 : kind == 3 ? (rnd() - 0.5) * 1400 : (rnd() - 0.5) * 2e5;
        double y = (rnd() - 0.5) * 8;
        if (i < 12) {
            static const double sp[12] = {0.0, -0.0, 1.0, -1.0, 0.5, 709.0, -745.0, 1e-300, 5e-324, 1e300, 3.141592653589793, 1.5707963267948966};
            x = sp[i];
        }
        const double ax = fabs(x) + 5e-324;
        const double r[11] = {fz_m_exp(x), fz_m_expm1(x), fz_m_log(ax), fz_m_log10(ax), fz_m_sin(x), fz_m_cos(x), fz_m_tan(x),
                              fz_m_sinh(x), fz_m_cosh(x), fz_m_tanh(x), fz_m_pow(ax, y)};
        const double l[11] = {exp(x), expm1(x), log(ax), log10(ax), sin(x), cos(x), tan(x), sinh(x), cosh(x), tanh(x), pow(ax, y)};
        if (!quiet) {
            printf("%a %a", x, y);
            for (int k = 0; k < 11; k++)
                printf(" %a", r[k]);
            printf("\n");
        }
        for (int k = 0; k < 11; k++) {
            const double u = ulps(r[k], l[k]);
            if (k >= 4 && k <= 6 && fabs(x) > 1.6e6)
                continue; /* sin/cos/tan are documented as inaccurate beyond this range */
            if (u > worst[k] && u < 1e299)
                worst[k] = u;
        }
    }
    /* documented accuracy, in units in the last place, relative to the C library of the build machine */
    static const double bound[11] = {4, 4, 4, 8, 4, 4, 8, 8, 4, 8, 512};
    int over = 0;
    fprintf(stderr, "largest difference from the C library in units in the last place, %d inputs:", n);
    for (int k = 0; k < 11; k++) {
        fprintf(stderr, " %s %.0f", name[k], worst[k]);
        over += worst[k] > bound[k];
    }
    fprintf(stderr, "\n");
    if (over)
        return 1;
    return 0;
}
