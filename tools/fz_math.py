"""Line-by-line transliteration of runtime/fz_math.h.

Every function is the same sequence of IEEE-754 double operations as the C
version, so the two return the same bit patterns (the test suite checks
this). Used by tools/fzir_run.py when a model is built with --math portable.
"""
import math

INF = math.inf
NAN = math.nan
LN2_HI = float.fromhex('0x1.62e42fee00000p-1')
LN2_LO = float.fromhex('0x1.a39ef35793c76p-33')
INV_LN2 = float.fromhex('0x1.71547652b82fep+0')
INV_LN10 = float.fromhex('0x1.bcb7b1526e50ep-2')
SQRT2 = float.fromhex('0x1.6a09e667f3bcdp+0')
PIO2_1 = float.fromhex('0x1.921fb54400000p+0')
PIO2_2 = float.fromhex('0x1.0b4611a600000p-34')
PIO2_3 = float.fromhex('0x1.3198a2e037073p-69')
INV_PIO2 = float.fromhex('0x1.45f306dc9c883p-1')
TWO_PI = float.fromhex('0x1.921fb54442d18p+2')


def _floor(x):
    return float(math.floor(x))


def _p2(k):
    return math.ldexp(1.0, k)


def _scalb(x, k):
    if k > 1023:
        x *= _p2(1023)
        k -= 1023
        if k > 1023:
            k = 1023
    elif k < -1022:
        x *= _p2(-1022)
        k += 1022
        if k < -1022:
            k = -1022
    return x * _p2(k)


def exp(x):
    if x != x:
        return x
    if x > 709.782712893384:
        return INF
    if x < -745.1332191019412:
        return 0.0
    kf = _floor(x * INV_LN2 + 0.5)
    r = (x - kf * LN2_HI) - kf * LN2_LO
    p = 1.0 / 6227020800.0
    for d in (479001600.0, 39916800.0, 3628800.0, 362880.0, 40320.0, 5040.0, 720.0, 120.0, 24.0, 6.0, 2.0):
        p = p * r + 1.0 / d
    return _scalb(1.0 + (r + r * r * p), int(kf))


def expm1(x):
    if x != x or x == 0:
        return x
    if -0.5 < x < 0.5:
        p = 1.0 / 355687428096000.0
        for d in (20922789888000.0, 1307674368000.0, 87178291200.0, 6227020800.0, 479001600.0, 39916800.0, 3628800.0,
                  362880.0, 40320.0, 5040.0, 720.0, 120.0, 24.0, 6.0, 2.0):
            p = p * x + 1.0 / d
        return x + x * x * p
    return exp(x) - 1.0


def log(x):
    if x != x:
        return x
    if x < 0.0:
        return NAN
    if x == 0.0:
        return -INF
    if x == INF:
        return x
    mant, ex = math.frexp(x)  # x = mant * 2**ex, mant in [0.5, 1)
    m = mant * 2.0
    e = ex - 1
    if m > SQRT2:
        m *= 0.5
        e += 1
    s = (m - 1.0) / (m + 1.0)
    z = s * s
    p = 1.0 / 23.0
    for d in (21.0, 19.0, 17.0, 15.0, 13.0, 11.0, 9.0, 7.0, 5.0, 3.0):
        p = p * z + 1.0 / d
    lm = 2.0 * s + 2.0 * s * z * p
    ef = float(e)
    return ef * LN2_HI + (lm + ef * LN2_LO)


def log10(x):
    return log(x) * INV_LN10


def _rem_pio2(x):
    if x > 1.6e6 or x < -1.6e6:
        x = x - TWO_PI * _floor(x / TWO_PI)
    nf = _floor(x * INV_PIO2 + 0.5)
    r = ((x - nf * PIO2_1) - nf * PIO2_2) - nf * PIO2_3
    return int(nf - 4.0 * _floor(nf * 0.25)), r


def _ksin(r):
    z = r * r
    p = -1.0 / 355687428096000.0
    p = p * z + 1.0 / 1307674368000.0
    p = p * z - 1.0 / 6227020800.0
    p = p * z + 1.0 / 39916800.0
    p = p * z - 1.0 / 362880.0
    p = p * z + 1.0 / 5040.0
    p = p * z - 1.0 / 120.0
    p = p * z + 1.0 / 6.0
    return r - r * z * p


def _kcos(r):
    z = r * r
    p = 1.0 / 6402373705728000.0
    p = p * z - 1.0 / 20922789888000.0
    p = p * z + 1.0 / 87178291200.0
    p = p * z - 1.0 / 479001600.0
    p = p * z + 1.0 / 3628800.0
    p = p * z - 1.0 / 40320.0
    p = p * z + 1.0 / 720.0
    p = p * z - 1.0 / 24.0
    return 1.0 - (0.5 * z + z * z * p)


def sin(x):
    if x == 0:
        return x  # keep the sign of zero (C99 F.10.1.6)
    if x != x or x == INF or x == -INF:
        return NAN
    n, r = _rem_pio2(x)
    return (_ksin(r), _kcos(r), -_ksin(r), -_kcos(r))[n]


def cos(x):
    if x != x or x == INF or x == -INF:
        return NAN
    n, r = _rem_pio2(x)
    return (_kcos(r), -_ksin(r), -_kcos(r), _ksin(r))[n]


def _div(a, b):
    try:
        return a / b
    except ZeroDivisionError:
        if a != a or a == 0.0:
            return NAN
        return math.copysign(INF, a) * math.copysign(1.0, b)


def tan(x):
    return _div(sin(x), cos(x))


def sinh(x):
    if x != x or x == 0:
        return x
    a = -x if x < 0 else x
    if a < 22.0:
        t = expm1(a)
        v = 0.5 * (t + t / (t + 1.0))
    else:
        v = 0.5 * exp(a)
    return -v if x < 0 else v


def cosh(x):
    if x != x:
        return x
    a = -x if x < 0 else x
    e = exp(a)
    return 0.5 * e + _div(0.5, e)


def tanh(x):
    if x != x or x == 0:
        return x
    a = -x if x < 0 else x
    if a < 20.0:
        t = expm1(2.0 * a)
        v = t / (t + 2.0)
    else:
        v = 1.0
    return -v if x < 0 else v


def pow(x, y):
    if y == 0.0:
        return 1.0
    if x == 1.0:
        return 1.0  # C99 F.10.4.4: pow(+1, y) = 1 for any y, even NaN
    if y == INF or y == -INF:
        if x != x:
            return NAN
        ax = -x if x < 0 else x
        if ax == 1.0:
            return 1.0
        return 0.0 if (ax < 1.0) == (y > 0) else INF
    if x != x or y != y:
        return NAN
    if y not in (INF, -INF) and y == _floor(y) and -1024.0 <= y <= 1024.0:
        n = int(-y if y < 0 else y)
        b = x
        r = 1.0
        while n:
            if n & 1:
                r *= b
            b *= b
            n >>= 1
        return _div(1.0, r) if y < 0 else r
    if x < 0.0:
        return NAN
    if x == 0.0:
        return 0.0 if y > 0 else INF
    return exp(y * log(x))
