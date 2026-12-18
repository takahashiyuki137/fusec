#!/usr/bin/env python3
"""accuracy.py - accuracy of the portable math functions against an exact reference.

What is measured: for each function of runtime/fz_math.h, on the first N inputs of the input sequence
of tests/math/fzm_bits.c (its edge set, then pseudo-random inputs):
  - the largest error in units in the last place (ulp) against the exact value, and where it occurs;
  - the share of results that are not correctly rounded (not the double nearest to the exact value);
  - the same two numbers for the C library of this machine, on the same inputs;
  - the largest difference between the fz_math result and the C library result, in the same ulp
    (the quantity bounded in tests/math_test.c), and where it occurs (outside the known deviations);
  - results for special inputs (zeros, infinities, NaNs, and the special cases of pow) that differ
    from C99 Annex F, for both;
  - whether tools/fz_math.py returns the same bits as the C code on every one of these inputs.
sin, cos and tan are reported separately for |x| <= 1.6e6 and |x| > 1.6e6 (beyond that fz_math.h
documents a loss of accuracy); pow separately for integer exponents of magnitude up to 1024 (repeated
multiplication in fz_math.h) and for the other exponents (exp(y * log(x))), the latter in three bands
of t = |y * log2(x)| (below 16, below 128, from 128), because its error grows in proportion to t.
This is a sample, not an exhaustive check: it says nothing about inputs that are not in it.

How: fzm_bits.c is built with $CC (default cc) -O2 -ffp-contract=off -DFZM_LIBM and writes binary
records (x, y, fz_math result, C library result). The exact value is computed with mpmath at 128
bits and rounded to the nearest double (ties to even, with subnormals and overflow); where 128 bits
cannot decide that rounding, it is recomputed at 512 bits and more. Results that clearly overflow or
underflow (for example exp(x) for x > 710) are taken as infinity or zero without mpmath. The error of
a result r is |r - v| / ulp(v) for the exact value v, with ulp(v) = 2^(max(floor(log2|v|), -1022) - 52).

Limits (a result above its limit, or infinite or NaN where the exact value is finite, fails):
  - exp 4, expm1 4, log 4, log10 8, sin 4, cos 4, tan 8, sinh 8, cosh 4, tanh 8 ulp: the bounds of
    tests/math_test.c (there against the C library, here against the exact value);
  - pow with an integer exponent y, |y| <= 1024: fz_math.h multiplies repeatedly, and k = |y| - 1
    rounded products and, for y < 0, a rounded reciprocal give a relative error of at most about
    k * 2^-53, that is k * m / 2 ulp of an exact value m * 2^e (1 <= m < 2; less where it is
    subnormal). The limit is this bound plus 2 ulp, plus 6 ulp instead where y < 0 and the result
    is at least 2^1022 (|x|^-y is then subnormal before it is inverted), at most |y| + 6 ulp; the
    largest errors seen reach about 0.9 of the bound;
  - pow through exp(y * log(x)), whose error grows in proportion to |y * log(x)|, by the band of
    t = |y * log2(x)|: 64 ulp for t < 16, 400 ulp for t < 128 and 3200 ulp from 128, about twice the
    largest errors seen on the first 10^6 inputs (28.6, 191.7 and 1571.7 ulp);
  - only reported, not held to a limit: sin, cos and tan beyond |x| = 1.6e6.
Known deviations of fz_math.h, counted and shown but not failed:
  - sinh and cosh return infinity for 709.78 < |x| <= 710.47, where the exact results are finite
    (exp(|x|) overflows before it is halved);
  - pow(x, y) for an integer y, -1024 <= y < 0, returns 0 when |x|^-y overflows; the exact result is
    then a nonzero subnormal number of at most 2^-1024 (1 + 2^-40), and a zero result for a larger
    exact value is an error. A negative base with an integer exponent beyond 1024 in magnitude gives
    NaN;
  - special inputs that differ from C99 Annex F (the sign of some zero results, pow(1, +-inf),
    pow(-1, +-inf), pow(x, +-inf) for negative x, ...): listed, not counted.
The Python transliteration must agree bit for bit on every input.

Needs: python3, a C compiler and its C library (libm), and the Python module mpmath (it uses gmpy2
when that is installed).

    python3 tests/math/accuracy.py                 150000 inputs per function
    python3 tests/math/accuracy.py --n 1000000     10^6 inputs per function (the sample the limits of pow were set on)
    options: --n N --jobs J --funcs exp,sin,... --keep DIR

Exit status 0 when every result outside the known deviations is within the limits and the Python
transliteration agrees; 1 otherwise; 2 when the program cannot be built.
"""
import argparse
import array
import math
import multiprocessing
import os
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
RUNTIME = os.path.join(ROOT, 'runtime')
NAMES = ['exp', 'expm1', 'log', 'log10', 'sin', 'cos', 'tan', 'sinh', 'cosh', 'tanh', 'pow']
LIMIT = {'exp': 4, 'expm1': 4, 'log': 4, 'log10': 8, 'sin': 4, 'cos': 4, 'tan': 8, 'sinh': 8, 'cosh': 4, 'tanh': 8}
# pow through exp(y * log(x)), by the band of t = |y * log2(x)|: about twice the largest errors seen on the first 10^6
# inputs (28.6, 191.7 and 1571.7 ulp), so that a loss of accuracy shows; the integer exponents: see limit()
POW_LIMIT = {'exp<16': 64.0, 'exp<128': 400.0, 'exp>=128': 3200.0}
INF = math.inf
NAN = math.nan
PREC = 128
# pow with an integer y < 0: the largest exact result for which |x|^-y can overflow, 2^-1024, and 2^-40 more for the
# rounding of the products (their relative error is below 1024 * 2^-53 = 2^-43)
POW_UFL = math.ldexp(1.0 + 2.0 ** -40, -1024)

try:
    import mpmath
    from mpmath import mp, mpf
except ImportError:
    mpmath = None


# --------------------------------------------------------------- exact values

def is_int(v):
    return math.isfinite(v) and v == math.floor(v)


def is_odd(v):
    return is_int(v) and abs(v) < 2.0 ** 53 and int(v) % 2 == 1


def annex_f(f, x, y):
    """the result C99 Annex F prescribes for a special input, or None for an ordinary input"""
    if f == 'pow':
        if y == 0:
            return 1.0
        if x == 1.0:
            return 1.0
        if x != x or y != y:
            return NAN
        if x == 0:
            if y < 0:
                return math.copysign(INF, x) if is_odd(y) else INF
            return x if is_odd(y) else 0.0
        if y in (INF, -INF):
            if x == -1.0:
                return 1.0
            if abs(x) < 1:
                return INF if y < 0 else 0.0
            return 0.0 if y < 0 else INF
        if x == -INF:
            if y < 0:
                return -0.0 if is_odd(y) else 0.0
            return -INF if is_odd(y) else INF
        if x == INF:
            return 0.0 if y < 0 else INF
        if x < 0 and not is_int(y):
            return NAN
        return None
    if x != x:
        return NAN
    if f == 'exp':
        return 1.0 if x == 0 else INF if x == INF else 0.0 if x == -INF else None
    if f == 'expm1':
        return x if x == 0 else INF if x == INF else -1.0 if x == -INF else None
    if f in ('log', 'log10'):
        return -INF if x == 0 else NAN if x < 0 else 0.0 if x == 1.0 else INF if x == INF else None
    if f in ('sin', 'tan'):
        return NAN if x in (INF, -INF) else x if x == 0 else None
    if f == 'cos':
        return NAN if x in (INF, -INF) else 1.0 if x == 0 else None
    if f == 'sinh':
        return x if x == 0 or x in (INF, -INF) else None
    if f == 'cosh':
        return 1.0 if x == 0 else INF if x in (INF, -INF) else None
    if f == 'tanh':
        return x if x == 0 else 1.0 if x == INF else -1.0 if x == -INF else None
    return None


def cls_x(x):
    """the class of an input or a result, for grouping the special inputs"""
    if x != x:
        return 'NaN'
    if math.isinf(x):
        return '+inf' if x > 0 else '-inf'
    if x == 0:
        return '-0' if math.copysign(1.0, x) < 0 else '+0'
    if abs(x) == 1:
        return '%d' % x
    return ('|x|>1' if abs(x) > 1 else '0<|x|<1') if x > 0 else ('x<-1' if x < -1 else '-1<x<0')


def cls_y(y):
    if y != y or math.isinf(y) or y == 0:
        return cls_x(y) if y == y else 'NaN'
    sign = '>0' if y > 0 else '<0'
    if is_int(y):
        return '%s integer %s%s' % ('odd' if is_odd(y) else 'even', sign, ' beyond 1024' if abs(y) > 1024 else '')
    return 'non-integer %s' % sign


def cls_r(r):
    return cls_x(r) if r != r or math.isinf(r) or r == 0 else repr(r)


def obvious(f, x, y):
    """the correctly rounded result where it is plainly infinite, zero or +-1, without mpmath; else None"""
    if f == 'exp':
        return INF if x > 710 else 0.0 if x < -746 else None
    if f == 'expm1':
        return INF if x > 710 else -1.0 if x < -40 else None  # e^-40 < 2^-54: -1 + e^x rounds to -1
    if f in ('sinh', 'cosh'):
        return None if abs(x) <= 711 else (INF if f == 'cosh' or x > 0 else -INF)
    if f == 'tanh':
        return None if abs(x) <= 40 else math.copysign(1.0, x)  # 1 - tanh(40) < 2^-110
    if f == 'pow':
        t = y * math.log2(abs(x))
        if abs(t) <= 1200:
            return None
        v = INF if t > 0 else 0.0
        return -v if x < 0 and is_odd(y) else v
    return None


def exact(f, x, y):
    X = mpf(x)
    if f == 'pow':
        if x < 0:
            v = mp.power(-X, mpf(y))
            return -v if is_odd(y) else v
        return mp.power(X, mpf(y))
    return getattr(mp, f)(X)


def round_nearest(v, prec):
    """the double nearest to the mpf v (ties to even, subnormals, overflow), the exponent q of ulp(v),
    and whether v (good to about prec bits) decides the rounding"""
    sign, man, exp, bc = v._mpf_
    if man == 0:
        return 0.0, -1074, True
    e = exp + bc - 1
    q = max(e, -1022) - 52
    sh = q - exp
    decided = True
    if sh <= 0:
        m = man << -sh
    else:
        m = man >> sh
        rem = man - (m << sh)
        half = 1 << (sh - 1)
        decided = abs(rem - half) > (1 << max(bc + 8 - prec, 0))
        if rem > half or (rem == half and m & 1):
            m += 1
    qq = q
    if m >> 53:
        m >>= 1
        qq += 1
    r = INF if qq + 52 > 1023 else math.ldexp(m, qq)
    return (-r if sign else r), q, decided


def reference(f, x, y):
    """(nearest double, exact mpf or None, exponent of its ulp)"""
    ob = obvious(f, x, y)
    if ob is not None:
        return ob, None, None
    prec = PREC
    while True:
        mp.prec = prec
        v = exact(f, x, y)
        rn, q, decided = round_nearest(v, prec)
        if decided or prec >= 8192:
            mp.prec = PREC
            return rn, v, q
        prec *= 4


def scaled(d, e):
    """|d| * 2^e as a float, for an integer d"""
    d = abs(d)
    if d == 0:
        return 0.0
    bl = d.bit_length()
    if bl + e > 1020:
        return INF
    k = max(0, bl - 64)
    return math.ldexp(float(d >> k), e + k)


def diff_units(r, v, q):
    """|r - v| / 2^q for a finite double r and an mpf v"""
    sign, man, exp, bc = v._mpf_
    if r == 0:
        rm, re = 0, exp
    else:
        fm, fe = math.frexp(r)
        rm, re = int(fm * 9007199254740992.0), fe - 53
    vm = -man if sign else man
    lo = min(re, exp)
    return scaled((rm << (re - lo)) - (vm << (exp - lo)), lo - q)


def same(a, b):
    return (a != a and b != b) or struct.pack('<d', a) == struct.pack('<d', b)


# ------------------------------------------------------------------ the work

REGIONS = ('main', 'int', 'exp<16', 'exp<128', 'exp>=128', 'beyond')
UNCHECKED = ('beyond',)  # reported, not held to the limits (see the header)


def region(f, x, y):
    """sin/cos/tan: inside or beyond |x| = 1.6e6; pow: integer path, or exp(y*log(x)) by the size of |y*log2(x)|"""
    if f in ('sin', 'cos', 'tan'):
        return 'main' if abs(x) <= 1.6e6 else 'beyond'
    if f == 'pow':
        if is_int(y) and abs(y) <= 1024:
            return 'int'
        t = abs(y * math.log2(abs(x)))
        return 'exp<16' if t < 16 else 'exp<128' if t < 128 else 'exp>=128'
    return 'main'


def limit(f, reg, y, v, q):
    """the largest error in ulp accepted for one result with the exact value v (None where it was not needed) and ulp
    2^q, or None where no limit is held (see the header)"""
    if reg in UNCHECKED:
        return None
    if f != 'pow':
        return float(LIMIT[f])
    if reg != 'int':
        return POW_LIMIT[reg]
    # k = |y| - 1 rounded products and, for y < 0, a rounded reciprocal: a relative error of at most about k * 2^-53,
    # that is k * m / 2 ulp of the exact value v = m * 2^(q + 52) (1 <= m < 2; m < 1 where v is subnormal). 2 ulp more
    # for subnormal results; 6 instead where y < 0 and |v| >= 2^1022: |x|^-y is then subnormal before it is inverted,
    # and up to two of its roundings have a relative error of up to 2^-51 instead of 2^-53 (3 * m ulp more)
    k = abs(y) - 1 + (y < 0)
    m = 0.0 if v is None else float(mp.ldexp(abs(v), -(q + 52)))
    return k * m / 2 + (6.0 if y < 0 and m and q >= 970 else 2.0)


def new_stat():
    return {'n': 0, 'nr': 0, 'notcr': 0, 'notcr_r': 0, 'over1': 0, 'over_limit': 0, 'max': 0.0, 'where': None,
            'nonfinite': 0, 'nonfinite_ex': [], 'outside': 0, 'maxabs': 0.0, 'known': 0, 'known_ex': [],
            'ratio': 0.0, 'slope': 0.0, 'over_ex': [], 'dlib': 0.0, 'dlib_where': None}


def known_deviation(f, x, y, r, rn):
    """True for the documented deviations listed in the header (not counted against the limits)"""
    if f in ('sinh', 'cosh') and math.isinf(r) and not math.isinf(rn) and 709.78 < abs(x) <= 710.4759:
        return True
    # pow with an integer y < 0 is 1 / |x|^-y: 0 when |x|^-y overflows, that is only where the exact result is at most
    # 2^-1024 (and 2^-40 more, see POW_UFL), a nonzero subnormal number here; a zero result elsewhere is an error
    if f == 'pow' and is_int(y) and -1024 <= y < 0 and r == 0 and rn != 0 and abs(rn) <= POW_UFL:
        return True
    if f == 'pow' and x < 0 and is_int(y) and abs(y) > 1024 and r != r:
        return True
    return False


def work(task):
    exe, f, first, count, nedge = task
    sys.path.insert(0, os.path.join(ROOT, 'tools'))
    import fz_math as M
    twin = getattr(M, f)
    mp.prec = PREC
    data = subprocess.run([exe, 'dump', f, str(first), str(count)], capture_output=True, check=True).stdout
    vals = array.array('d')
    vals.frombytes(data)
    st = {}
    spec = {'n': 0, 'fz': 0, 'lm': 0, 'fz_ex': {}, 'lm_ex': {}}
    tw = {'n': 0, 'bad': 0, 'ex': []}
    for k in range(len(vals) // 4):
        x, y, rf, rl = vals[4 * k:4 * k + 4]
        idx = first + k
        rand = idx >= nedge
        tw['n'] += 1
        try:
            p = twin(x, y) if f == 'pow' else twin(x)
            ok = same(p, rf)
            why = 'Python %r' % p
        except Exception as e:
            ok, why = False, 'Python raised %s' % type(e).__name__
        if not ok:
            tw['bad'] += 1
            if len(tw['ex']) < 3:
                tw['ex'].append('x=%s y=%s: C %r, %s' % (x.hex(), y.hex(), rf, why))
        sp = annex_f(f, x, y)
        if sp is not None:
            spec['n'] += 1
            for key, r in (('fz', rf), ('lm', rl)):
                if not same(r, sp):
                    spec[key] += 1
                    group = '%s(%s%s): %s, Annex F %s' % (f, cls_x(x), ', ' + cls_y(y) if f == 'pow' else '', cls_r(r), cls_r(sp))
                    g = spec[key + '_ex'].setdefault(group, [0, '%s(%r%s) = %r' % (f, x, ', %r' % y if f == 'pow' else '', r)])
                    g[0] += 1
            continue
        reg = region(f, x, y)
        rn, v, q = reference(f, x, y)
        for impl, r in (('fz', rf), ('lm', rl)):
            s = st.setdefault((reg, impl), new_stat())
            s['n'] += 1
            s['nr'] += rand
            cr = same(r, rn)
            if not cr:
                s['notcr'] += 1
                s['notcr_r'] += rand
            if impl == 'fz' and not cr and known_deviation(f, x, y, r, rn):
                s['known'] += 1
                if len(s['known_ex']) < 3:
                    s['known_ex'].append((x, y, r, rn))
                continue
            if impl == 'fz' and v is not None and math.isfinite(rf) and math.isfinite(rl):
                d = diff_units(rf, mpf(rl), q)  # fz_math against the C library, in ulp of the exact value
                if d > s['dlib'] or s['dlib_where'] is None:
                    s['dlib'] = max(d, s['dlib'])
                    s['dlib_where'] = (x, y, rf, rl)
            if cr:
                err = 0.0 if v is None or math.isinf(r) else diff_units(r, v, q)
            elif r != r or (math.isinf(r) and not math.isinf(rn)) or v is None:
                s['nonfinite'] += 1
                if len(s['nonfinite_ex']) < 3:
                    s['nonfinite_ex'].append((x, y, r, rn))
                continue
            elif math.isinf(r):  # both infinite but of different sign
                err = INF
            else:
                err = diff_units(r, v, q)
            if reg == 'beyond':
                if abs(r) > 1 and f != 'tan':
                    s['outside'] += 1
                s['maxabs'] = max(s['maxabs'], diff_units(r, v, 0) if v is not None else 0.0)
            if err > 1:
                s['over1'] += 1
            lim = limit(f, reg, y, v, q)
            if lim is not None:
                s['ratio'] = max(s['ratio'], err / lim)
                if err > lim:
                    s['over_limit'] += 1
                    if len(s['over_ex']) < 3:
                        s['over_ex'].append((x, y, r, rn, err))
            if reg.startswith('exp') and math.isfinite(err):  # pow through exp(y*log(x)): error per unit of |y*ln(x)|
                s['slope'] = max(s['slope'], err / max(abs(y * math.log(abs(x))), 1.0))
            if err > s['max'] or s['where'] is None:
                s['max'] = max(err, s['max'])
                s['where'] = (x, y, r, rn) if err >= s['max'] else s['where']
    return f, st, spec, tw


def merge(a, b):
    for key in ('n', 'nr', 'notcr', 'notcr_r', 'over1', 'over_limit', 'nonfinite', 'outside', 'known'):
        a[key] += b[key]
    for key in ('nonfinite_ex', 'known_ex', 'over_ex'):
        a[key] = (a[key] + b[key])[:3]
    for key in ('maxabs', 'ratio', 'slope'):
        a[key] = max(a[key], b[key])
    if b['where'] is not None and (a['where'] is None or b['max'] > a['max']):
        a['max'], a['where'] = b['max'], b['where']
    if b['dlib_where'] is not None and (a['dlib_where'] is None or b['dlib'] > a['dlib']):
        a['dlib'], a['dlib_where'] = b['dlib'], b['dlib_where']


def fmt_in(f, x, y):
    return 'x=%s (%.17g)%s' % (x.hex(), x, ', y=%s (%.17g)' % (y.hex(), y) if f == 'pow' else '')


def pct(a, b):
    return '%.4f%%' % (100.0 * a / b) if b else '-'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--n', type=int, default=150000, help='inputs per function, edge set first (default 150000)')
    ap.add_argument('--jobs', type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument('--funcs', default=','.join(NAMES))
    ap.add_argument('--keep', metavar='DIR', help='build in DIR and keep it')
    a = ap.parse_args()
    if mpmath is None:
        print('accuracy: skip (needs the Python module mpmath)')
        return 0
    funcs = [f for f in a.funcs.split(',') if f]
    for f in funcs:
        if f not in NAMES:
            print('accuracy: unknown function %s' % f)
            return 2
    work_dir = a.keep or tempfile.mkdtemp(prefix='fzm_acc_')
    os.makedirs(work_dir, exist_ok=True)
    exe = os.path.join(work_dir, 'fzm_bits_libm')
    cc = os.environ.get('CC', 'cc')
    p = subprocess.run([cc, '-std=c11', '-O2', '-ffp-contract=off', '-fno-math-errno', '-DFZM_LIBM', '-I' + RUNTIME,
                        os.path.join(HERE, 'fzm_bits.c'), '-o', exe, '-lm'], capture_output=True, text=True)
    if p.returncode != 0:
        print('accuracy: FAILED (cannot build fzm_bits.c: %s)' % (p.stdout + p.stderr).strip()[:300])
        return 2
    edges = dict(l.split() for l in subprocess.run([exe, 'edges'], capture_output=True, text=True, check=True).stdout.splitlines())
    chunk = 10000
    tasks = [(exe, f, s, min(chunk, a.n - s), int(edges[f])) for f in funcs for s in range(0, a.n, chunk)]
    stats = {f: {} for f in funcs}
    specs = {f: {'n': 0, 'fz': 0, 'lm': 0, 'fz_ex': {}, 'lm_ex': {}} for f in funcs}
    twins = {f: {'n': 0, 'bad': 0, 'ex': []} for f in funcs}
    with multiprocessing.Pool(max(1, a.jobs)) as pool:
        # in the order of the inputs, whatever the order in which the chunks finish: the examples shown (the first input at
        # the maximum, the first three of each kind) are then the same in every run
        for f, st, spec, tw in pool.imap(work, tasks):
            for key, s in st.items():
                if key in stats[f]:
                    merge(stats[f][key], s)
                else:
                    stats[f][key] = s
            for k2 in ('n', 'fz', 'lm'):
                specs[f][k2] += spec[k2]
            for k2 in ('fz_ex', 'lm_ex'):
                for group, (cnt, ex) in spec[k2].items():
                    specs[f][k2].setdefault(group, [0, ex])[0] += cnt
            twins[f]['n'] += tw['n']
            twins[f]['bad'] += tw['bad']
            twins[f]['ex'] = (twins[f]['ex'] + tw['ex'])[:3]
    if not a.keep:
        shutil.rmtree(work_dir, ignore_errors=True)

    try:
        libc = os.confstr('CS_GNU_LIBC_VERSION')
    except (ValueError, OSError, AttributeError):
        libc = 'C library'
    print('reference: mpmath %s at %d bits (more where needed), nearest double, ties to even; C library: %s' % (
        mpmath.__version__, PREC, libc))
    print('inputs per function: %d (edge set first: the "random" columns count only the inputs after it)' % a.n)
    print()
    print('%-6s %-8s %8s | %-10s %7s %9s %9s %7s %8s | %-10s %9s %8s | %9s' % (
        'func', 'region', 'inputs', 'fz max ulp', 'of lim.', 'not CR', 'random', '>1 ulp', 'nonfin.', 'libm max', 'not CR', 'nonfin.',
        'fz-libm'))
    bad = 0
    lines = []
    for f in funcs:
        for reg in REGIONS:
            s = stats[f].get((reg, 'fz'))
            l = stats[f].get((reg, 'lm'))
            if s is None:
                continue
            mx = '%10.3f' % s['max'] if reg != 'beyond' else '%10s' % ('abs %.2g' % s['maxabs'])
            print('%-6s %-8s %8d | %s %7s %9s %9s %7d %8d | %10.3f %9s %8d | %9s' % (
                f, reg, s['n'], mx, '%.3f' % s['ratio'] if reg not in UNCHECKED else 'none', pct(s['notcr'], s['n']),
                pct(s['notcr_r'], s['nr']), s['over1'], s['nonfinite'], l['max'], pct(l['notcr'], l['n']), l['nonfinite'],
                '%.3f' % s['dlib'] if reg != 'beyond' else '-'))
            if reg not in UNCHECKED:
                bad += s['over_limit'] + s['nonfinite']
                if s['over_limit'] or s['nonfinite']:
                    lines.append('  OVER  %s %s: %d results above the limit, %d infinite or NaN where the exact value is finite' % (
                        f, reg, s['over_limit'], s['nonfinite']))
                    for x, y, r, rn, err in s['over_ex']:
                        lines.append('         %.3f ulp at %s: %r, nearest %r' % (err, fmt_in(f, x, y), r, rn))
                    for x, y, r, rn in s['nonfinite_ex']:
                        lines.append('         %s: %r, nearest %r' % (fmt_in(f, x, y), r, rn))
            if reg.startswith('exp'):
                lines.append('  %-6s %-8s fz_math   largest error per unit of |y*ln(x)|: %.3f ulp' % (f, reg, s['slope']))
            for impl, t in (('fz_math', s), ('C library', l)):
                if t['where'] is not None:
                    x, y, r, rn = t['where']
                    lines.append('  %-6s %-8s %-9s max %.3f ulp at %s: %r, nearest %r' % (f, reg, impl, t['max'], fmt_in(f, x, y), r, rn))
            if s['dlib_where'] is not None and reg != 'beyond':
                x, y, r, rl = s['dlib_where']
                lines.append('  %-6s %-8s fz-libm   max %.3f ulp at %s: fz_math %r, C library %r' % (f, reg, s['dlib'], fmt_in(f, x, y), r, rl))
            if reg == 'beyond':
                lines.append('  %-6s beyond 1.6e6 (documented as inaccurate): fz_math largest absolute error %.3g; %d results outside [-1, 1], '
                             '%d infinite or NaN, of %d' % (f, s['maxabs'], s['outside'], s['nonfinite'], s['n']))
                for x, y, r, rn in s['nonfinite_ex'][:2]:
                    lines.append('         e.g. %s(%r) = %r, nearest %r' % (f, x, r, rn))
            if s['known']:
                lines.append('  %-6s %-8s known deviation at %d inputs, e.g. %s' % (
                    f, reg, s['known'], '; '.join('%s: %r, nearest %r' % (fmt_in(f, x, y), r, rn) for x, y, r, rn in s['known_ex'][:2])))
    print()
    print('\n'.join(lines))
    print()
    print('special inputs (C99 Annex F):')
    for f in funcs:
        sp = specs[f]
        print('  %-6s %5d special inputs: fz_math differs at %d, the C library at %d' % (f, sp['n'], sp['fz'], sp['lm']))
        for impl, key in (('fz_math', 'fz_ex'), ('C library', 'lm_ex')):
            for group, (cnt, ex) in sorted(sp[key].items()):
                print('    %-9s %s (%d inputs, e.g. %s)' % (impl, group, cnt, ex))
    tw_bad = sum(twins[f]['bad'] for f in funcs)
    print()
    print('tools/fz_math.py: %d of %d results differ from the C code' % (tw_bad, sum(twins[f]['n'] for f in funcs)))
    for f in funcs:
        for e in twins[f]['ex']:
            print('  %s %s' % (f, e))
    print('"of lim." is the largest error as a share of its limit; "none": not held to a limit; "fz-libm": the largest '
          'difference between the two results, in ulp of the exact value.')
    print('This is a sample of %d inputs per function, not an exhaustive check.' % a.n)
    nspec = sum(specs[f]['fz'] for f in funcs)
    if bad or tw_bad:
        print('accuracy: FAILED (%d results beyond the limits outside the known deviations, %d differences of the Python version)' % (
            bad, tw_bad))
        return 1
    print('accuracy: OK (%d functions x %d inputs within the limits outside the known deviations; %d special inputs differ '
          'from C99 Annex F; Python version identical)' % (len(funcs), a.n, nspec))
    return 0


if __name__ == '__main__':
    sys.exit(main())
