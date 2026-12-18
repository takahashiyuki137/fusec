#!/usr/bin/env python3
"""edge_tables.py - writes the value tables of the edge sets in tests/math/fzm_bits.c.

What it does: computes the constants that the edge sets of fzm_bits.c are built around, as bit
patterns, and prints the C block that sits between the two 'tables' marker lines of fzm_bits.c.
With --check it compares its output with that block instead (so the tables can be reproduced).
How: the thresholds (log of the largest double, of the smallest subnormal, and so on) are rounded
to the nearest double from 300-bit values. The doubles in (0, 1.6e6] closest to a multiple of pi/2
are found exactly: for every k up to 1.6e6/(pi/2), k*pi/2 is formed as an integer multiple of
pi/2 * 2^560 and rounded to the nearest double in integer arithmetic; the 48 closest in absolute
distance and the 48 largest in k/distance (the reduction error of fz_math.h grows with k) are kept.
Needs: python3 and the Python module mpmath. Size: 1018593 multiples of pi/2 (k = 1 to 1018593).

    python3 tests/math/edge_tables.py           print the block
    python3 tests/math/edge_tables.py --check   compare with tests/math/fzm_bits.c
"""
import math
import os
import struct
import sys

try:
    import mpmath
    from mpmath import mp, mpf
except ImportError:
    print('edge tables: skip (needs the Python module mpmath)')
    sys.exit(0)

BEGIN = '/* --- tables written by tests/math/edge_tables.py --- */'
END = '/* --- end of tables --- */'


def bits(v):
    return v if isinstance(v, int) else struct.unpack('<Q', struct.pack('<d', v))[0]


def nearest(v):
    with mp.workprec(53):
        return float(+v)  # rounded to 53 bits, nearest even; float() is then exact


def emit(name, vals, comment):
    out = ['/* %s */' % comment, 'static const uint64_t %s[] = {' % name]
    line = '   '
    for v in vals:
        s = ' 0x%016xull,' % bits(v)
        if len(line) + len(s) > 118:
            out.append(line)
            line = '   '
        line += s
    out += [line, '};']
    return out


def hard_cases():
    """the doubles in (0, 1.6e6] closest to a multiple of pi/2"""
    S = 560
    with mp.workprec(S + 40):
        pio2 = int(mpmath.floor(mp.pi / 2 * mpf(2) ** S))
    rows = []
    for k in range(1, int(1.6e6 / (math.pi / 2)) + 3):
        c = k * pio2
        e = c.bit_length() - 1 - S  # floor(log2(k*pi/2))
        sh = S + e - 52  # the unit in the last place is 2^(e-52)
        q, rem = divmod(c, 1 << sh)
        d = rem
        if 2 * rem >= (1 << sh):
            q += 1
            d = (1 << sh) - rem
        x = math.ldexp(q, e - 52)
        if x <= 1.6e6:
            rows.append((d / 2.0 ** S, k, x))
    rows.sort()
    by_k = sorted(rows, key=lambda t: -t[1] / t[0])
    return sorted({t[2] for t in rows[:48] + by_k[:48]})


def tables():
    mp.prec = 300
    dmax = mpf(2) ** 1024 * (1 - mpf(2) ** -53)
    ln_dmax = nearest(mp.log(dmax))
    ln_unf = nearest(mp.log(mpf(2) ** -1075))
    ln_minnorm = nearest(mp.log(mpf(2) ** -1022))
    ln_minsub = nearest(mp.log(mpf(2) ** -1074))
    asinh_dmax = nearest(mp.asinh(dmax))
    tanh_one = nearest(mp.atanh(1 - mpf(2) ** -54))
    ln_2m54 = nearest(mp.log(mpf(2) ** -54))
    log10_dmax = nearest(mp.log10(dmax))
    near1 = []
    for k in range(1, 54):
        if k <= 52:
            near1.append(1.0 + 2.0 ** -k)
        near1.append(1.0 - 2.0 ** -k)
    hard = hard_cases()
    out = [BEGIN]
    out += emit('t_common', [0x0, 0x1, 0x2, 0x000FFFFFFFFFFFFF, 0x0010000000000000, 0x0010000000000001, 0x7FEFFFFFFFFFFFFF,
                             0x7FEFFFFFFFFFFFFE, 1.0, 0.5, 2.0, 1.5, 3.0, 0.1, 0.3, 0.7, 0.9, 0.99, 1.01, 1.1, 10.0, 100.0, 1e-10,
                             1e10, 1e-300, 1e300, math.pi, math.pi / 2, math.pi / 4, 2 * math.pi, 0x7FF0000000000000,
                             0x7FF8000000000000, 0x7FF0000000000001, 0x7FF800000000DEAD],
                'special and ordinary values, used with both signs: zero, subnormals, the smallest normal, the largest finite, '
                'infinity, quiet, signalling and payload NaNs')
    out += emit('t_exp_thr', [ln_dmax, ln_unf, ln_minnorm, ln_minsub, 709.0, -709.0],
                'exp: overflow threshold, underflow threshold, start of subnormal results, smallest subnormal result')
    out += emit('t_expm1_thr', [0.5, -0.5], 'expm1: ends of the polynomial branch')
    out += emit('t_expm1_thr2', [ln_2m54, ln_dmax, ln_unf, ln_minnorm], 'expm1: where the result reaches -1; exp thresholds')
    out += emit('t_one', [1.0], 'log: 1')
    out += emit('t_near1', near1, 'log: 1 + 2^-k (k = 1..52) and 1 - 2^-k (k = 1..53)')
    out += emit('t_pow10', [nearest(mpf(10) ** k) for k in range(-30, 31)], 'log10: nearest doubles to 10^k, k = -30..30')
    out += emit('t_hard', hard, 'sin/cos/tan: the %d doubles in (0, 1.6e6] closest to a multiple of pi/2 '
                '(absolutely, and relative to the multiple)' % len(hard))
    out += emit('t_trig_thr', [1.6e6], 'sin/cos/tan: end of the accurate reduction')
    out += emit('t_hyp_thr', [22.0, 0.5, ln_dmax, asinh_dmax, 1.0, 709.0, 20.0],
                'sinh/cosh: branch at 22, expm1 branch, overflow of exp, overflow of sinh and cosh')
    out += emit('t_tanh_thr', [20.0, 0.25, tanh_one, 22.0, 0.5, 1.0, 0.125],
                'tanh: branch at 20, expm1(2a) branch, where tanh rounds to 1')
    out += emit('t_pow_gx', [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, math.inf, -math.inf, 0x7FF8000000000000, 0x1,
                             0x8000000000000001, 0x7FEFFFFFFFFFFFFF, 0xFFEFFFFFFFFFFFFF, 1.0000000000000002, 0.9999999999999999,
                             3.0, -3.0, 10.0, 0.1, 1e-300, 1e300, 0x000FFFFFFFFFFFFF, 0x0010000000000000, 1.5, -1.5, 0.75, 4.0, 2.5],
                'pow: bases of the special-value grid')
    out += emit('t_pow_gy', [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 3.0, -3.0, math.inf, -math.inf, 0x7FF8000000000000,
                             1023.0, -1023.0, 1024.0, -1024.0, 1025.0, -1025.0, 1024.0000000000002, 1023.9999999999999,
                             -1024.0000000000002, 2.0 ** 53, 2.0 ** 53 + 2, 2.0 ** 63, 1e300, -1e300, 4.5, -4.5, 0.1, 0x1,
                             0x8000000000000001, 1e-300, 1074.0, -1074.0, 1075.0, -1075.0, 1.0 / 3.0, 1e10, 7.0, -7.0],
                'pow: exponents of the special-value grid')
    out += emit('t_pow_nx', [2.0, 0.5, 10.0, 0.1, -1.5, -0.75, 1.0000001, 0.9999999, 1.001, -1.001, 3.0, 0.3],
                'pow: bases used with every integer exponent in [-1100, 1100]')
    out += emit('t_pow_yc', [1024.0, -1024.0, 1023.0, -1023.0, 0.5, 2.0, 1e15, log10_dmax],
                'pow: exponents whose neighbours are tried (end of the integer path, overflow)')
    out += emit('t_pow_yx', [2.0, 0.5, 1.0001, 0.9999, -2.0, 10.0, 1.5], 'pow: bases used with those exponents')
    out += emit('t_pow_xc', [1.0, 2.0, 0.5, 10.0], 'pow: bases whose neighbours are tried')
    out += emit('t_pow_xy', [0.5, -0.5, 1e5, -1e5, 1e15, 2.0 ** 53, 1e300, 1023.5, -1074.5, 3.0, -3.0],
                'pow: exponents used with those bases')
    out.append(END)
    return '\n'.join(out) + '\n'


def main():
    text = tables()
    if '--check' not in sys.argv[1:]:
        sys.stdout.write(text)
        return 0
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fzm_bits.c')).read()
    i, j = src.find(BEGIN), src.find(END)
    if i < 0 or j < 0:
        print('edge tables: FAILED (marker lines not found in fzm_bits.c)')
        return 1
    if src[i:j + len(END) + 1] != text:
        print('edge tables: FAILED (fzm_bits.c holds different tables; print them with: python3 tests/math/edge_tables.py)')
        return 1
    print('edge tables: OK (the %d tables in fzm_bits.c are reproduced)' % text.count('static const uint64_t'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
