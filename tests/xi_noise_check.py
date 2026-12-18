#!/usr/bin/env python3
"""Check the statistics recorded by tests/xi_noise.fz. Usage: noise_check.py trace.csv"""
import csv, math, sys

rows = list(csv.DictReader(open(sys.argv[1])))[300:]
n_elem, n = 4000, len(rows)


def avg(k):
    return sum(float(r[k + '[0]']) for r in rows) / n


a, sigma = 0.1 / 2, 0.5
var_exact = sigma ** 2 / (1 - a / 2)
checks = [
    # name, value, expected, tolerance
    ('OU mean', avg('v1'), 0.0, 0.01),
    ('OU variance (exact value of the discrete scheme)', avg('v2'), var_exact, 0.004),
    ('OU lag-1 correlation', avg('vc') / avg('v2'), 1 - a, 0.002),
    ('rand mean', avg('u1'), 0.5, 6 * math.sqrt(1 / 12 / (n * n_elem))),
    ('rand mean square', avg('u2'), 1 / 3, 6 * math.sqrt(4 / 45 / (n * n_elem))),
    ('randn mean', avg('g1'), 0.0, 6 / math.sqrt(n * n_elem)),
    ('randn variance', avg('g2'), 1.0, 6 * math.sqrt(2 / (n * n_elem))),
    ('randn 4th moment', avg('g4'), 3.0, 6 * math.sqrt(96 / (n * n_elem))),
]
bad = 0
for name, got, want, tol in checks:
    ok = abs(got - want) <= tol
    bad += not ok
    print(f'  {"ok  " if ok else "FAIL"} {name}: {got:.6f} (expected {want:.6f} +- {tol:.6f})')
sys.exit(1 if bad else 0)
