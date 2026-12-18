#!/usr/bin/env python3
"""Acceptance checks on the traces of the three examples that have no neurons.

    examples_check.py vqe TRACE.csv | pll TRACE.csv | synd TRACE.csv
"""
import csv, math, sys

kind, path = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(path)))


def col(name, lo=0):
    return [float(r[name]) for r in rows[lo:]]


if kind == 'vqe':
    e = col('energy[0]', len(rows) - 200)
    mean = sum(e) / len(e)
    ok = mean < -4.75
    print(f'vqe_spsa: energy estimate over the last 200 ticks {mean:.3f} (start about -4.4, exact ground state -5.226); '
          + ('optimiser descended' if ok else 'optimiser did NOT descend'))
elif kind == 'pll':
    e = col('err2[0]', len(rows) // 2)
    rms = math.sqrt(sum(e) / len(e))
    span = float(rows[-1]['phi[7]']) - float(rows[0]['phi[7]'])
    ok = rms < 0.2 and span > 20
    print(f'phase_lock: rms tracking error {rms:.3f} rad while the phase moved by {span:.1f} rad; ' + ('locked' if ok else 'NOT locked'))
elif kind == 'synd':
    tail = rows[300:]
    res = [sum(abs(float(r[f'err[{i}]']) - float(r[f'comp[{i}]'])) for r in tail) / len(tail) for i in range(3)]
    first = [float(rows[0][f'err[{i}]']) - float(rows[0][f'comp[{i}]']) for i in range(3)]
    logical = sum(float(r['logical[0]']) for r in tail) / len(tail)
    ok = max(res) < 0.06 and logical < 0.004
    print(f'syndrome_feedback: residual over-rotation {max(abs(x) for x in first):.2f} rad -> {max(res):.3f} rad, '
          f'logical error rate {logical:.4f} (uncompensated, analytic: 0.0383); ' + ('compensation learned' if ok else 'NOT learned'))
else:
    sys.exit(2)
sys.exit(0 if ok else 1)
