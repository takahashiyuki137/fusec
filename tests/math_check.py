#!/usr/bin/env python3
"""Compare tests/math_test (C, runtime/fz_math.h) with tools/fz_math.py bit for bit."""
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
import fz_math as M

exe = sys.argv[1]
n = sys.argv[2] if len(sys.argv) > 2 else '20000'
out = subprocess.run([exe, n], capture_output=True, text=True, check=True)
names = ['exp', 'expm1', 'log', 'log10', 'sin', 'cos', 'tan', 'sinh', 'cosh', 'tanh', 'pow']
bad = 0
rows = 0
for line in out.stdout.splitlines():
    f = line.split()
    x, y = float.fromhex(f[0]), float.fromhex(f[1])
    ax = abs(x) + 5e-324
    want = [M.exp(x), M.expm1(x), M.log(ax), M.log10(ax), M.sin(x), M.cos(x), M.tan(x), M.sinh(x), M.cosh(x), M.tanh(x), M.pow(ax, y)]
    rows += 1
    for k in range(11):
        got = float.fromhex(f[2 + k])
        if got.hex() != want[k].hex() and not (got != got and want[k] != want[k]):
            bad += 1
            if bad <= 10:
                print(f"MISMATCH {names[k]}({x.hex()}, {y.hex()}): C {got.hex()} python {want[k].hex()}")
sys.stderr.write(out.stderr)
if bad or rows == 0:
    print(f"math check: FAILED ({bad} mismatches in {rows} rows)")
    sys.exit(1)
print(f"math check: OK ({rows} inputs x 11 functions: C and Python implementations agree bit for bit)")
