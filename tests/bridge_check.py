#!/usr/bin/env python3
"""The Qiskit bridge end to end: compiled classical side (library form), circuits run by Qiskit's
local simulator. Uses examples/syndrome_feedback.fz (dynamic circuit, feedback across ticks) and
examples/vqe_spsa.fz (four sample statements per tick).

    bridge_check.py SYNDROME.so VQE.so        Needs: qiskit and qiskit-aer.
"""
import os, sys

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(root, 'tools'))
sys.path.insert(0, os.path.join(root, 'bridges'))
import fz_host, qiskit_sampler  # noqa: E402

m = fz_host.Model(sys.argv[1])
m.init(1)
sampler = qiskit_sampler.Sampler(m, seed=5, method='aer')
start = max(abs(m.buffer('err')[i] - m.buffer('comp')[i]) for i in range(3))
for k in range(120):
    m.tick(k, sampler)
res = max(abs(m.buffer('err')[i] - m.buffer('comp')[i]) for i in range(3))

v = fz_host.Model(sys.argv[2])
v.init(1)
vs = qiskit_sampler.Sampler(v, seed=5, method='aer')
for k in range(200):
    v.tick(k, vs)
energy = v.buffer('energy')[0]

ok = res < 0.12 and energy < -4.5
print(f'qiskit-aer as the quantum side of two compiled models: dynamic-circuit feedback learned (residual {start:.2f} -> {res:.3f} rad), '
      f'optimiser descended (energy {energy:.2f}); {sampler.calls + vs.calls} circuit executions')
sys.exit(0 if ok else 1)
