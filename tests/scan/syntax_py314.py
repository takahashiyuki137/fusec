"""Loops among Python 3.14 syntax: template strings and except clauses without parentheses. Not executed by the tests: needs Python 3.14 and a GPU."""
import time

import cupy as cp
import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

notes = []

# a value copied back and a fresh host array sent up, every step
x = cp.asarray(np.random.rand(1 << 16))
for k in range(50):
    y = cp.sin(x) * 2.0
    total = float(cp.abs(y).sum().get())  # EXPECT: T1
    notes.append(t"step {k}: {total:.3e} ({'large' if total > 1e3 else 'small'})")
    host = np.random.rand(1024)
    try:
        z = cp.asarray(host)  # EXPECT: T2
    except ValueError, MemoryError:
        continue
    x = x + cp.pad(z, (0, x.size - z.size))

# the same work with the data kept on the device, copied once after the loop: nothing to report
x = cp.asarray(np.random.rand(1 << 16))
hosts = cp.asarray(np.random.rand(50, 1024))
totals = cp.zeros(50)
for k in range(50):
    y = cp.sin(x) * 2.0
    totals[k] = cp.abs(y).sum()
    x = x + cp.pad(hosts[k], (0, x.size - 1024))
totals_host = cp.asnumpy(totals)
notes.append(t"""last total {
    totals_host[-1]  # copied once, after the loop
}""")

# device work timed without waiting for the device, then with a synchronisation
a = cp.random.rand(512, 512)
t2 = time.perf_counter()
u = cp.linalg.svd(a)  # EXPECT: M2
gpu_time = time.perf_counter() - t2
t3 = time.perf_counter()
u = cp.linalg.svd(a)
cp.cuda.Stream.null.synchronize()
gpu_synced = time.perf_counter() - t3

# one circuit run again and again, each run timed from submission to result: nothing to report
qc = QuantumCircuit(2, 2)
qc.h(0)
qc.cx(0, 1)
qc.measure([0, 1], [0, 1])
sim = AerSimulator()
samples = []
for rep in range(5):
    t0 = time.perf_counter()
    try:
        counts = sim.run(qc, shots=500).result().get_counts()
    except* RuntimeError, ValueError:
        counts = {}
    samples.append(time.perf_counter() - t0)
    notes.append(t"{rep}: {counts!r}")
print(len(notes), gpu_time, gpu_synced, samples)
