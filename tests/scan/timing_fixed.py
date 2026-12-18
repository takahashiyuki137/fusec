"""The same measurements taken so that the numbers mean what they say. Nothing to report."""
import time

import cupy as cp
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

qc = QuantumCircuit(3, 3)
qc.h(0)
qc.cx(0, 1)
qc.cx(1, 2)
qc.measure(range(3), range(3))
sim = AerSimulator()
tqc = qc.copy()

samples = []
for rep in range(20):
    t0 = time.perf_counter_ns()
    job = sim.run(tqc, shots=2000)
    result = job.result()
    samples.append(time.perf_counter_ns() - t0)
first, rest = samples[0], samples[1:]

x = cp.random.rand(4000, 4000)
gpu = []
for rep in range(5):
    t2 = time.perf_counter()
    y = cp.linalg.svd(x)
    cp.cuda.Stream.null.synchronize()
    gpu.append(time.perf_counter() - t2)
print(first, sum(rest) / len(rest), gpu)
