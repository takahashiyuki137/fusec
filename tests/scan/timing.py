"""Timed regions that do not contain what the number will be read as."""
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

# the job is handed over inside the region and finished outside it
t0 = time.perf_counter()  # EXPECT: M4
job = sim.run(tqc, shots=2000)  # EXPECT: M1
submit_only = time.perf_counter() - t0
result = job.result()

# the job is handed over before the region starts
job = sim.run(tqc, shots=2000)
t1 = time.perf_counter()
result = job.result()  # EXPECT: M1B
wait_only = time.perf_counter() - t1

# device work with no synchronisation before the end
x = cp.random.rand(4000, 4000)
t2 = time.perf_counter()
y = cp.linalg.svd(x)  # EXPECT: M2
gpu_time = time.perf_counter() - t2

# a CPU-time clock around a wait, and a wall clock that can be adjusted
t3 = time.process_time()  # EXPECT: M4 M5
counts = sim.run(tqc, shots=2000).result().get_counts()
cpu_only = time.process_time() - t3
t4 = time.time()  # EXPECT: M4 M5
counts = sim.run(tqc, shots=2000).result().get_counts()
wall = time.time() - t4

# a time reported by the simulator
reported = result.time_taken  # EXPECT: M6
print(submit_only, wait_only, gpu_time, cpu_only, wall, reported)
