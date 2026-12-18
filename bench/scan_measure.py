#!/usr/bin/env python3
"""What the patterns reported by 'fusec scan' cost, measured on this machine.

Each block runs the reported form and the form the report recommends on the same
work and prints both times. Needs qiskit and qiskit-aer; the last block also runs
if cudaq is installed. Nothing here needs a GPU: the transfer rules (T1, T2) and
M2 are not measured by this script.

    python3 bench/scan_measure.py [--points 40] [--reps 7]
"""
import argparse
import statistics
import time

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit_aer import AerSimulator

ap = argparse.ArgumentParser()
ap.add_argument("--points", type=int, default=40)
ap.add_argument("--reps", type=int, default=7)
args = ap.parse_args()
values = np.linspace(0, np.pi, args.points)
SHOTS = 200


def med(fn):
    out = []
    for _ in range(args.reps):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return statistics.median(out)


theta = Parameter("theta")
qc = QuantumCircuit(2, 2)
qc.ry(theta, 0)
qc.cx(0, 1)
qc.measure([0, 1], [0, 1])
sim = AerSimulator()
tqc = transpile(qc, sim)


def per_point_with_preparation():  # R1 and R2
    out = []
    for v in values:
        t = transpile(qc, sim)
        out.append(sim.run(t.assign_parameters({theta: v}), shots=SHOTS).result().get_counts())
    return out


def per_point():  # R1
    out = []
    for v in values:
        out.append(sim.run(tqc.assign_parameters({theta: v}), shots=SHOTS).result().get_counts())
    return out


def one_submission():
    circuits = [tqc.assign_parameters({theta: v}) for v in values]
    result = sim.run(circuits, shots=SHOTS).result()
    return [result.get_counts(i) for i in range(len(circuits))]


def one_submission_binds():
    result = sim.run(tqc, shots=SHOTS, parameter_binds=[{theta: list(values)}]).result()
    return [result.get_counts(i) for i in range(len(values))]


per_point()  # warm-up: the first call pays for one-time work
a, b, c, d = med(per_point_with_preparation), med(per_point), med(one_submission), med(one_submission_binds)
print(f"sweep of {args.points} points, {SHOTS} shots each, medians of {args.reps} runs")
print(f"  one job per point, circuit prepared every time (R1 + R2): {a * 1e3:8.1f} ms")
print(f"  one job per point, prepared once (R1):                     {b * 1e3:8.1f} ms")
print(f"  one job, list of bound circuits:                           {c * 1e3:8.1f} ms")
print(f"  one job, parameter values sent with it:                    {d * 1e3:8.1f} ms")
print(f"  per point: {a / args.points * 1e3:.2f} / {b / args.points * 1e3:.2f} / {c / args.points * 1e3:.3f} / {d / args.points * 1e3:.3f} ms")

# M1, M1B, M6: what a timer around part of an execution shows
big = QuantumCircuit(22, 22)
big.h(range(22))
for i in range(21):
    big.cx(i, i + 1)
big.measure(range(22), range(22))
tbig = transpile(big, sim)
sim.run(tbig, shots=100).result()
sub, full, wait, rep = [], [], [], []
for _ in range(args.reps):
    t0 = time.perf_counter()
    job = sim.run(tbig, shots=4000)
    sub.append(time.perf_counter() - t0)  # M1: the job is still running
    result = job.result()
    full.append(time.perf_counter() - t0)
    job = sim.run(tbig, shots=4000)
    time.sleep(0.2)
    t1 = time.perf_counter()
    result = job.result()
    wait.append(time.perf_counter() - t1)  # M1B: most of the work was done before the timer started
    rep.append(result.results[0].time_taken)  # M6
print("one execution of a 22-qubit circuit, 4000 shots, medians")
print(f"  submission and result inside the timer:        {statistics.median(full) * 1e3:8.2f} ms")
print(f"  timer stopped after the submission (M1):       {statistics.median(sub) * 1e3:8.2f} ms")
print(f"  timer started 0.2 s after the submission (M1B):{statistics.median(wait) * 1e3:8.2f} ms")
print(f"  time reported by the simulator (M6):           {statistics.median(rep) * 1e3:8.2f} ms")

# R1F: a closed loop of small executions - the step time is the round trip, not the circuit
x = 0.3
step_wall, step_rep = [], []
for _ in range(200):
    t0 = time.perf_counter()
    res = sim.run(tqc.assign_parameters({theta: x}), shots=SHOTS).result()
    p11 = res.get_counts().get("11", 0) / SHOTS
    x = x - 0.3 * (p11 - 0.5)
    step_wall.append(time.perf_counter() - t0)
    step_rep.append(res.results[0].time_taken)
print("closed loop of 200 steps, one 2-qubit execution per step, medians")
print(f"  one step as the loop sees it:                  {statistics.median(step_wall) * 1e6:8.0f} us")
print(f"  the same execution as the simulator reports it:{statistics.median(step_rep) * 1e6:8.0f} us")

try:
    import cudaq
except ImportError:
    cudaq = None
if cudaq is not None:

    @cudaq.kernel
    def ry_pair(angle: float):
        q = cudaq.qvector(2)
        ry(angle, q[0])
        x.ctrl(q[0], q[1])
        mz(q)

    cudaq.sample(ry_pair, 0.1, shots_count=SHOTS)

    def cq_per_point():
        return [cudaq.sample(ry_pair, float(v), shots_count=SHOTS) for v in values]

    def cq_broadcast():
        return cudaq.sample(ry_pair, [float(v) for v in values], shots_count=SHOTS)

    e, g = med(cq_per_point), med(cq_broadcast)
    print(f"CUDA-Q ({cudaq.get_target().name}), the same sweep")
    print(f"  one sample call per point (R1):                {e * 1e3:8.2f} ms")
    print(f"  one sample call with the list of values:       {g * 1e3:8.2f} ms")
