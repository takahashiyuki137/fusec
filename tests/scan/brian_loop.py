"""The same closed loop written as an explicit loop, with a timer around the quantum part only."""
import time

import numpy as np
from brian2 import NeuronGroup, Network, Synapses, ms
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit_aer import AerSimulator

NQ = 4
G1 = NeuronGroup(NQ, "dv/dt = (-v + I) / (10*ms) : 1\nI : 1", threshold="v > 1", reset="v = 0", method="euler")
G2 = NeuronGroup(NQ, "dv/dt = -v / (10*ms) : 1", threshold="v > 1", reset="v = 0", method="exact")
S = Synapses(G1, G2, "w : 1", on_pre="v_post += w")
S.connect(j="i")
S.w = 1.2
net = Network(G1, G2, S)

theta = ParameterVector("theta", NQ)
qc = QuantumCircuit(NQ, NQ)
for q in range(NQ):
    qc.ry(theta[q], q)
qc.measure(range(NQ), range(NQ))
sim = AerSimulator()

th = np.full(NQ, np.pi / 2)
times = []
for tick in range(30):
    bound = qc.assign_parameters({theta: th})
    t0 = time.perf_counter()  # EXPECT: M3
    job = sim.run(bound, shots=8, memory=True)  # EXPECT: R1F
    mem = job.result().get_memory()
    times.append(time.perf_counter() - t0)
    m = np.array([sum(int(s[NQ - 1 - b]) for s in mem) / 8 for b in range(NQ)])
    G1.I = 6.0 * m
    net.run(1 * ms)
    th = np.pi * np.clip(0.5 + 0.5 * G2.v[:], 0, 1)
print(sum(times) / len(times))
