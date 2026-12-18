"""A Brian2 network whose input current comes from a circuit that is sampled every time step."""
import numpy as np
from brian2 import *
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit_aer import AerSimulator

NQ = 4
G1 = NeuronGroup(NQ, "dv/dt = (-v + I) / (10*ms) : 1\nI : 1", threshold="v > 1", reset="v = 0", method="euler")
G2 = NeuronGroup(NQ, "dv/dt = -v / (10*ms) : 1", threshold="v > 1", reset="v = 0", method="exact")
S = Synapses(G1, G2, "w : 1", on_pre="v_post += w")
S.connect(j="i")
S.w = 1.2

theta = ParameterVector("theta", NQ)
qc = QuantumCircuit(NQ, NQ)
for q in range(NQ):
    qc.ry(theta[q], q)
qc.measure(range(NQ), range(NQ))
sim = AerSimulator()


@network_operation(dt=1 * ms)
def quantum_step():
    th = np.pi * np.clip(0.5 + 0.5 * G2.v[:], 0, 1)
    job = sim.run(qc.assign_parameters({theta: th}), shots=8, memory=True)  # EXPECT: R1F
    mem = job.result().get_memory()
    m = np.array([np.mean([int(s[NQ - 1 - b]) for s in mem]) for b in range(NQ)])
    G1.I = 6.0 * m


run(50 * ms)
