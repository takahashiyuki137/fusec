"""A parameter sweep that submits one job per point and prepares the circuit every time."""
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit_aer import AerSimulator

theta = Parameter("theta")
qc = QuantumCircuit(2, 2)
qc.ry(theta, 0)
qc.cx(0, 1)
qc.measure([0, 1], [0, 1])

sim = AerSimulator()
out = []
for value in np.linspace(0, np.pi, 40):
    tqc = transpile(qc, sim)  # EXPECT: R2
    job = sim.run(tqc.assign_parameters({theta: value}), shots=200)  # EXPECT: R1
    counts = job.result().get_counts()
    out.append(counts.get("11", 0) / 200)
print(out[:3])
