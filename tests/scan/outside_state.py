"""Results are handed to a module this file does not show, and the next point comes back from it."""
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit_aer import AerSimulator

import tuner

theta = Parameter("theta")
qc = QuantumCircuit(1, 1)
qc.ry(theta, 0)
qc.measure(0, 0)
sim = AerSimulator()

for step in range(30):
    value = tuner.propose()
    counts = sim.run(qc.assign_parameters({theta: value}), shots=100).result().get_counts()  # EXPECT: R1U
    tuner.report(counts)
