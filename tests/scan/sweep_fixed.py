"""The same sweep as one submission. Nothing to report."""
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
tqc = transpile(qc, sim)
circuits = [tqc.assign_parameters({theta: value}) for value in np.linspace(0, np.pi, 40)]
job = sim.run(circuits, shots=200)
result = job.result()
out = [result.get_counts(i).get("11", 0) / 200 for i in range(len(circuits))]
print(out[:3])
