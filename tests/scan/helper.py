"""The execution and a backend construction sit in a helper that a loop calls."""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit_aer import AerSimulator

theta = Parameter("theta")
qc = QuantumCircuit(1, 1)
qc.ry(theta, 0)
qc.measure(0, 0)
tqc = qc.copy()


def run_point(value):
    backend = AerSimulator()  # EXPECT: R2
    job = backend.run(tqc.assign_parameters({theta: value}), shots=100)  # EXPECT: R1
    return job.result().get_counts()


data = []
for v in np.linspace(0, 3, 30):
    data.append(run_point(v))
print(len(data))
