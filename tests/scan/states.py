"""Full states: computed from a circuit or taken out of a result in every pass, against look-alikes."""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix, Operator, Statevector
from qiskit_aer import AerSimulator

sim = AerSimulator(method="statevector")
norms = []
for n in range(2, 12):
    qc = QuantumCircuit(n)  # EXPECT: R4
    qc.h(range(n))
    psi = Statevector(qc)  # EXPECT: T3
    norms.append(float(np.linalg.norm(psi.data)))
    qc.save_statevector()
    vec = sim.run(qc).result().get_statevector()  # EXPECT: R1 T3
    norms.append(float(abs(vec[0])))

# built from numbers that are already on the host, or not a state at all: nothing to report here
pair = QuantumCircuit(2)
pair.cx(0, 1)
for k in range(8):
    ket = Statevector(np.eye(4)[k % 4])
    rho = DensityMatrix(np.eye(2) / 2)
    gate = Operator.from_circuit(pair)
    norms.append(ket.probabilities()[0] + rho.purity().real + abs(gate.data[0, 0]))
print(norms[:2])
