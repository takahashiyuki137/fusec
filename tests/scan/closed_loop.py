"""A closed loop: the next angle is computed from the last measurement. The round trip is inherent."""
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit_aer import AerSimulator

theta = Parameter("theta")
qc = QuantumCircuit(1, 1)
qc.ry(theta, 0)
qc.measure(0, 0)
sim = AerSimulator()
tqc = qc.copy()

th = 0.3
for step in range(60):
    job = sim.run(tqc.assign_parameters({theta: th}), shots=64)  # EXPECT: R1F
    p1 = job.result().get_counts().get("1", 0) / 64
    th = th + 0.2 * (0.5 - p1)
print(th)
