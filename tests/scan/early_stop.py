"""The arguments do not depend on results, but whether the loop goes on does."""
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit_aer import AerSimulator

theta = Parameter("theta")
qc = QuantumCircuit(1, 1)
qc.ry(theta, 0)
qc.measure(0, 0)
sim = AerSimulator()
tqc = qc.copy()

th, p1 = 0.0, 0.0
while p1 < 0.9:
    th = th + 0.1
    job = sim.run(tqc.assign_parameters({theta: th}), shots=256)  # EXPECT: R1F
    p1 = job.result().get_counts().get("1", 0) / 256

for k in range(100):
    job = sim.run(tqc.assign_parameters({theta: 0.05 * k}), shots=256)  # EXPECT: R1F
    if job.result().get_counts().get("1", 0) > 200:
        break
print(th, k)
