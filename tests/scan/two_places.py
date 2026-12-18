"""The same helper is repeated from two places: an independent sweep and a closed loop."""
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit_aer import AerSimulator

theta = Parameter("theta")
qc = QuantumCircuit(1, 1)
qc.ry(theta, 0)
qc.measure(0, 0)
sim = AerSimulator()


def p_one(value):
    counts = sim.run(qc.assign_parameters({theta: value}), shots=100).result().get_counts()  # EXPECT: R1 R1F
    return counts.get("1", 0) / 100


curve = []
for v in [0.0, 0.5, 1.0, 1.5]:
    curve.append(p_one(v))

x = 0.2
for step in range(20):
    x = x - 0.3 * (p_one(x) - 0.5)
print(curve, x)
