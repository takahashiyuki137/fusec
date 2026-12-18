"""Two executions per step that do not use each other's results."""
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit_aer import AerSimulator

theta = Parameter("theta")
circ_z = QuantumCircuit(1, 1)
circ_z.ry(theta, 0)
circ_z.measure(0, 0)
circ_x = QuantumCircuit(1, 1)
circ_x.ry(theta, 0)
circ_x.h(0)
circ_x.measure(0, 0)
sim = AerSimulator()
circ_z, circ_x = circ_z.copy(), circ_x.copy()


def expval(counts, shots):
    return 1.0 - 2.0 * counts.get("1", 0) / shots


th = 0.4
for step in range(40):
    jz = sim.run(circ_z.assign_parameters({theta: th}), shots=100)  # EXPECT: R1F
    jx = sim.run(circ_x.assign_parameters({theta: th}), shots=100)  # EXPECT: R1F R3
    ez = expval(jz.result().get_counts(), 100)
    ex = expval(jx.result().get_counts(), 100)
    th = th - 0.1 * (ez + ex)
print(th)
