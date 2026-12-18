"""Two executions per point; the second needs the first one's result, the points do not need each other."""
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit_aer import AerSimulator

theta = Parameter("theta")
probe = QuantumCircuit(1, 1)
probe.ry(theta, 0)
probe.measure(0, 0)
sim = AerSimulator()

out = []
for v in [0.2, 0.4, 0.6]:
    first = sim.run(probe.assign_parameters({theta: v}), shots=100).result().get_counts()  # EXPECT: R1
    shift = first.get("1", 0) / 100
    second = sim.run(probe.assign_parameters({theta: v + shift}), shots=100).result().get_counts()  # EXPECT: R1C
    out.append(second)
print(out)
