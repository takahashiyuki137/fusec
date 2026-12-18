"""Executions written inside a lambda run when the lambda is called, not where it is written."""
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit_aer import AerSimulator
from scipy.optimize import minimize

theta = Parameter("theta")
qc = QuantumCircuit(1, 1)
qc.ry(theta, 0)
qc.measure(0, 0)
sim = AerSimulator()

# an optimiser calls the lambda again and again, each time at the point it chose from the earlier values
cost = lambda x: sim.run(qc.assign_parameters({theta: float(x[0])}), shots=200).result().get_counts().get("1", 0) / 200  # EXPECT: R1F
best = minimize(cost, [0.3], method="COBYLA", options={"maxiter": 15})

# applied to every element of a list
points = [0.1, 0.2, 0.3]
counts = list(map(lambda v: sim.run(qc.assign_parameters({theta: v}), shots=50).result().get_counts(), points))  # EXPECT: R1

# defined here and called once: nothing to report
once = lambda v: sim.run(qc.assign_parameters({theta: v}), shots=50).result().get_counts()
print(best.x, counts[0], once(0.5))
