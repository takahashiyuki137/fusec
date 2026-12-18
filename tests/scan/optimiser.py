"""A variational loop driven by an optimiser: each call's parameters come from earlier values."""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import minimize

p = ParameterVector("p", 2)
ansatz = QuantumCircuit(2)
ansatz.ry(p[0], 0)
ansatz.ry(p[1], 1)
ansatz.cx(0, 1)
hamiltonian = SparsePauliOp.from_list([("ZZ", -1.0), ("XI", -0.5), ("IX", -0.5)])
estimator = StatevectorEstimator()


def cost(params):
    job = estimator.run([(ansatz, hamiltonian, params)])  # EXPECT: R1F
    return float(job.result()[0].data.evs)


res = minimize(cost, np.array([0.1, 0.2]), method="COBYLA", options={"maxiter": 60})
print(res.fun)
