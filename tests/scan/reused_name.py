"""A helper reuses a loop variable's name after its execution; called once per element, the
executions stay independent."""
import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

sim = AerSimulator()


def run_group(circuits):
    pubs = []
    for index in range(len(circuits)):
        pubs.append(circuits[index])
    job = sim.run(pubs, shots=100)  # EXPECT: R1
    results = job.result()
    out = np.zeros(len(circuits))
    for index, counts in enumerate(results.get_counts()):
        out[index] = counts.get("1", 0) / 100
    return out


def make(n):
    qc = QuantumCircuit(1, 1)
    qc.rx(0.1 * n, 0)
    qc.measure(0, 0)
    return qc


groups = [[make(n), make(n + 1)] for n in range(6)]
values = [run_group(group) for group in groups]
print(values[0])
