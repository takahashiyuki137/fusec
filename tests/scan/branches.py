"""Executions in different branches are alternatives; two in the same block are a pair."""
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

sim = AerSimulator()
qa = QuantumCircuit(1, 1)
qa.h(0)
qa.measure(0, 0)
qb = QuantumCircuit(1, 1)
qb.x(0)
qb.measure(0, 0)
qa, qb = qa.copy(), qb.copy()

out = []
for k in range(10):
    if k % 2:
        counts = sim.run(qa, shots=10 + k).result().get_counts()  # EXPECT: R1
    else:
        counts = sim.run(qb, shots=10 + k).result().get_counts()  # EXPECT: R1
    out.append(counts)

for k in range(10):
    try:
        ca = sim.run(qa, shots=10 + k).result().get_counts()  # EXPECT: R1
        cb = sim.run(qb, shots=10 + k).result().get_counts()  # EXPECT: R1 R3
    except RuntimeError:
        ca = cb = None
    out.append((ca, cb))
print(len(out))
