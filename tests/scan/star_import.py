"""Names that came in with a star import, a module-qualified call, a circuit changed in place,
and a loop that runs until a result says stop."""
import qiskit
from qiskit import *

simulator = Aer.get_backend("qasm_simulator")
grow = QuantumCircuit(3, 3)
shares = []
for k in range(3):
    grow.h(k)
    grow.measure(k, k)
    job = execute(grow, backend=simulator, shots=100)  # EXPECT: R1
    shares.append(job.result().get_counts())

for shots in (10, 100, 1000):
    shares.append(qiskit.execute(grow, simulator, shots=shots).result().get_counts())  # EXPECT: R1

coin = QuantumCircuit(1, 1)
coin.h(0)
coin.measure(0, 0)
done = 0
while not done:
    counts = execute(coin, backend=simulator, shots=1).result().get_counts()  # EXPECT: R1F
    for key in counts:
        if key == "1":
            done = 1

# the same circuit, the same settings, twenty times: a repetition for statistics, nothing to report
for rep in range(20):
    shares.append(execute(coin, backend=simulator, shots=1).result().get_counts())
print(len(shares))
