"""An object is built anew at the top of every iteration and is given results only afterwards:
the iterations are still independent."""
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

sim = AerSimulator()


class Decoder:
    def __init__(self, distance):
        self.distance = distance
        self.seen = []

    def circuit(self):
        qc = QuantumCircuit(self.distance, self.distance)
        qc.h(range(self.distance))
        qc.measure(range(self.distance), range(self.distance))
        return qc

    def process(self, counts):
        self.seen.append(counts)
        return max(counts, key=counts.get)


for d in range(2, 7):
    dec = Decoder(d)
    tqc = transpile(dec.circuit(), sim)  # EXPECT: R2
    counts = sim.run(tqc, shots=200).result().get_counts()  # EXPECT: R1
    print(d, dec.process(counts))
