"""Work is handed to a pool and collected inside the timed region; a factory only builds a closure. Nothing to report."""
import time
from concurrent.futures import ThreadPoolExecutor

from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

sim = AerSimulator()
qc = QuantumCircuit(1, 1)
qc.h(0)
qc.measure(0, 0)
tqc = qc.copy()


def work(k):
    return k * k


def make_cost():
    def cost(shots):
        return sim.run(tqc, shots=shots).result().get_counts()

    return cost


samples = []
with ThreadPoolExecutor(4) as pool:
    for rep in range(10):
        t0 = time.perf_counter()
        futures = [pool.submit(work, k) for k in range(8)]
        values = [fu.result() for fu in futures]
        samples.append(time.perf_counter() - t0)

build = []
for rep in range(5):
    t1 = time.perf_counter()
    cost = make_cost()
    build.append(time.perf_counter() - t1)
print(samples, build, values)
