"""Loops among Python 3.12 syntax (type parameters, 'type' statements, nested f-strings) and older forms (match, except*, :=, with (...))."""
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit_aer import AerSimulator

type Counts = dict[str, int]
type Trace[T] = list[tuple[float, T]]

theta = Parameter("theta")
qc = QuantumCircuit(2, 2)
qc.ry(theta, 0)
qc.cx(0, 1)
qc.measure([0, 1], [0, 1])
sim = AerSimulator()


class Sweep[P: Parameter]:
    def __init__(self, param: P):
        self.backend = AerSimulator()
        self.param = param
        self.angle = 0.3
        self.trace: Trace[Counts] = []

    def points(self, values):
        # independent points, one submission each; the f-strings only format what came back
        for v in values:
            job = self.backend.run(qc.assign_parameters({self.param: v}), shots=100)  # EXPECT: R1
            counts = job.result().get_counts()
            self.trace.append((v, counts))
            print(f"{v:.2f}: {counts.get("11", 0)} {", ".join(f"{k}={n}" for k, n in sorted(counts.items()))}")

    def follow(self, steps):
        # every angle comes from the counts of the step before
        for _ in range(steps):
            job = self.backend.run(qc.assign_parameters({self.param: self.angle}), shots=100)  # EXPECT: R1F
            p11 = job.result().get_counts().get("11", 0) / 100
            self.angle = self.angle + 0.2 * (0.5 - p11)
            print(f"""next angle {
                round(self.angle, 3)  # in radians
            }""", f"{p11:.2f}{'\t'}{f"{self.angle:.3f}":>8}")
        return self.angle


def first[T](items: list[T]) -> T:
    return items[0]


sweep = Sweep(theta)
sweep.points(np.linspace(0, np.pi, 6))
end = sweep.follow(8)

# a closed loop and an independent sweep, each written as a comprehension with an assignment expression
th = 0.3
trace = [th := th + 0.2 * (0.5 - sim.run(qc.assign_parameters({theta: th}), shots=64).result().get_counts().get("11", 0) / 64) for _ in range(8)]  # EXPECT: R1F
seen = [(c := sim.run(qc.assign_parameters({theta: v}), shots=64).result().get_counts()) for v in np.linspace(0, 1, 4)]  # EXPECT: R1

registry = {"plain": lambda fn: fn}


@registry["plain"]
def energy(value):
    return sim.run(qc.assign_parameters({theta: value}), shots=100).result().get_counts()  # EXPECT: R1


found = []
for v in np.linspace(0, np.pi, 6):
    try:
        counts = energy(v)
    except* (ValueError, KeyError):
        counts = {}
    match counts:
        case {"11": int(n)} if n > 50:
            found.append((v, n))
        case dict() if not counts:
            found.append((v, 0))

# one circuit run again and again, each run timed from submission to result: nothing to report
samples = []
with (
    open(__file__, encoding="utf-8") as source,
    ThreadPoolExecutor(1) as pool,
):
    for rep in range(5):
        t0 = time.perf_counter()
        job = sim.run(qc.assign_parameters({theta: 0.5}), shots=200)
        result = job.result()
        samples.append(time.perf_counter() - t0)
    match = re.search(r"type \w+", source.read())
    case = match.group(0) if match else ""
    type = pool.submit(first, samples).result() > 0
print(end, trace[-1], seen[0], found, case, type, c)
