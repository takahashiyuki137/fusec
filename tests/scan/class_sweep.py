"""Executions in methods: attributes of the object are followed one by one."""
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit_aer import AerSimulator


class Base:
    def store(self, value):
        self.last = value


class Runner(Base):
    def __init__(self):
        self.backend = AerSimulator()
        self.theta = Parameter("theta")
        self.qc = QuantumCircuit(1, 1)
        self.qc.ry(self.theta, 0)
        self.qc.measure(0, 0)
        self.results = []
        self.angle = 0.3

    def sweep(self, values):
        # the results go into self.results; self.backend and self.qc never see them
        for v in values:
            job = self.backend.run(self.qc.assign_parameters({self.theta: v}), shots=100)  # EXPECT: R1
            self.results.append(job.result().get_counts())

    def descend(self, steps):
        # self.angle is updated from every result
        for _ in range(steps):
            job = self.backend.run(self.qc.assign_parameters({self.theta: self.angle}), shots=100)  # EXPECT: R1F
            p1 = job.result().get_counts().get("1", 0) / 100
            self.angle = self.angle - 0.2 * (p1 - 0.5)

    def tracked(self, values):
        # keep() is not defined in this file: it may store the result in any attribute
        for v in values:
            job = self.backend.run(self.qc.assign_parameters({self.theta: v}), shots=100)  # EXPECT: R1U
            self.keep(job.result())


r = Runner()
r.sweep([0.1, 0.2, 0.3])
r.descend(5)
