"""Use Qiskit as the quantum side of a fusec model built with --lib.

    import fz_host, qiskit_sampler
    m = fz_host.Model('./closed_loop.so')
    sampler = qiskit_sampler.Sampler(m, seed=7)      # Aer if installed, else Statevector sampling
    m.init(1)
    for k in range(100):
        m.tick(k, sampler)

Each frozen circuit of the model is rebuilt once as a Qiskit QuantumCircuit
with one Parameter per slot. Per tick only the parameter values change. This
file uses local simulators only; to run the same parametric circuit anywhere
else, replace Sampler.run_bound with the caller's own execution code - that
code is outside layer 1 and is deliberately not part of this package.

Sampler(m, device='GPU') runs Aer on the GPU (default 'CPU'). That needs the
GPU build of qiskit-aer (package qiskit-aer-gpu, module qiskit_aer) and a GPU
it can use; the constructor tries one shot on the device and raises
RuntimeError if Aer does not offer it or cannot run on it.
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

try:
    from qiskit_aer import AerSimulator
except Exception:  # noqa: BLE001
    AerSimulator = None


def to_qiskit(circuit):
    """fz_host.Circuit -> (QuantumCircuit, [Parameter per slot])."""
    slots = [Parameter(f's{i}') for i in range(circuit.nslots)]
    qc = QuantumCircuit(circuit.nq, circuit.nc)

    def angle(op):
        return slots[op['slot']] if 'slot' in op else op['angle']

    def apply(target, op):
        g, q = op['g'], op['q']
        if g == 'cx':
            target.cx(q[0], q[1])
        elif g == 'measure':
            target.measure(q[0], op['c'])
        elif g == 'reset':
            target.reset(q[0])
        elif g in ('rx', 'ry', 'rz', 'p'):
            getattr(target, g)(angle(op), q[0])
        elif g != 'id':
            getattr(target, g)(q[0])

    for op in circuit.ops:
        if 'if' in op:
            bit, val = op['if']
            with qc.if_test((qc.clbits[bit], val)):
                apply(qc, op)
        else:
            apply(qc, op)
    if not circuit.dynamic:
        for b, q in enumerate(circuit.meas):
            if q >= 0:
                qc.measure(q, b)
    return qc, slots


class Sampler:
    def __init__(self, model, seed=1, method='auto', device='CPU'):
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.calls = 0
        self.circ = {c.index: to_qiskit(c) for c in model.circuits}
        self.use_aer = AerSimulator is not None and method in ('auto', 'aer')
        if method == 'aer' and AerSimulator is None:
            raise RuntimeError('qiskit-aer is not installed')
        if device != 'CPU':
            if not self.use_aer:
                raise RuntimeError(f'device {device} needs qiskit-aer (method auto or aer)')
            offered = AerSimulator().available_devices()
            if device not in offered:
                raise RuntimeError(f'this qiskit-aer cannot run on the device {device} (it offers: {", ".join(offered)})')
        self.sim = AerSimulator(method='statevector', device=device) if self.use_aer else None
        if device != 'CPU':
            # a build can offer a device it cannot use here (the GPU build without a usable GPU); try one shot now
            probe = QuantumCircuit(1, 1)
            probe.measure(0, 0)
            try:
                ok = self.sim.run(probe, shots=1).result().success
            except Exception as e:  # noqa: BLE001
                raise RuntimeError(f'qiskit-aer offers the device {device} but cannot run on it here: {e}') from e
            if not ok:
                raise RuntimeError(f'qiskit-aer offers the device {device} but a one-shot test run on it did not succeed')

    def run_bound(self, bound, circuit, shots):
        """Execute one bound circuit; return `shots` bit strings c[nc-1] ... c[0]."""
        self.calls += 1
        if self.use_aer:
            res = self.sim.run(bound, shots=shots, memory=True, seed_simulator=self.seed + self.calls).result()
            return [m.replace(' ', '') for m in res.get_memory()]
        if circuit.dynamic:
            raise RuntimeError('dynamic circuits need qiskit-aer in this sampler')
        from qiskit.quantum_info import Statevector
        probs = Statevector.from_instruction(bound.remove_final_measurements(inplace=False)).probabilities()
        idx = self.rng.choice(len(probs), size=shots, p=probs / probs.sum())
        out = []
        for pattern in idx:
            v = 0
            for b, q in enumerate(circuit.meas):
                if q >= 0 and (int(pattern) >> q) & 1:
                    v |= 1 << b
            out.append(format(v, f'0{circuit.nc}b'))
        return out

    def __call__(self, k, sample, circuit, slots, shots):
        qc, params = self.circ[circuit.index]
        bound = qc.assign_parameters(dict(zip(params, slots))) if params else qc
        return self.run_bound(bound, circuit, shots)
