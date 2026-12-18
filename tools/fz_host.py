"""Drive a fusec model built with --lib from Python.

    import fz_host
    m = fz_host.Model('./closed_loop.so')
    m.init(seed=1)
    for k in range(200):
        m.tick(k, sampler)             # sampler(k, sample_id, circuit, slots, shots) -> list of bit strings
    print(m.buffer('G4.v')[:], hex(m.checksum()))

The classical side (neuron updates, synapses, readouts, slot computation) runs
as compiled code inside the library. The sampler is ordinary Python and is the
only place where the quantum side appears: a simulator, a recorded data set,
or whatever job-submission code the caller already has. Bit strings are
written c[nc-1] ... c[0], as Qiskit prints them; integers are accepted too.
"""
import ctypes


class QOp(ctypes.Structure):
    _fields_ = [('kind', ctypes.c_uint8), ('cval', ctypes.c_uint8), ('q0', ctypes.c_uint16), ('q1', ctypes.c_uint16),
                ('slot', ctypes.c_int32), ('cbit', ctypes.c_int32), ('mbit', ctypes.c_int32), ('angle', ctypes.c_double)]


class CircuitStruct(ctypes.Structure):
    _fields_ = [('name', ctypes.c_char_p), ('nq', ctypes.c_uint32), ('nc', ctypes.c_uint32), ('nslots', ctypes.c_uint32),
                ('nops', ctypes.c_uint32), ('ops', ctypes.POINTER(QOp)), ('meas', ctypes.POINTER(ctypes.c_int32)),
                ('max_shots', ctypes.c_uint32), ('flags', ctypes.c_uint32)]


GATE_NAMES = ['id', 'x', 'y', 'z', 'h', 's', 'sdg', 't', 'tdg', 'sx', 'sxdg', 'rx', 'ry', 'rz', 'p', 'cx', 'measure', 'reset']
CTYPES = [ctypes.c_double, ctypes.c_int64, ctypes.c_uint8, ctypes.c_uint64, ctypes.c_int32]


class Circuit:
    """A frozen logical circuit: ops are dicts {g, q, slot|angle, c (measure), if (bit, value)}."""

    def __init__(self, st, index):
        self.index = index
        self.name = st.name.decode()
        self.nq, self.nc, self.nslots = st.nq, st.nc, st.nslots
        self.dynamic = bool(st.flags & 1)
        self.max_shots = st.max_shots
        self.meas = [st.meas[i] for i in range(st.nc)]
        self.ops = []
        for i in range(st.nops):
            o = st.ops[i]
            d = {'g': GATE_NAMES[o.kind], 'q': [o.q0, o.q1] if o.kind == 15 else [o.q0]}
            if 11 <= o.kind <= 14:
                if o.slot >= 0:
                    d['slot'] = o.slot
                else:
                    d['angle'] = o.angle
            if o.kind == 16:
                d['c'] = o.mbit
            if o.cbit >= 0:
                d['if'] = (o.cbit, o.cval)
            self.ops.append(d)


class Model:
    def __init__(self, path):
        lib = self.lib = ctypes.CDLL(path)
        lib.fz_h_init.argtypes = [ctypes.c_uint64]
        lib.fz_h_init.restype = None
        lib.fz_h_tick.argtypes = [ctypes.c_int64]
        lib.fz_h_dt.restype = ctypes.c_double
        lib.fz_h_model.restype = ctypes.c_char_p
        lib.fz_h_math.restype = ctypes.c_char_p
        lib.fz_h_slots.restype = ctypes.POINTER(ctypes.c_double)
        lib.fz_h_words.restype = ctypes.POINTER(ctypes.c_uint64)
        lib.fz_h_circuit.restype = ctypes.POINTER(CircuitStruct)
        lib.fz_h_buffer_name.restype = ctypes.c_char_p
        lib.fz_h_buffer_source.restype = ctypes.c_char_p
        lib.fz_h_buffer_ptr.restype = ctypes.c_void_p
        lib.fz_h_checksum.restype = ctypes.c_uint64
        lib.fz_h_record.argtypes = [ctypes.POINTER(ctypes.c_double)]
        if lib.fz_h_abi() != 2:
            raise RuntimeError(f'{path}: built for interface version {lib.fz_h_abi()}, this wrapper speaks version 2')
        self.name = lib.fz_h_model().decode()
        self.math = lib.fz_h_math().decode()
        self.dt = lib.fz_h_dt()
        self.circuits = [Circuit(lib.fz_h_circuit(i).contents, i) for i in range(lib.fz_h_ncircuit())]
        self.samples = []
        for s in range(lib.fz_h_nsample()):
            self.samples.append({'circuit': self.circuits[lib.fz_h_sample_circuit(s)], 'shots': lib.fz_h_sample_shots(s),
                                 'nslots': lib.fz_h_sample_nslots(s), 'nwords': lib.fz_h_sample_nwords(s),
                                 'slots': lib.fz_h_slots(s), 'words': lib.fz_h_words(s)})
        self._buf = {}
        for i in range(lib.fz_h_nbuffer()):
            arr = (CTYPES[lib.fz_h_buffer_type(i)] * lib.fz_h_buffer_len(i)).from_address(lib.fz_h_buffer_ptr(i))
            self._buf[lib.fz_h_buffer_name(i).decode()] = arr
            src = lib.fz_h_buffer_source(i)
            if src:
                self._buf[src.decode()] = arr

    def init(self, seed=1):
        self.lib.fz_h_init(seed)

    def buffer(self, name):
        """The live storage of a buffer, by source name ('G1.v', 'th') or internal name. Index or slice it."""
        return self._buf[name]

    def buffers(self):
        return sorted(self._buf)

    def checksum(self):
        return self.lib.fz_h_checksum()

    def record(self):
        n = self.lib.fz_h_record_len()
        out = (ctypes.c_double * max(n, 1))()
        self.lib.fz_h_record(out)
        return list(out[:n])

    def tick(self, k, sampler):
        """Run tick k. sampler(k, sample_id, circuit, slots, shots) returns `shots` outcomes."""
        while True:
            s = self.lib.fz_h_tick(k)
            if s < 0:
                return
            sm = self.samples[s]
            c = sm['circuit']
            slots = [sm['slots'][i] for i in range(sm['nslots'])]
            outcomes = sampler(k, s, c, slots, sm['shots'])
            if len(outcomes) != sm['shots']:
                raise ValueError(f'sampler returned {len(outcomes)} outcomes for sample {s}, expected {sm["shots"]}')
            W = (c.nc + 63) // 64
            for i, o in enumerate(outcomes):
                v = int(o, 2) if isinstance(o, str) else int(o)
                if isinstance(o, str) and len(o) != c.nc:
                    raise ValueError(f'outcome {o!r} has {len(o)} bits, circuit {c.name} has {c.nc}')
                for w in range(W):
                    sm['words'][i * W + w] = (v >> (64 * w)) & 0xFFFFFFFFFFFFFFFF
            self.lib.fz_h_supply(s)
