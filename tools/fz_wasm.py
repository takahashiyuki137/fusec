"""Drive a fusec model built with --target wasm32 (needs the 'wasmtime' Python package).

Same interface as tools/fz_host.py: Model(path), init(seed), tick(k, sampler),
buffer_values(name), checksum(). The module is freestanding: it imports
nothing, every export takes and returns integers (pointers are offsets into
the module's linear memory), and its arithmetic is the portable math of
runtime/fz_math.h, so results are bit-identical to a native build made with
--math portable.
"""
import struct

import wasmtime

FMT = ['d', 'q', 'B', 'Q', 'i']
SIZE = [8, 8, 1, 8, 4]


class Model:
    def __init__(self, path):
        self.store = wasmtime.Store()
        module = wasmtime.Module.from_file(self.store.engine, path)
        if len(module.imports) != 0:
            raise RuntimeError(f'{path}: a layer-1 module must import nothing, this one imports {[i.name for i in module.imports]}')
        self.inst = wasmtime.Instance(self.store, module, [])
        ex = self.inst.exports(self.store)
        self.mem = ex['memory']
        self.f = {name: ex[name] for name in ex.keys() if name.startswith('fz_h_')}
        if self.call('fz_h_abi') != 2:
            raise RuntimeError('unexpected interface version')
        self.name = self.cstr(self.call('fz_h_model'))
        self.samples = []
        for s in range(self.call('fz_h_nsample')):
            c = self.call('fz_h_sample_circuit', s)
            self.samples.append({'circuit': c, 'nc': self.call('fz_h_circuit_nc', c), 'shots': self.call('fz_h_sample_shots', s),
                                 'nslots': self.call('fz_h_sample_nslots', s), 'slots': self.call('fz_h_slots', s),
                                 'words': self.call('fz_h_words', s)})
        self.bufs = {}
        for i in range(self.call('fz_h_nbuffer')):
            info = (self.call('fz_h_buffer_type', i), self.call('fz_h_buffer_len', i), self.call('fz_h_buffer_ptr', i))
            self.bufs[self.cstr(self.call('fz_h_buffer_name', i))] = info
            src = self.call('fz_h_buffer_source', i)
            if src:
                self.bufs[self.cstr(src)] = info

    def call(self, name, *args):
        return self.f[name](self.store, *args)

    def cstr(self, ptr):
        data = self.mem.read(self.store, ptr, ptr + 256)
        return bytes(data[:data.index(0)]).decode()

    def read(self, ptr, fmt, n):
        size = struct.calcsize('<' + fmt)
        return list(struct.unpack(f'<{n}{fmt}', bytes(self.mem.read(self.store, ptr, ptr + size * n))))

    def write(self, ptr, fmt, values):
        self.mem.write(self.store, struct.pack(f'<{len(values)}{fmt}', *values), ptr)

    def init(self, seed=1):
        self.call('fz_h_init', seed)

    def buffer_values(self, name):
        ty, n, ptr = self.bufs[name]
        return self.read(ptr, FMT[ty], n)

    def set_buffer(self, name, values):
        ty, n, ptr = self.bufs[name]
        self.write(ptr, FMT[ty], list(values)[:n])

    def checksum(self):
        return self.call('fz_h_checksum') & 0xFFFFFFFFFFFFFFFF

    def tick(self, k, sampler):
        while True:
            s = self.call('fz_h_tick', k)
            if s < 0:
                return
            sm = self.samples[s]
            slots = self.read(sm['slots'], 'd', sm['nslots']) if sm['nslots'] else []
            outcomes = sampler(k, s, sm['circuit'], slots, sm['shots'])
            W = (sm['nc'] + 63) // 64
            words = []
            for o in outcomes:
                v = int(o, 2) if isinstance(o, str) else int(o)
                words += [(v >> (64 * w)) & 0xFFFFFFFFFFFFFFFF for w in range(W)]
            self.write(sm['words'], 'Q', words)
            self.call('fz_h_supply', s)
