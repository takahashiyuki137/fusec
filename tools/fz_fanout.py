"""Read and write the ports of a fusec program built with --ports fanout (layout: runtime/fz_fanout.h).

    f = Fanout('/dev/shm/fz_ports')
    tick, values = f.read('mask')          # latest consistent value of an output port, or None
    f.write('feat', [0.1, 0.2, 0.3, 0.4])  # publish an input port

For tests and diagnostics. A consumer that needs the memory-ordering
guarantees on every CPU should use fzf_read / fzf_write from fz_fanout.h.
"""
import mmap, struct

MAGIC = 0x54554f4e41465a46
HDR = struct.Struct('<QIIQQ')
PORT = struct.Struct('<32sIIIIQ')


class Fanout:
    def __init__(self, path='/dev/shm/fz_ports'):
        self.f = open(path, 'r+b')
        self.m = mmap.mmap(self.f.fileno(), 0)
        magic, version, nport, total, _ = HDR.unpack_from(self.m, 0)
        if magic != MAGIC or version != 1:
            raise RuntimeError(f'{path}: not a fan-out port file (or the program has not started yet)')
        self.ports = {}
        for i in range(nport):
            name, out, bits, n, nbytes, off = PORT.unpack_from(self.m, HDR.size + i * PORT.size)
            self.ports[name.split(b'\0')[0].decode()] = dict(out=out, bits=bits, n=n, bytes=nbytes, offset=off)

    def read(self, name, tries=8):
        p = self.ports[name]
        off = p['offset']
        for _ in range(tries):
            s0, = struct.unpack_from('<Q', self.m, off)
            if s0 & 1:
                continue
            tick, = struct.unpack_from('<Q', self.m, off + 8)
            raw = self.m[off + 64:off + 64 + p['bytes']]
            s1, = struct.unpack_from('<Q', self.m, off)
            if s1 == s0:
                if p['bits']:
                    words = struct.unpack(f'<{p["bytes"] // 8}Q', raw)
                    return tick, [(words[i >> 6] >> (i & 63)) & 1 for i in range(p['n'])]
                return tick, list(struct.unpack(f'<{p["n"]}d', raw))
        return None

    def write(self, name, values):
        p = self.ports[name]
        if p['out']:
            raise ValueError(f'{name} is an output port of the program: only the program writes it')
        off = p['offset']
        s, tick = struct.unpack_from('<QQ', self.m, off)
        struct.pack_into('<Q', self.m, off, s + 1)
        struct.pack_into(f'<{p["n"]}d', self.m, off + 64, *values)
        struct.pack_into('<Q', self.m, off + 8, tick + 1)
        struct.pack_into('<Q', self.m, off, s + 2)
