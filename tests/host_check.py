#!/usr/bin/env python3
"""Drive a model built with --lib (shared library, or wasm32 module) from Python, with the
shots taken from a record of the stand-alone program, and compare the final state.

    host_check.py LIBRARY RECORD [--feed PORTBUFFER]

--feed names an input-port buffer; it is filled per tick with the same stream the loopback
transport of the stand-alone program delivers (port 0), so that the two runs see the same input.
Exit status 0 when the checksums are equal.
"""
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
import fzrec, fzir_run  # noqa: E402

lib, rec_path = sys.argv[1], sys.argv[2]
feed = sys.argv[sys.argv.index('--feed') + 1] if '--feed' in sys.argv else None
rec = fzrec.read_record(rec_path)
wasm = lib.endswith('.wasm')
if wasm:
    import fz_wasm
    m = fz_wasm.Model(lib)
else:
    import fz_host
    m = fz_host.Model(lib)
m.init(rec['seed'])
ports = fzir_run.Ports(rec['seed'])
mismatch = 0


def sampler(k, s, circuit, slots, shots):
    global mismatch
    want = rec['S'].get((k, s))
    if want is not None and [x.hex() for x in slots] != [x.hex() for x in want]:
        mismatch += 1
    return rec['B'][(k, s)]


for k in range(rec['ticks']):
    if feed:
        n = len(m.buffer_values(feed)) if wasm else len(m.buffer(feed))
        tmp = [0.0] * n
        ports.recv(0, tmp, n)
        if wasm:
            m.set_buffer(feed, tmp)
        else:
            m.buffer(feed)[:] = tmp
    m.tick(k, sampler)
got = format(m.checksum(), '016x')
kind = 'wasm32 module' if wasm else 'shared library'
print(f'{kind} driven from Python: {rec["ticks"]} ticks, {len(rec["B"])} sample results supplied, {mismatch} slot mismatches, '
      f'checksum {got} (stand-alone program {rec["checksum"]})')
sys.exit(0 if got == rec['checksum'] and mismatch == 0 else 1)
