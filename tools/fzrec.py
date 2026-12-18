"""Read and write fzrec files (the shot records of fusec programs).

    fzrec 1
    sample <id> circuit <index> shots <n> nc <bits> nslots <n>     (header, one per sample statement)
    S <tick> <sample> <slot values, C99 hex floats>                  (optional)
    B <tick> <sample> <shot> <shot> ...                              (bit strings, c[nc-1] ... c[0])

write_record() is the way to feed measurement results taken elsewhere into a
program built with --backend replay: pass, per tick, the list of bit strings
of every sample statement (for example the memory list of a Qiskit result).
"""


def read_record(path):
    rec = {'S': {}, 'B': {}, 'checksum': None, 'ticks': None, 'seed': None, 'samples': {}}
    with open(path) as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            if p[0] == 'S':
                rec['S'][(int(p[1]), int(p[2]))] = [float.fromhex(x) for x in p[3:]]
            elif p[0] == 'B':
                rec['B'][(int(p[1]), int(p[2]))] = p[3:]
            elif p[0] == 'sample':
                rec['samples'][int(p[1])] = dict(zip(p[2::2], (int(x) for x in p[3::2])))
            elif p[0] == 'checksum':
                rec['checksum'] = p[1]
            elif p[0] in ('ticks', 'seed'):
                rec[p[0]] = int(p[1])
    return rec


def write_record(path, shots_per_tick, sample_circuits=None, model='model'):
    """shots_per_tick: list over ticks of {sample id: [bit strings]} (or a list of bit strings when
    the model has a single sample statement). sample_circuits: {sample id: circuit index}."""
    with open(path, 'w') as f:
        f.write(f'fzrec 1\nmodel {model}\nticks {len(shots_per_tick)}\n')
        for sid, circ in sorted((sample_circuits or {}).items()):
            f.write(f'sample {sid} circuit {circ}\n')
        for k, entry in enumerate(shots_per_tick):
            if not isinstance(entry, dict):
                entry = {0: entry}
            for sid, shots in entry.items():
                f.write(f'B {k} {sid} ' + ' '.join(shots) + '\n')


def replay_sampler(rec):
    """A sampler for tools/fz_host.py that plays a record back."""
    def sampler(k, sample, circuit, slots, shots):
        return rec['B'][(k, sample)]
    return sampler
