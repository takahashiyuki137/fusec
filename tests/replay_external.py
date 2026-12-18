#!/usr/bin/env python3
"""Feed measurement results that were obtained elsewhere into a fused program.

    replay_external.py PROGRAM_BUILT_WITH_--backend_replay WORKDIR

Writes a record by hand (tools/fzrec.py) for examples/minimal.fz, with a known pattern of
outcomes, runs the program on it and checks that the readout the model computed is exactly
the mean of the supplied shots. No simulator and no quantum device is involved.
"""
import csv, os, subprocess, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
import fzrec  # noqa: E402

prog, work = sys.argv[1], sys.argv[2]
info = subprocess.run([prog, '--describe'], capture_output=True, text=True).stdout
nc, shots = None, None
for line in info.splitlines():
    f = line.split()
    if f[:1] == ['sample']:
        d = dict(zip(f[2::2], f[3::2]))
        nc, shots = int(d['nc']), int(d['shots'])
if nc is None:
    print('could not read the sample table of the program')
    sys.exit(1)
ticks = 40
data, want = [], []
for k in range(ticks):
    row = [format((k * 7 + s * 3) % (1 << nc), f'0{nc}b') for s in range(shots)]
    data.append(row)
    want.append([sum(int(x[nc - 1 - b]) for x in row) / shots for b in range(nc)])
rec = os.path.join(work, 'external.fzrec')
fzrec.write_record(rec, data, {0: 0}, model='external')
trace = os.path.join(work, 'external.csv')
r = subprocess.run([prog, '--ticks', str(ticks), '--opt', f'file={rec}', '--trace', trace], capture_output=True, text=True)
if r.returncode != 0:
    print('replay run failed:', (r.stderr or r.stdout)[-300:])
    sys.exit(1)
rows = list(csv.DictReader(open(trace)))
bad = 0
for k, row in enumerate(rows):
    got = [float(row[f'm[{b}]']) for b in range(nc)]
    bad += got != want[k]
print(f'hand-written record: {ticks} ticks x {shots} shots of {nc} bits supplied from outside; readout equals the supplied data in {ticks - bad} of {ticks} ticks')
sys.exit(1 if bad else 0)
