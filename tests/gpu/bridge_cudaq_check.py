#!/usr/bin/env python3
"""The CUDA-Q bridge (bridges/cudaq_sampler.py) end to end, on the GPU and on the CPU.

The classical side is the compiled library form; CUDA-Q runs the circuits (cudaq.run on the kernels
that 'fusec export --format cudaq' writes). Same models, tick counts, seeds and acceptance limits as
tests/bridge_check.py, which does the same with Qiskit's local simulator:

  examples/syndrome_feedback.fz  dynamic circuit, feedback across ticks; 120 ticks. The compensation
                                 counts as learned when the largest |err - comp| is below 0.12 rad.
  examples/vqe_spsa.fz           four sample statements per tick; 200 ticks. The optimiser counts as
                                 having descended when the running energy estimate is below -4.5.

Each target runs in its own process. Besides the two limits, the script checks on each target:
  parameters     on every call, the parameters the bridge hands to the kernel (recovered from the
                 slot values) equal the model's own values (alpha and over; tp and tm) to 1e-12;
  distributions  for the first and the last call of each circuit, the kernel runs again with the same
                 parameters and --dist-shots shots; every outcome lies within 6 standard errors of the
                 exact distribution from 'fusec probs', and no outcome of probability 0 appears;
  replay         the slot values and shots of both runs, written as a record (docs/USAGE.md 7), make
                 the stand-alone program of the same model (--backend replay, check-slots=1) find no
                 slot mismatch and end in the same state checksum as the library driven from Python;
  repeatability  20 ticks of syndrome_feedback, run twice with the same seeds, end in the same state;
  general slots  a model written here (param_paths: slots that are sums of two parameters, with
                 coefficients and constants, an unused parameter, and a circuit without parameters),
                 20 ticks: what the recovered parameters determine (a, bb, u + w, v0 - v1) equals the
                 model's values to 1e-12, the kernel without parameters gets none and gives only the
                 outcomes 00 and 11, and the distribution at the recovered parameters lies within 6
                 standard errors of the exact one at the model's own values;
  --no-opt       vqe_spsa built with --no-opt runs 3 ticks with no_opt=True, parameters as above;
  refusals       the bridge refuses the .fz of another model, a library built with --no-opt when
                 no_opt is not given, the target 'tensornet', the option fp64 for 'qpp-cpu', and
                 the circuits named 'lambda' and 'ry', whose exported kernels cannot be imported or
                 compiled (if a later fusec exports such names correctly, the kernel must run and
                 give only 00 and 11 instead).
Recorded per target: residual (start -> end), logical error rate (mean of the per-tick rate over the
first 10 and the last 60 ticks, and the model's running estimate), energy, executions, shots, state
checksums. A line after the targets says whether the CUDA-Q targets drew the same shots (same
checksums); that is reported, not required.

--examples N (default 0: off) also drives the other example models that a state-vector simulator can
hold (closed_loop, minimal, pair_readout, two_sites, deep_layers, phase_lock) for N ticks each through
the bridge and applies the replay check to them (closed_loop's input port gets the stream the
stand-alone program's loopback transport delivers, as in tests/host_check.py).

    bridge_cudaq_check.py [--fusec PATH] [--targets nvidia,qpp-cpu] [--qiskit] [--dist-shots N]
                          [--examples N] [--omp-threads N] [--keep DIR] [--json FILE]

A target is NAME or NAME:OPTION, e.g. nvidia:fp64. --qiskit also runs the Qiskit bridge
(bridges/qiskit_sampler.py with Aer) through the two models, for comparison; the two limits, the
replay and the repeatability apply to it. OMP_NUM_THREADS is set to 1 in the target processes unless
--omp-threads says otherwise: the CPU simulators can start OpenMP threads even for these small
circuits, and on a busy machine such threads spend their time waiting for each other.

Duration: cudaq.run executes the kernel once per shot; a CUDA-Q target runs about 270,000 shots here
(228,800 in the two models), so its time is that number times its time per shot.

Needs: cudaq and numpy, a C compiler (for the stand-alone replay programs); the 'nvidia' target needs
a GPU that CUDA-Q can use; --qiskit needs qiskit and qiskit-aer. Prints two lines per target and
'bridge cudaq check: ... OK' at the end; exit status 1 on any failure.
"""
import argparse, json, math, os, re, subprocess, sys, tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
TICKS = {'syndrome_feedback': 120, 'vqe_spsa': 200}
OTHER_EXAMPLES = ('closed_loop', 'minimal', 'pair_readout', 'two_sites', 'deep_layers', 'phase_lock')
FEED = {'closed_loop': 'feat'}  # input-port buffer fed with the loopback stream (port 0)
REPEAT_TICKS = 20
PATHS_TICKS = 20
NOOPT_TICKS = 3
SEED = 5          # shots, as in tests/bridge_check.py
INIT_SEED = 1     # model state, as in tests/bridge_check.py
PATHS_MODEL = """\
model param_paths;
dt = 1*ms;
circuit mix on qpu {
  qubit[3] q;
  bit[3] c;
  input float[64] u;
  input float[64] w;
  input float[64] a;
  input float[64] bb;
  input array[float[64], 2] v;
  input float[64] unused;
  ry(u) q[0];
  ry(w) q[0];
  rx(2*a + 0.3) q[1];
  rz(0.5 - bb) q[1];
  rx(a) q[1];
  h q[2];
  p(v[0] - v[1]) q[2];
  h q[2];
  cx q[0], q[2];
  c = measure q;
}
circuit fixed on qpu {
  qubit[2] q;
  bit[2] c;
  h q[0];
  cx q[0], q[1];
  c = measure q;
}
state u[1] = 0.4;
state w[1] = 0.3;
state a[1] = 0.2;
state bb[1] = 0.1;
state v[2] = 0.5 + 0.7 * i;
state unused[1] = 7;
state hits[3] = 0;
loop {
  u += 0.011;
  w -= 0.007;
  a += 0.013;
  bb += 0.017;
  v += 0.01 * (i + 1);
  sample mix(u, w, a, bb, v, unused) shots 100 { r[3] = b[i]; }
  sample fixed() shots 50 { g[2] = b[i]; }
  hits = hits + r;
}
latency {
  site host, qpu;
  home host;
  link host -> qpu = 5*us;
  link qpu -> host = 5*us;
  cost sample mix = 50*us + 1*us * shots;
  cost sample fixed = 50*us + 1*us * shots;
  cost op = 1*ns;
  margin = 50*us;
}
budget tick <= 2*ms;
"""
# a circuit whose name the exported kernel uses as its Python name (see bridges/cudaq_sampler.py)
NAME_MODEL = """\
model names;
dt = 1*ms;
circuit {name} {{
  qubit[2] q;
  bit[2] c;
  input float[64] th;
  ry(th) q[0];
  cx q[0], q[1];
  c = measure q;
}}
state th[1] = 0.7;
loop {{
  m = sample {name}(th) shots 50;
}}
"""
NAMES = ('lambda', 'ry')


def ints(res):
    """cudaq.run results (per shot [c0, c1, ...]) as integers, bit b = c[b]."""
    return [sum(1 << b for b, v in enumerate(r) if v) for r in res]


def model_values(name, m, sample):
    """The values the model gives the circuit of `sample`, read from its own buffers."""
    if name == 'syndrome_feedback':
        return [m.buffer('alpha')[0]] + list(m.buffer('over')[:])
    return list(m.buffer('tp' if sample < 2 else 'tm')[:])


def exact_outcomes(fusec, source, circuit, p):
    """Exact distribution of the classical bits (index: bit b = c[b]) from 'fusec probs'."""
    cmd = [fusec, 'probs', source, '--circuit', circuit.name, '--inputs', ','.join(repr(float(v)) for v in p)]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f'fusec probs failed: {out.stderr.strip()}')
    probs = [float(x) for x in out.stdout.split()]
    if circuit.dynamic:
        return probs
    dist = [0.0] * (1 << circuit.nc)
    for x, pr in enumerate(probs):
        v = 0
        for b, q in enumerate(circuit.meas):
            if q >= 0 and (x >> q) & 1:
                v |= 1 << b
        dist[v] += pr
    return dist


def compare(outcomes, exact):
    """Largest deviation in standard errors (outcomes with an expected count above 5), outcomes of probability 0 seen."""
    n = len(outcomes)
    counts = {}
    for v in outcomes:
        counts[v] = counts.get(v, 0) + 1
    worst, zero = 0.0, []
    for v, pr in enumerate(exact):
        got = counts.get(v, 0) / n
        if pr < 1e-12:
            if got:
                zero.append(v)
        elif pr * n > 5:
            worst = max(worst, abs(got - pr) / math.sqrt(pr * (1 - pr) / n + 1e-18))
    return worst, zero


def watch(s):
    """Wrap s.run_kernel so that the parameters of the latest call can be read back."""
    seen = {}
    inner = s.run_kernel

    def run_kernel(kernel, p, n):
        seen['p'] = p
        return inner(kernel, p, n)
    s.run_kernel = run_kernel
    return seen


def replay(args, name, m, ticks, rec):
    """Write the slots and shots of a run as a record; play it in the stand-alone program of the model."""
    path = os.path.join(args.libdir, f"{args.one.replace(':', '_')}_{name}.fzrec")
    with open(path, 'w') as f:
        f.write(f'fzrec 1\nmodel {name}\nticks {ticks}\nseed {INIT_SEED}\nsamples {len(m.samples)}\n')
        for sid, sm in enumerate(m.samples):
            c = sm['circuit']
            f.write(f"sample {sid} circuit {c.index} shots {sm['shots']} nc {c.nc} nslots {sm['nslots']}\n")
        for k, sid, slots, shots in rec:
            f.write(f'S {k} {sid} ' + ' '.join(float(x).hex() for x in slots) + '\n')
            f.write(f'B {k} {sid} ' + ' '.join(shots) + '\n')
    cmd = [os.path.join(args.libdir, name + '_replay'), '--ticks', str(ticks), '--seed', str(INIT_SEED), '--opt', 'file=' + path, '--opt', 'check-slots=1']
    out = subprocess.run(cmd, capture_output=True, text=True)
    chk = re.search(r'state checksum\s+([0-9a-f]+)', out.stdout)
    mis = re.search(r'replay \((\d+) block\(s\) played; slot mismatches (\d+)\)', out.stdout)
    if out.returncode != 0 or not chk or not mis:
        raise RuntimeError(f'replay of {name} failed: {(out.stdout + out.stderr).strip()[-300:]}')
    return {'checksum': chk.group(1), 'blocks': int(mis.group(1)), 'slot_mismatches': int(mis.group(2))}


def child_paths(args, fz_host, make, res):
    """The generated model: slots that are not one parameter each."""
    source = os.path.join(args.libdir, 'param_paths.fz')
    m = fz_host.Model(os.path.join(args.libdir, 'param_paths.so'))
    m.init(INIT_SEED)
    s = make(m, source)
    seen = watch(s)
    st = {'worst': 0.0, 'none': True, 'last': None}

    def sampler(k, sample, circuit, slots, n):
        seen.pop('p', None)
        out = s(k, sample, circuit, slots, n)
        if circuit.name == 'mix':
            p = seen['p']
            u, w, a, bb, unused = (m.buffer(x)[0] for x in ('u', 'w', 'a', 'bb', 'unused'))
            v = list(m.buffer('v')[:])
            diffs = [p[2] - a, p[3] - bb, (p[0] + p[1]) - (u + w), (p[4] - p[5]) - (v[0] - v[1])]
            st['worst'] = max([st['worst']] + [abs(d) for d in diffs])
            st['last'] = (circuit, list(p), [u, w, a, bb] + v + [unused])
        else:
            st['none'] = st['none'] and seen['p'] is None
        return out
    for k in range(PATHS_TICKS):
        m.tick(k, sampler)
    circuit, p, true = st['last']
    kc = next(kc for kc in s.kernels.values() if kc.circuit.name == 'mix')
    worst_z, zero = compare(ints(s.run_kernel(kc.kernel, p, args.dist_shots)), exact_outcomes(args.fusec, source, circuit, true))
    kf = next(kc for kc in s.kernels.values() if kc.circuit.name == 'fixed')
    fixed = sorted(set(ints(s.run_kernel(kf.kernel, None, 200))))
    res['paths'] = {'param_worst': st['worst'], 'slot_worst': s.max_slot_error, 'no_params': st['none'], 'dist_worst': worst_z,
                    'dist_zero': zero, 'fixed_outcomes': fixed, 'solved_together': len(kc.rest), 'calls': s.calls}


def child_examples(args, fz_host, make, res):
    """The other example models: N ticks through the bridge, then the replay check."""
    import fzir_run  # noqa: E402  (tools/: the loopback input stream)
    out = {}
    for name in OTHER_EXAMPLES:
        m = fz_host.Model(os.path.join(args.libdir, name + '.so'))
        m.init(INIT_SEED)
        s = make(m, os.path.join(ROOT, 'examples', name + '.fz'))
        rec = []

        def sampler(k, sample, circuit, slots, n, s=s, rec=rec):
            o = s(k, sample, circuit, slots, n)
            rec.append((k, sample, list(slots), [x if isinstance(x, str) else format(x, f'0{circuit.nc}b') for x in o]))
            return o
        ports = fzir_run.Ports(INIT_SEED)
        for k in range(args.examples):
            if name in FEED:
                buf = m.buffer(FEED[name])
                tmp = [0.0] * len(buf)
                ports.recv(0, tmp, len(buf))
                buf[:] = tmp
            m.tick(k, sampler)
        rp = replay(args, name, m, args.examples, rec)
        out[name] = {'checksum': f'{m.checksum():016x}', 'replay': rp, 'calls': len(rec),
                     'qubits': max(c.nq for c in m.circuits), 'dynamic': any(c.dynamic for c in m.circuits)}
    res['examples'] = out


def child_refusals(args, fz_host, cudaq_sampler, make, res):
    """--no-opt with no_opt=True runs; the cases the bridge must refuse are refused."""
    ex = os.path.join(ROOT, 'examples')
    m = fz_host.Model(os.path.join(args.libdir, 'vqe_spsa_noopt.so'))
    m.init(INIT_SEED)
    s = make(m, os.path.join(ex, 'vqe_spsa.fz'), no_opt=True)
    seen = watch(s)
    worst = [0.0]

    def sampler(k, sample, circuit, slots, n):
        seen.pop('p', None)
        out = s(k, sample, circuit, slots, n)
        worst[0] = max([worst[0]] + [abs(a - b) for a, b in zip(seen['p'], model_values('vqe_spsa', m, sample))])
        return out
    for k in range(NOOPT_TICKS):
        m.tick(k, sampler)
    res['noopt'] = {'calls': s.calls, 'param_worst': worst[0], 'const_ops': sum(1 for c in m.circuits for op in c.ops if 'angle' in op)}

    cases = []

    def expect(label, fn, words):
        try:
            fn()
        except (RuntimeError, ValueError) as e:
            cases.append({'case': label, 'ok': all(w in str(e) for w in words), 'how': 'refused: ' + str(e)[:200]})
            return
        cases.append({'case': label, 'ok': False, 'how': 'accepted'})
    expect('the .fz of another model', lambda: make(fz_host.Model(os.path.join(args.libdir, 'vqe_spsa.so')),
                                                    os.path.join(ex, 'syndrome_feedback.fz')), ['is model'])
    expect('a library built with --no-opt, no_opt not given', lambda: make(fz_host.Model(os.path.join(args.libdir, 'vqe_spsa_noopt.so')),
                                                                        os.path.join(ex, 'vqe_spsa.fz')), ['different frozen circuits'])
    expect("target 'tensornet'", lambda: cudaq_sampler.set_target('tensornet'), ['not accepted'])
    expect("target 'qpp-cpu' with option 'fp64'", lambda: cudaq_sampler.set_target('qpp-cpu', 'fp64'), ['not accepted'])
    for nm in NAMES:
        mm = fz_host.Model(os.path.join(args.libdir, f'names_{nm}.so'))
        try:
            sn = make(mm, os.path.join(args.libdir, f'names_{nm}.fz'))
        except RuntimeError as e:
            cases.append({'case': f'circuit named {nm!r}', 'ok': f'circuit {nm!r}' in str(e) and 'rename the circuit' in str(e),
                          'how': 'refused: ' + str(e)[:200]})
            continue
        kn = next(iter(sn.kernels.values()))
        got = sorted(set(ints(sn.run_kernel(kn.kernel, [0.7], 200))))
        cases.append({'case': f'circuit named {nm!r}', 'ok': set(got) <= {0, 3}, 'how': f'accepted; outcomes {got}'})
    res['refusals'] = cases


def child(args):
    """Run the models on one target; print one line 'RESULT {json}'."""
    sys.path.insert(0, os.path.join(ROOT, 'tools'))
    sys.path.insert(0, os.path.join(ROOT, 'bridges'))
    import fz_host  # noqa: E402
    target, _, option = args.one.partition(':')
    res = {'target': args.one}
    cq = target != 'qiskit'
    if cq:
        import cudaq_sampler  # noqa: E402

        def make(m, source, **kw):
            return cudaq_sampler.Sampler(m, source, target=target, target_option=option or None, seed=SEED, fusec=args.fusec, **kw)
    else:
        import qiskit_sampler  # noqa: E402

        def make(m, source):
            return qiskit_sampler.Sampler(m, seed=SEED, method='aer')
        res['label'] = 'qiskit-aer (CPU)'
    worst_param, calls, shots, picked, samplers = 0.0, 0, 0, {}, []
    res['replay'] = {}
    for name, ticks in TICKS.items():
        source = os.path.join(ROOT, 'examples', name + '.fz')
        m = fz_host.Model(os.path.join(args.libdir, name + '.so'))
        m.init(INIT_SEED)
        s = make(m, source)
        seen = {}
        if cq:
            res['label'] = f'{s.target_name} ({s.precision}, simulator {cudaq_sampler.cudaq.get_target().simulator})'
            seen = watch(s)
            samplers.append(s)
        rec = []

        def sampler(k, sample, circuit, slots, n, s=s, m=m, name=name, source=source, seen=seen, rec=rec):
            nonlocal worst_param, calls, shots
            seen.pop('p', None)
            out = s(k, sample, circuit, slots, n)
            calls += 1
            shots += n
            rec.append((k, sample, list(slots), [o if isinstance(o, str) else format(o, f'0{circuit.nc}b') for o in out]))
            if cq:
                want = model_values(name, m, sample)
                got = seen['p'] or []
                if len(got) != len(want):
                    raise RuntimeError(f'{name} tick {k} sample {sample}: {len(got)} parameters, the model gives {len(want)} values')
                worst_param = max([worst_param] + [abs(a - b) for a, b in zip(got, want)])
                entry = picked.setdefault(circuit.name, {'source': source, 'circuit': circuit, 'sampler': s, 'first': list(got)})
                entry['last'] = list(got)
            return out
        if name == 'syndrome_feedback':
            start = max(abs(m.buffer('err')[i] - m.buffer('comp')[i]) for i in range(3))
            rates = []
            for k in range(ticks):
                m.tick(k, sampler)
                rates.append(m.buffer('lerr')[0])
            res['residual_start'] = start
            res['residual'] = max(abs(m.buffer('err')[i] - m.buffer('comp')[i]) for i in range(3))
            res['logical_first10'] = sum(rates[:10]) / 10
            res['logical_last60'] = sum(rates[-60:]) / 60
            res['logical_running'] = m.buffer('logical')[0]
        else:
            for k in range(ticks):
                m.tick(k, sampler)
            res['energy'] = m.buffer('energy')[0]
        res['checksum_' + name] = f'{m.checksum():016x}'
        res['replay'][name] = replay(args, name, m, ticks, rec)
        if name == 'syndrome_feedback':
            ends = []  # repeatability: two short runs with the same seeds, each with a new sampler
            for _ in range(2):
                m.init(INIT_SEED)
                r = make(m, source)
                for k in range(REPEAT_TICKS):
                    m.tick(k, r)
                ends.append(f'{m.checksum():016x}')
            res['repeat'] = ends
    res['calls'], res['shots'] = calls, shots
    if cq:
        res['param_worst'] = worst_param
        res['slot_worst'] = max(s.max_slot_error for s in samplers)
        worst_z, zero_hits, checked = 0.0, [], 0
        for cname, info in picked.items():  # distributions at the first and the last call of each circuit
            s = info['sampler']
            kernel = next(kc.kernel for kc in s.kernels.values() if kc.circuit.name == cname)
            for which in ('first', 'last'):
                z, zero = compare(ints(s.run_kernel(kernel, info[which], args.dist_shots)),
                                  exact_outcomes(args.fusec, info['source'], info['circuit'], info[which]))
                worst_z = max(worst_z, z)
                zero_hits += [f'{cname} {which}: outcome {v} has probability 0 but appeared' for v in zero]
                checked += 1
        res['dist_worst'], res['dist_zero'], res['dist_calls'] = worst_z, zero_hits, checked
        child_paths(args, fz_host, make, res)
        child_refusals(args, fz_host, cudaq_sampler, make, res)
    if args.examples:
        child_examples(args, fz_host, make, res)
    print('RESULT ' + json.dumps(res), flush=True)


def report(r, dist_shots):
    """Two lines for a target, and the list of what failed."""
    problems = [] if r['residual'] < 0.12 else ['compensation NOT learned']
    problems += [] if r['energy'] < -4.5 else ['optimiser did NOT descend']
    line1 = (f"{r['label']}: residual {r['residual_start']:.2f} -> {r['residual']:.3f} rad, logical error rate {r['logical_first10']:.4f} "
             f"(first 10 ticks) -> {r['logical_last60']:.4f} (last 60 ticks; running estimate {r['logical_running']:.4f}), "
             f"energy {r['energy']:.2f}; {r['calls']} circuit executions, {r['shots']} shots; "
             f"checksums {r['checksum_syndrome_feedback']} {r['checksum_vqe_spsa']}")
    rp = r['replay']
    same = all(rp[n]['checksum'] == r['checksum_' + n] and rp[n]['slot_mismatches'] == 0 and rp[n]['blocks'] > 0 for n in TICKS)
    checks = [f"replay in the stand-alone programs: {'same states, slots identical' if same else 'DIFFERENT'} "
              f"({' + '.join(str(rp[n]['blocks']) for n in TICKS)} blocks)"]
    if not same:
        problems.append('replay differs: ' + ', '.join(f"{n} {rp[n]['checksum']} vs {r['checksum_' + n]}, {rp[n]['slot_mismatches']} slot mismatches" for n in TICKS))
    checks.append(f"repeat: {'same state' if r['repeat'][0] == r['repeat'][1] else 'DIFFERENT'}")
    if r['repeat'][0] != r['repeat'][1]:
        problems.append(f"repeat runs differ ({r['repeat'][0]} vs {r['repeat'][1]})")
    if 'param_worst' in r:
        checks.append(f"parameters = model values (largest difference {r['param_worst']:.1e}, slot difference {r['slot_worst']:.1e} rad)")
        checks.append(f"distributions within {r['dist_worst']:.2f} standard errors ({r['dist_calls']} calls x {dist_shots} shots)")
        if r['param_worst'] > 1e-12:
            problems.append('parameters differ from the model values')
        if r['dist_worst'] > 6 or r['dist_zero']:
            problems.append('distribution check failed: ' + '; '.join(r['dist_zero'][:2] or [f"{r['dist_worst']:.1f} standard errors"]))
        p = r['paths']
        checks.append(f"general slots: determined parameters = model values (largest difference {p['param_worst']:.1e}, slot difference "
                      f"{p['slot_worst']:.1e} rad, {p['solved_together']} parameters solved together), distribution within {p['dist_worst']:.2f} "
                      f"standard errors, kernel without parameters: outcomes {p['fixed_outcomes']}")
        if p['param_worst'] > 1e-12 or p['slot_worst'] > 1e-12:
            problems.append('general slots: parameters do not reproduce the slots')
        if p['dist_worst'] > 6 or p['dist_zero']:
            problems.append(f"general slots: distribution check failed ({p['dist_worst']:.1f} standard errors, zero-probability outcomes {p['dist_zero']})")
        if not p['no_params'] or p['fixed_outcomes'] != [0, 3]:
            problems.append(f"general slots: kernel without parameters ran wrongly (outcomes {p['fixed_outcomes']})")
        n = r['noopt']
        checks.append(f"--no-opt: {n['calls']} calls, {n['const_ops']} fixed-angle operations, parameters = model values (largest difference {n['param_worst']:.1e})")
        if n['param_worst'] > 1e-12 or n['calls'] != 4 * NOOPT_TICKS:
            problems.append('--no-opt run wrong')
        bad = [c for c in r['refusals'] if not c['ok']]
        cases = ', '.join(c['case'] + ('' if c['how'].startswith('refused') else ' (' + c['how'] + ')') for c in r['refusals'])
        checks.append(f"refusals: {len(r['refusals']) - len(bad)} of {len(r['refusals'])} as expected ({cases})")
        problems += [f"{c['case']}: {c['how']}" for c in bad]
    if 'examples' in r:
        ex = r['examples']
        wrong = [n for n, e in ex.items() if e['replay']['checksum'] != e['checksum'] or e['replay']['slot_mismatches'] or not e['replay']['blocks']]
        names = ', '.join('%s (%d qubits%s)' % (n, e['qubits'], ', dynamic' if e['dynamic'] else '') for n, e in ex.items())
        checks.append(f"other examples {names}: {sum(e['calls'] for e in ex.values())} executions, replay "
                      f"{'same states, slots identical' if not wrong else 'DIFFERENT for ' + ', '.join(wrong)}")
        if wrong:
            problems.append('other examples: replay differs for ' + ', '.join(wrong))
    return line1, '  ' + '; '.join(checks), problems


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--fusec', default=os.path.join(ROOT, 'fusec'))
    ap.add_argument('--targets', default='nvidia,qpp-cpu', help='comma-separated: nvidia, nvidia:fp64, qpp-cpu')
    ap.add_argument('--qiskit', action='store_true', help='also run the Qiskit bridge, for comparison')
    ap.add_argument('--dist-shots', type=int, default=4000)
    ap.add_argument('--examples', type=int, default=0, help='also drive the other example models this many ticks each (0: off)')
    ap.add_argument('--omp-threads', default='1', help="OMP_NUM_THREADS for the target processes ('' keeps the environment)")
    ap.add_argument('--keep', help='build into this directory and keep it (default: a temporary directory)')
    ap.add_argument('--json', help='write all results to this file')
    ap.add_argument('--one', help=argparse.SUPPRESS)
    ap.add_argument('--libdir', help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.one:
        child(args)
        return 0
    targets = [t for t in args.targets.split(',') if t] + (['qiskit'] if args.qiskit else [])
    tmp = None
    if args.keep:
        os.makedirs(args.keep, exist_ok=True)
        libdir = os.path.abspath(args.keep)
    else:
        tmp = tempfile.TemporaryDirectory(prefix='fz_bridge_')
        libdir = tmp.name
    with open(os.path.join(libdir, 'param_paths.fz'), 'w') as f:
        f.write(PATHS_MODEL)
    for nm in NAMES:
        with open(os.path.join(libdir, f'names_{nm}.fz'), 'w') as f:
            f.write(NAME_MODEL.format(name=nm))
    ex = os.path.join(ROOT, 'examples')
    builds = [(os.path.join(ex, n + '.fz'), n + '.so', ['--lib']) for n in TICKS]
    builds += [(os.path.join(ex, n + '.fz'), n + '_replay', ['--backend', 'replay']) for n in TICKS]
    builds += [(os.path.join(ex, 'vqe_spsa.fz'), 'vqe_spsa_noopt.so', ['--lib', '--no-opt']),
               (os.path.join(libdir, 'param_paths.fz'), 'param_paths.so', ['--lib'])]
    builds += [(os.path.join(libdir, f'names_{nm}.fz'), f'names_{nm}.so', ['--lib']) for nm in NAMES]
    if args.examples:
        builds += [(os.path.join(ex, n + '.fz'), n + suffix, opts) for n in OTHER_EXAMPLES
                   for suffix, opts in (('.so', ['--lib']), ('_replay', ['--backend', 'replay']))]
    for src, out_name, opts in builds:
        out = subprocess.run([args.fusec, 'build', src, *opts, '-o', os.path.join(libdir, out_name)], capture_output=True, text=True)
        if out.returncode != 0:
            print(f'FAIL: fusec build {" ".join(opts)} {src}: {out.stderr.strip()[-300:]}')
            return 1
    env = dict(os.environ)
    if args.omp_threads:
        env['OMP_NUM_THREADS'] = args.omp_threads
    failures, results = 0, []
    for t in targets:
        cmd = [sys.executable, os.path.abspath(__file__), '--one', t, '--libdir', libdir, '--fusec', args.fusec, '--dist-shots', str(args.dist_shots),
               '--examples', str(args.examples)]
        out = subprocess.run(cmd, capture_output=True, text=True, env=env)
        # CUDA-Q may leave a terminal colour code on stdout without a newline, so the marker is searched for
        line = next((ln[ln.find('RESULT {') + 7:] for ln in out.stdout.splitlines() if 'RESULT {' in ln), None)
        if out.returncode != 0 or line is None:
            failures += 1
            err = [ln for ln in out.stderr.splitlines() if ln.strip() and 'Warning' not in ln][-3:]
            print(f'FAIL {t}: the target process failed (exit {out.returncode}): {" | ".join(err) or "no result line"}')
            continue
        r = json.loads(line)
        results.append(r)
        line1, line2, problems = report(r, args.dist_shots)
        print(('FAIL ' if problems else '') + line1 + (' -- ' + ', '.join(problems) if problems else ''))
        print(line2)
        failures += bool(problems)
    cq = [r for r in results if r['target'] != 'qiskit']
    if len(cq) > 1:
        same = len({(r['checksum_syndrome_feedback'], r['checksum_vqe_spsa']) for r in cq}) == 1
        print(f"CUDA-Q targets {', '.join(r['target'] for r in cq)}: " +
              ('the same shots (identical state checksums of both models)' if same else 'different shots (state checksums differ)'))
    if args.json:
        with open(args.json, 'w') as f:
            json.dump(results, f, indent=1)
    if failures:
        print(f'bridge cudaq check: {failures} of {len(targets)} targets FAILED')
        return 1
    print(f'bridge cudaq check: {len(targets)} targets ({", ".join(targets)}): OK')
    return 0


if __name__ == '__main__':
    sys.exit(main())
