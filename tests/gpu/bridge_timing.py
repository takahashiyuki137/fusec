#!/usr/bin/env python3
"""Per-tick wall time of the Python-driven loop (tools/fz_host.py and a bridge) against the fused program.

For each model (default: examples/syndrome_feedback.fz and examples/vqe_spsa.fz) it measures, every
mode in its own process:
  cudaq-nvidia       library form with bridges/cudaq_sampler.py, CUDA-Q target 'nvidia' (GPU, fp32)
  cudaq-nvidia-fp64  the same in double precision (not in the default list)
  cudaq-cpu          library form with bridges/cudaq_sampler.py, CUDA-Q target 'qpp-cpu'
  aer                library form with bridges/qiskit_sampler.py, AerSimulator on the CPU
  fused              the stand-alone program of the same model (sim backend: the state-vector simulator
                     linked into the program), for reference
  fused-null         the stand-alone program with the null backend (no quantum computation: the
                     classical side alone)
In the Python-driven modes every measured tick records the wall time of m.tick(k, sampler), the time
inside the quantum-side call (Sampler.run_kernel: the seed and cudaq.run; Sampler.run_bound:
AerSimulator.run(...).result() and its memory) and the time inside the whole sampler call, which adds
the bridge's own work (parameters from the slot values and the conversion of the shots, or the
parameter assignment). Reported: median, p99 and max of the tick time [us]; the median per tick of
the quantum-side time; the shares of the total time spent in the quantum-side call, in the rest of the
bridge and outside the sampler (fz_host and the compiled library); involuntary context switches
during the measured ticks. The fused modes report the program's own 'tick time' line, measured by
the program around its tick function. Before each model the load average is printed, and the GPU's
utilisation, memory in use, clock and performance state when nvidia-smi is there, to show whether the
machine was quiet; the load average is printed again after the model.

    bridge_timing.py [--models syndrome_feedback,vqe_spsa] [--modes cudaq-nvidia,cudaq-cpu,aer,fused,fused-null]
                     [--ticks N] [--warmup N] [--fused-ticks N] [--repeat N] [--cpu LIST]
                     [--omp-threads N] [--fusec PATH] [--keep DIR] [--json FILE]

--cpu pins every measured process to the listed CPUs (sched_setaffinity before anything is imported, so
the threads of the simulators inherit it; the stand-alone program gets --cpu with the first one).
Without --cpu nothing is pinned. --omp-threads sets OMP_NUM_THREADS for the measured processes (default
1, as in bridge_cudaq_check.py; '' keeps the environment). The first --warmup ticks run but are not
measured; the bridge has already compiled and run every kernel once when the sampler was made. The
timers add four clock reads and two Python calls per sample statement to the measured tick. Shots and
seeds are those of tests/bridge_check.py. Run it on a quiet machine: numbers taken while other work
runs mean nothing.

Duration: cudaq.run executes the kernel once per shot, so a cudaq mode takes about (warmup + ticks) x
(shots per tick) x (time per shot on that target): 320 x 200 shots for syndrome_feedback and
320 x 1024 for vqe_spsa with the defaults. Time a short run (--ticks 20) first.

Needs: cudaq for the cudaq modes, qiskit and qiskit-aer for aer, numpy, a C compiler for the fused
modes. Prints one line per model and mode and 'bridge timing: ... OK' when every measurement ran;
exit status 1 otherwise.
"""
import argparse, json, math, os, re, resource, shutil, statistics, subprocess, sys, tempfile, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
MODES = ('cudaq-nvidia', 'cudaq-nvidia-fp64', 'cudaq-cpu', 'aer', 'fused', 'fused-null')
DEFAULT_MODES = 'cudaq-nvidia,cudaq-cpu,aer,fused,fused-null'
MODELS = ('syndrome_feedback', 'vqe_spsa')
SEED = 5          # shots, as in tests/bridge_check.py
INIT_SEED = 1     # model state


def pct(xs, q):
    """Nearest-rank percentile."""
    s = sorted(xs)
    return s[max(0, min(len(s) - 1, math.ceil(q * len(s)) - 1))]


def gpu_state():
    """Utilisation, memory in use, clock and performance state of the GPU (nvidia-smi), or None."""
    smi = shutil.which('nvidia-smi')
    if not smi:
        return None
    out = subprocess.run([smi, '--query-gpu=utilization.gpu,memory.used,clocks.sm,pstate', '--format=csv,noheader'],
                         capture_output=True, text=True)
    return out.stdout.strip().replace('\n', ' | ') if out.returncode == 0 else None


def child(args):
    """Run one Python-driven mode; print one line 'RESULT {json}'."""
    if args.cpu:
        os.sched_setaffinity(0, {int(c) for c in args.cpu.split(',')})
    sys.path.insert(0, os.path.join(ROOT, 'tools'))
    sys.path.insert(0, os.path.join(ROOT, 'bridges'))
    import fz_host  # noqa: E402
    source = os.path.join(ROOT, 'examples', args.model + '.fz')
    m = fz_host.Model(os.path.join(args.libdir, args.model + '.so'))
    m.init(INIT_SEED)
    if args.one.startswith('cudaq'):
        import cudaq_sampler  # noqa: E402
        target = 'qpp-cpu' if args.one == 'cudaq-cpu' else 'nvidia'
        s = cudaq_sampler.Sampler(m, source, target=target, target_option='fp64' if args.one == 'cudaq-nvidia-fp64' else None,
                                  seed=SEED, fusec=args.fusec)
        label, attr = f'{s.target_name} ({s.precision})', 'run_kernel'
    else:
        import qiskit_sampler  # noqa: E402
        s = qiskit_sampler.Sampler(m, seed=SEED, method='aer')
        label, attr = 'qiskit-aer (CPU)', 'run_bound'
    clock = time.perf_counter_ns
    acc = [0, 0, 0]  # quantum-side call, whole sampler call (ns, this tick), calls
    inner = getattr(s, attr)

    def quantum(*a):
        t0 = clock()
        r = inner(*a)
        acc[0] += clock() - t0
        return r
    setattr(s, attr, quantum)

    def sampler(k, sample, circuit, slots, n):
        t0 = clock()
        r = s(k, sample, circuit, slots, n)
        acc[1] += clock() - t0
        acc[2] += 1
        return r
    for k in range(args.warmup):
        m.tick(k, sampler)
    tick, qt, bt = [], [], []
    acc[2] = 0
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    for k in range(args.warmup, args.warmup + args.ticks):
        acc[0] = acc[1] = 0
        t0 = clock()
        m.tick(k, sampler)
        tick.append(clock() - t0)
        qt.append(acc[0])
        bt.append(acc[1])
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    total = sum(tick)
    us = [t / 1000 for t in tick]
    res = {'model': args.model, 'mode': args.one, 'label': label, 'ticks': args.ticks, 'warmup': args.warmup,
           'calls_per_tick': acc[2] / args.ticks,
           'median': statistics.median(us), 'p99': pct(us, 0.99), 'max': max(us), 'min': min(us),
           'quantum_median': statistics.median(qt) / 1000, 'quantum_share': sum(qt) / total,
           'bridge_share': (sum(bt) - sum(qt)) / total, 'rest_share': 1 - sum(bt) / total,
           'involuntary': ru1.ru_nivcsw - ru0.ru_nivcsw, 'affinity': sorted(os.sched_getaffinity(0)),
           'checksum': f'{m.checksum():016x}'}
    if args.raw:
        res['tick_us'], res['quantum_us'], res['sampler_us'] = us, [t / 1000 for t in qt], [t / 1000 for t in bt]
    print('RESULT ' + json.dumps(res), flush=True)


FIELD = re.compile(r'tick time \[us\]\s+min ([0-9.]+)\s+p50 ([0-9.]+)\s+p99 ([0-9.]+)\s+p99\.9 ([0-9.]+)\s+max ([0-9.]+)\s+mean ([0-9.]+)')


def fused(args, model, prog, mode):
    cmd = [prog, '--ticks', str(args.fused_ticks), '--seed', str(INIT_SEED)]
    if args.cpu:
        cmd += ['--cpu', args.cpu.split(',')[0]]
    out = subprocess.run(cmd, capture_output=True, text=True)
    f = FIELD.search(out.stdout)
    if out.returncode != 0 or not f:
        raise RuntimeError(f'{model} {mode}: {" ".join(cmd)} failed: {(out.stdout + out.stderr).strip()[-300:]}')
    vals = [float(x) for x in f.groups()]
    inv = re.search(r'involuntary switches (\d+)', out.stdout)
    chk = re.search(r'state checksum\s+([0-9a-f]+)', out.stdout)
    pin = re.search(r'cpu pin: ([^;]+);', out.stdout)
    return {'model': model, 'mode': mode, 'label': 'fused program, ' + ('sim backend' if mode == 'fused' else 'null backend'),
            'ticks': args.fused_ticks, 'min': vals[0], 'median': vals[1], 'p99': vals[2], 'p999': vals[3], 'max': vals[4], 'mean': vals[5],
            'involuntary': int(inv.group(1)) if inv else None, 'checksum': chk.group(1) if chk else None,
            'pin': pin.group(1) if pin else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--models', default=','.join(MODELS), help='comma-separated: ' + ', '.join(MODELS))
    ap.add_argument('--modes', default=DEFAULT_MODES, help='comma-separated: ' + ', '.join(MODES))
    ap.add_argument('--ticks', type=int, default=300, help='measured ticks of the Python-driven loop')
    ap.add_argument('--warmup', type=int, default=20, help='ticks run before measuring (Python-driven loop)')
    ap.add_argument('--fused-ticks', type=int, default=20000, help='ticks of the stand-alone program')
    ap.add_argument('--repeat', type=int, default=1, help='measure every mode this many times (separate processes)')
    ap.add_argument('--cpu', default='', help='comma-separated CPUs to pin the measured processes to')
    ap.add_argument('--omp-threads', default='1')
    ap.add_argument('--fusec', default=os.path.join(ROOT, 'fusec'))
    ap.add_argument('--keep', help='build into this directory and keep it (default: a temporary directory)')
    ap.add_argument('--json', help='write the results, with the per-tick times, to this file')
    ap.add_argument('--one', help=argparse.SUPPRESS)
    ap.add_argument('--model', help=argparse.SUPPRESS)
    ap.add_argument('--libdir', help=argparse.SUPPRESS)
    ap.add_argument('--raw', action='store_true', help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.one:
        child(args)
        return 0
    models = [x for x in args.models.split(',') if x]
    modes = [x for x in args.modes.split(',') if x]
    for x in models:
        if x not in MODELS:
            ap.error(f'unknown model {x!r} (choose from {", ".join(MODELS)})')
    for x in modes:
        if x not in MODES:
            ap.error(f'unknown mode {x!r} (choose from {", ".join(MODES)})')
    if args.ticks < 1 or args.fused_ticks < 1 or args.repeat < 1 or args.warmup < 0:
        ap.error('--ticks, --fused-ticks and --repeat must be at least 1, --warmup at least 0')
    tmp = None
    if args.keep:
        os.makedirs(args.keep, exist_ok=True)
        libdir = os.path.abspath(args.keep)
    else:
        tmp = tempfile.TemporaryDirectory(prefix='fz_timing_')
        libdir = tmp.name
    env = dict(os.environ)
    if args.omp_threads:
        env['OMP_NUM_THREADS'] = args.omp_threads
    results, failures, conditions = [], 0, {}
    for model in models:
        source = os.path.join(ROOT, 'examples', model + '.fz')
        builds = [(model + '.so', ['--lib']), (model + '_sim', []), (model + '_null', ['--backend', 'null'])]
        for name, opts in builds:
            out = subprocess.run([args.fusec, 'build', source, *opts, '-o', os.path.join(libdir, name)], capture_output=True, text=True)
            if out.returncode != 0:
                print(f'FAIL: fusec build {model} {" ".join(opts)}: {out.stderr.strip()}')
                return 1
        load0, gpu0 = os.getloadavg(), gpu_state()
        print(f'{model}  before: load average (1, 5, 15 min) {load0[0]:.2f} {load0[1]:.2f} {load0[2]:.2f}' +
              (f'; GPU utilisation, memory used, clock, state: {gpu0}' if gpu0 else ''))
        for rep in range(args.repeat):
            for mode in modes:
                try:
                    if mode.startswith('fused'):
                        r = fused(args, model, os.path.join(libdir, model + ('_sim' if mode == 'fused' else '_null')), mode)
                    else:
                        cmd = [sys.executable, os.path.abspath(__file__), '--one', mode, '--libdir', libdir, '--model', model,
                               '--ticks', str(args.ticks), '--warmup', str(args.warmup), '--fusec', args.fusec]
                        cmd += (['--cpu', args.cpu] if args.cpu else []) + (['--raw'] if args.json else [])
                        out = subprocess.run(cmd, capture_output=True, text=True, env=env)
                        line = next((ln[ln.find('RESULT {') + 7:] for ln in out.stdout.splitlines() if 'RESULT {' in ln), None)
                        if out.returncode != 0 or line is None:
                            err = [ln for ln in out.stderr.splitlines() if ln.strip() and 'Warning' not in ln][-3:]
                            raise RuntimeError(f'{model} {mode}: the measuring process failed (exit {out.returncode}): '
                                               f'{" | ".join(err) or "no result line"}')
                        r = json.loads(line)
                except RuntimeError as e:
                    failures += 1
                    print(f'FAIL {e}')
                    continue
                r['repeat'] = rep
                results.append(r)
                if mode.startswith('fused'):
                    print(f"{model}  {r['label']:28s} {r['ticks']} ticks: tick median {r['median']:.1f} us, p99 {r['p99']:.1f}, "
                          f"p99.9 {r['p999']:.1f}, max {r['max']:.1f}; involuntary switches {r['involuntary']}; cpu pin: {r['pin']}")
                else:
                    print(f"{model}  {r['label']:28s} {r['ticks']} ticks (after {r['warmup']}), {r['calls_per_tick']:g} calls per tick: "
                          f"tick median {r['median']:.1f} us, p99 {r['p99']:.1f}, max {r['max']:.1f}; quantum-side call "
                          f"{r['quantum_median']:.1f} us per tick (median), share {100 * r['quantum_share']:.1f}%, rest of the bridge "
                          f"{100 * r['bridge_share']:.1f}%, outside the sampler {100 * r['rest_share']:.1f}%; involuntary switches "
                          f"{r['involuntary']}; cpus {','.join(str(c) for c in r['affinity'])}")
        load1 = os.getloadavg()
        conditions[model] = {'load_before': load0, 'load_after': load1, 'gpu_before': gpu0}
        print(f'{model}  after: load average (1, 5, 15 min) {load1[0]:.2f} {load1[1]:.2f} {load1[2]:.2f}')
    if args.json:
        with open(args.json, 'w') as f:
            json.dump({'models': models, 'modes': modes, 'cpu': args.cpu, 'omp_threads': args.omp_threads, 'ticks': args.ticks,
                       'warmup': args.warmup, 'fused_ticks': args.fused_ticks, 'repeat': args.repeat, 'conditions': conditions,
                       'results': results}, f, indent=1)
    if failures:
        print(f'bridge timing: {failures} measurements FAILED')
        return 1
    print(f'bridge timing: {len(results)} measurements: OK')
    return 0


if __name__ == '__main__':
    sys.exit(main())
