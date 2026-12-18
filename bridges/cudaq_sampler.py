"""Use CUDA-Q as the quantum side of a fusec model built with --lib.

    import fz_host, cudaq_sampler
    m = fz_host.Model('./syndrome_feedback.so')
    sampler = cudaq_sampler.Sampler(m, 'examples/syndrome_feedback.fz', target='qpp-cpu', seed=7)
    m.init(1)
    for k in range(100):
        m.tick(k, sampler)

The kernels are the ones 'fusec export --format cudaq' writes, so the sampler
needs the .fz file the library was built from (and --no-opt if the library was
built with it). Each frozen circuit is exported once into a temporary
directory and imported from there (CUDA-Q reads the source of a kernel, so it
has to be a file). For every sample statement the sampler calls
cudaq.run(kernel, p, shots_count=shots); CUDA-Q executes the kernel once per
shot and returns the classical bits [c0, c1, ...] of each shot, which are
handed to the library as integers (bit b is c[b]).

The library hands over slot values (the angles of the frozen circuit); the
exported kernel takes the circuit parameters p and computes the angles itself.
Every slot is an affine function of the parameters (docs/IR.md). The sampler
reads these functions from 'fusec ir --json', solves them for p on every call,
evaluates them again and stops if an angle differs from its slot value by more
than 1e-9 rad (relative to the angle when it is larger than 1); the largest
difference seen is kept in max_slot_error.

Before the first call the sampler checks that the library and the IR describe
the same frozen circuits (model name, qubits, classical bits, slots,
operations) and that each exported kernel lists the circuit parameters in the
order of the IR, so a library built from another model or with other options
is refused. Each kernel is then compiled and run for one shot (not counted, not
seeded). A circuit that 'fusec export --format cudaq' cannot turn into a
working kernel is refused here with the reason: fusec 0.3.0 uses the circuit
name as the kernel's Python name, so a name that is a Python keyword, or the
name of a gate or function the kernel calls (ry, x, mz, reset, bool, ...),
gives a kernel that cannot be imported or compiled.

Only two local simulators of CUDA-Q are accepted: 'qpp-cpu' (CPU, double
precision) and 'nvidia' (GPU, single precision, or double precision with
target_option='fp64'). Without a target the current one is kept if it is one of
the two. The target and the random seed are process-wide settings of CUDA-Q: a
sampler made later with another target changes it for every sampler. The seed
is set before every call (seed + number of the call, as in qiskit_sampler.py),
so a run is repeatable on the same target. To run the same kernels anywhere
else, replace Sampler.run_kernel with the caller's own execution code - that
code is outside layer 1 and is deliberately not part of this package.

As a script it drives a model for some ticks and prints the state checksum:

    cudaq_sampler.py MODEL.so MODEL.fz [--target qpp-cpu|nvidia] [--target-option fp32|fp64]
                     [--ticks N] [--seed S] [--init-seed S] [--fusec PATH] [--no-opt] [--show BUF,...]

Needs: cudaq and numpy, and the fusec compiler that built the library (for
'export' and 'ir'). The script form also needs tools/fz_host.py.
"""
import argparse, importlib.util, itertools, json, keyword, os, re, subprocess, sys, tempfile, warnings

import numpy as np

with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    import cudaq

LOCAL_TARGETS = ('qpp-cpu', 'nvidia')
TARGET_OPTIONS = {'nvidia': ('fp32', 'fp64')}
SLOT_TOLERANCE = 1e-9
HERE = os.path.dirname(os.path.abspath(__file__))
_modules = itertools.count()  # a fresh module name for every imported kernel file


def default_fusec():
    return os.environ.get('FUSEC') or os.path.join(HERE, '..', 'fusec')


def set_target(target=None, option=None):
    """Select one of the accepted local simulators; return (name, precision). None keeps the current target."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if target is not None:
            if target not in LOCAL_TARGETS:
                raise ValueError(f'target {target!r} is not accepted here (local simulators only: {", ".join(LOCAL_TARGETS)})')
            if option is not None and option not in TARGET_OPTIONS.get(target, ()):
                raise ValueError(f'target option {option!r} is not accepted for {target!r}')
            if option is None:
                cudaq.set_target(target)
            else:
                cudaq.set_target(target, option=option)
        elif option is not None:
            raise ValueError('a target option needs a target')
        t = cudaq.get_target()
        if t.name not in LOCAL_TARGETS:
            raise ValueError(f'the current CUDA-Q target {t.name!r} is not accepted here (local simulators only: {", ".join(LOCAL_TARGETS)})')
        return t.name, str(t.get_precision()).rsplit('.', 1)[-1]


def _fusec(fusec, *args):
    out = subprocess.run([fusec, *args], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f'fusec {args[0]} failed: {out.stderr.strip()}')
    return out.stdout


def _ops_key(ops):
    """fz_host and IR JSON operation lists in one comparable form."""
    return [tuple(sorted((k, tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in op.items())) for op in ops]


def _flat_names(inputs):
    """Parameter names in the order of the kernel's list p (as 'fusec export' writes them)."""
    names = []
    for inp in sorted(inputs, key=lambda x: x['base']):
        names += [f"{inp['name']}_{i}" if inp['array'] else inp['name'] for i in range(inp['len'])]
    return names


class Kernel:
    """One exported kernel and the map from the library's slot values to its parameters."""

    def __init__(self, circuit, ir, path, module_name):
        self.circuit = circuit
        self.path = path
        self.nparams = sum(inp['len'] for inp in ir['inputs'])
        self.slots = [(float(sl['c']), [(int(e), float(a)) for e, a in sl['terms']]) for sl in ir['slots']]
        name = circuit.name
        with open(path) as f:
            text = f.read()
        listed = [line.split('=', 1)[1].strip() for line in text.splitlines() if line.startswith('#   p[')]
        if listed != _flat_names(ir['inputs']):
            raise RuntimeError(f'{path}: the kernel parameters {listed} are not the circuit inputs of the IR')
        if keyword.iskeyword(name):
            raise RuntimeError(f"circuit {name!r}: the exported kernel cannot be imported - 'fusec export --format cudaq' uses the "
                               'circuit name as the Python name of the kernel, and this name is a Python keyword; rename the circuit')
        # import, compile and run one shot now, so that a kernel CUDA-Q cannot use is refused before the loop starts
        try:
            spec = importlib.util.spec_from_file_location(module_name, path)
            mod = importlib.util.module_from_spec(spec)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                spec.loader.exec_module(mod)
            self.kernel = getattr(mod, name)
            res = cudaq.run(self.kernel, [0.0] * self.nparams, shots_count=1) if self.nparams else cudaq.run(self.kernel, shots_count=1)
        except Exception as e:  # noqa: BLE001
            body = text.split('@cudaq.kernel', 1)[-1].split('\n', 2)[-1]
            hint = ''
            if re.search(r'(^|[^A-Za-z0-9_.])' + re.escape(name) + r'\s*[(.]', body, re.M):
                hint = (f"; 'fusec export --format cudaq' uses the circuit name as the Python name of the kernel, and the kernel "
                        f'also calls {name!r} itself - rename the circuit')
            msg = re.sub(r'\x1b\[[0-9;]*m', '', str(e)).strip()  # CUDA-Q colours its compiler messages
            raise RuntimeError(f'circuit {name!r}: CUDA-Q cannot compile or run the exported kernel '
                               f'({type(e).__name__}: {msg.splitlines()[0] if msg else ""}){hint}') from e
        if len(res) != 1 or len(res[0]) != circuit.nc:
            raise RuntimeError(f'circuit {name!r}: the exported kernel returned {[len(r) for r in res]} bits for one shot, the circuit has {circuit.nc}')
        # a parameter that some slot holds alone (slot = c + a * p[e]) is read off that slot;
        # the others (only in sums such as merged rotations) come from a least-squares solve
        self.direct = {}
        for j, (c, terms) in enumerate(self.slots):
            if len(terms) == 1 and terms[0][1] != 0.0 and terms[0][0] not in self.direct:
                self.direct[terms[0][0]] = (j, c, terms[0][1])
        used = sorted({e for _, terms in self.slots for e, _ in terms})
        self.rest = [e for e in used if e not in self.direct]
        self.cols = used
        if self.rest:
            self.A = np.zeros((len(self.slots), len(used)))
            for j, (c, terms) in enumerate(self.slots):
                for e, a in terms:
                    self.A[j, used.index(e)] += a

    def params(self, s):
        """Circuit parameters for the slot values s, and the largest angle difference they leave."""
        p = [0.0] * self.nparams
        if self.rest:
            rhs = np.array([s[j] - c for j, (c, _) in enumerate(self.slots)])
            for e, v in zip(self.cols, np.linalg.lstsq(self.A, rhs, rcond=None)[0]):
                p[e] = float(v)
        else:
            for e, (j, c, a) in self.direct.items():
                p[e] = (s[j] - c) / a
        worst = 0.0
        for j, (c, terms) in enumerate(self.slots):
            v = 0.0  # the order in which the exported expression adds: terms first, then the constant
            for e, a in terms:
                v += a * p[e]
            v += c
            d = abs(v - s[j])
            if d > SLOT_TOLERANCE * max(1.0, abs(s[j])):
                raise RuntimeError(f'circuit {self.circuit.name}: slot {j} = {s[j]!r} cannot be reached from the circuit parameters (off by {d:.3g})')
            worst = max(worst, d)
        return p, worst


class Sampler:
    def __init__(self, model, source, target=None, target_option=None, seed=1, fusec=None, no_opt=False, workdir=None):
        """model: fz_host.Model; source: the .fz file the library was built from (no_opt: built with --no-opt)."""
        self.seed = seed
        self.calls = 0
        self.shots = 0
        self.max_slot_error = 0.0
        self.target_name, self.precision = set_target(target, target_option)
        fusec = fusec or default_fusec()
        extra = ['--no-opt'] if no_opt else []
        ir = json.loads(_fusec(fusec, 'ir', '--json', '--allow-over-budget', *extra, source))
        if ir['model'] != model.name:
            raise RuntimeError(f'{source} is model {ir["model"]!r}, the library is model {model.name!r}')
        by_name = {c['name']: c for c in ir['circuits']}
        self._tmp = None
        if workdir is None:
            self._tmp = tempfile.TemporaryDirectory(prefix='fz_cudaq_')
            workdir = self._tmp.name
        os.makedirs(workdir, exist_ok=True)
        self.kernels = {}
        for c in model.circuits:
            ic = by_name.get(c.name)
            if ic is None:
                raise RuntimeError(f'{source} has no circuit {c.name!r}')
            same = (ic['nq'], ic['nc'], len(ic['slots']), bool(ic['dynamic']), list(ic['meas'])) == (c.nq, c.nc, c.nslots, c.dynamic, c.meas)
            if not same or _ops_key(ic['ops']) != _ops_key(c.ops):
                raise RuntimeError(f'circuit {c.name!r}: the library and {source} describe different frozen circuits '
                                   '(another model, or built with other options such as --no-opt)')
            path = os.path.join(workdir, f'{model.name}_{c.name}.py')
            _fusec(fusec, 'export', *extra, '--circuit', c.name, '--format', 'cudaq', '-o', path, source)
            self.kernels[c.index] = Kernel(c, ic, path, f'fz_cudaq_{next(_modules)}_{c.name}')

    def run_kernel(self, kernel, p, shots):
        """Execute one kernel `shots` times with the parameter list p (None: a kernel without parameters).
        Returns what cudaq.run returns: per shot the list of classical bits [c0, c1, ...]."""
        self.calls += 1
        self.shots += shots
        cudaq.set_random_seed(self.seed + self.calls)
        if p is None:
            return cudaq.run(kernel, shots_count=shots)
        return cudaq.run(kernel, p, shots_count=shots)

    def __call__(self, k, sample, circuit, slots, shots):
        kc = self.kernels[circuit.index]
        p, err = kc.params(slots)
        self.max_slot_error = max(self.max_slot_error, err)
        out = []
        for r in self.run_kernel(kc.kernel, p if kc.nparams else None, shots):
            if len(r) != circuit.nc:
                raise RuntimeError(f'circuit {circuit.name}: CUDA-Q returned {len(r)} bits for a shot, the circuit has {circuit.nc}')
            out.append(sum(1 << b for b, v in enumerate(r) if v))
        return out


def main():
    ap = argparse.ArgumentParser(description='Drive a fusec model built with --lib; CUDA-Q runs its circuits.')
    ap.add_argument('library', help='the model built with fusec build --lib')
    ap.add_argument('source', help='the .fz file it was built from')
    ap.add_argument('--target', choices=LOCAL_TARGETS, help='CUDA-Q local simulator (default: keep the current target)')
    ap.add_argument('--target-option', choices=('fp32', 'fp64'), help="precision of the 'nvidia' target")
    ap.add_argument('--ticks', type=int, default=100)
    ap.add_argument('--seed', type=int, default=1, help='seed of the shots (CUDA-Q random seed, +1 per call)')
    ap.add_argument('--init-seed', type=int, default=1, help='seed of the model (fz_h_init)')
    ap.add_argument('--fusec', default=default_fusec())
    ap.add_argument('--no-opt', action='store_true', help='the library was built with --no-opt')
    ap.add_argument('--show', default='', help='comma-separated buffers to print at the end')
    args = ap.parse_args()
    if args.target_option and args.target != 'nvidia':
        ap.error('--target-option applies to --target nvidia only')
    sys.path.insert(0, os.path.join(HERE, '..', 'tools'))
    import fz_host  # noqa: E402
    m = fz_host.Model(os.path.abspath(args.library))
    s = Sampler(m, args.source, target=args.target, target_option=args.target_option, seed=args.seed, fusec=args.fusec, no_opt=args.no_opt)
    m.init(args.init_seed)
    for k in range(args.ticks):
        m.tick(k, s)
    for name in filter(None, args.show.split(',')):
        print(f'{name} = {[round(x, 6) for x in m.buffer(name)[:]]}')
    print(f'{m.name}: {args.ticks} ticks, CUDA-Q target {s.target_name} ({s.precision}), {s.calls} circuit executions, '
          f'{s.shots} shots, largest slot difference {s.max_slot_error:.1e} rad; state checksum {m.checksum():016x}')
    print('cudaq bridge: OK')


if __name__ == '__main__':
    main()
