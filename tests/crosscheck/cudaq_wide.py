#!/usr/bin/env python3
"""Wider kernels: the state that CUDA-Q prepares from 'fusec export --format cudaq' at 10 to 20 qubits.

Random static parameterised circuits of 10 to 20 qubits are written as .fz
(single-qubit gates, rotations and u with angles affine in the inputs, and
cx, cz, cy, swap, cp, crx, cry, crz, rxx, ryy, rzz on random pairs; the
classical bits read the qubits in a random order) and exported with
'fusec export --format cudaq'. A static circuit is measured only at its end,
so the exported kernel ends with one measurement line per classical bit, in
one block just before its return. Those lines are checked against the .fz
and removed, and the kernel is renamed; every other line stays as exported
(it still returns its classical bits, which are then the constant False).
cudaq.get_state then gives the state that kernel prepares on the chosen
target, and the probabilities of the 2^n computational states (bit k of the
index is qubit k) are compared with two references:
  - 'fusec probs' (fusec's own simulator, optimised circuit), up to
    --probs-max qubits (it prints 2^n lines; for a static circuit these are
    the probabilities of the computational states, bit k of the line number
    counted from 0 being qubit k, not those of the classical bits), and
  - qiskit.quantum_info.Statevector of a circuit built gate by gate from the
    same gate list and parameter values as the .fz, without fusec's front
    end, optimiser or export (skipped with a note if qiskit is missing).
For each pair (CUDA-Q and each reference, and the two references with each
other) the largest difference of one probability (max |dp|) and the sum of
the differences over all 2^n states (sum |dp|, twice the total variation
distance) are reported per width. sum |dp|, and with it max |dp|, may not
exceed --tol between CUDA-Q and a reference (default 1e-10 if the target
reports double precision, 1e-4 for single precision) and 1e-10 between the
two references. At 20 qubits one probability is typically of order 1e-6, so
max |dp| alone would be a weak test there. fusec checks its own optimisation
of static circuits only up to 14 qubits when it compiles them; the
comparison with Qiskit also covers the wider ones.

The amplitudes are compared with Qiskit's state as well: for the two states,
each normalised, 1 - |<a|b>|^2 may not exceed --tol (a global phase does not
count). Probabilities alone do not change when a diagonal gate (z, s, t, rz,
p and the like) comes just before the measurement, or when every gate is
replaced by its complex conjugate; the amplitudes do.

Then the exported kernel as it is, measurements included, runs --shots shots
with cudaq.run. For every classical bit, and every pair of neighbouring
classical bits, the observed frequencies must lie within 6 standard errors
of the exact probabilities, and nothing of probability zero may appear. This
covers the measurement lines that were removed for the state, and the
random order in which the classical bits read the qubits.

Target: as in cudaq_check.py, --target NAME [--target-option OPT] is passed
to cudaq.set_target; without --target the default target is left alone.
The GPU state-vector target in double precision is --target nvidia
--target-option fp64. The state must be readable as an array with numpy, as
it is on the state-vector targets; on a target where it is not, the script
stops with CUDA-Q's message. The state index convention of the target is
probed once (qubit k must be bit k of the index, or bit n-1-k).

Memory: in double precision the state takes 2^n x 16 bytes on the target
(16 MiB at 20 qubits); the host holds a few arrays of 2^n numbers per
circuit, and the text of 'fusec probs' (2^n lines). 'fusec probs' takes at
most 24 qubits.

Needs: cudaq and numpy; qiskit for the second reference.
Usage: python3 cudaq_wide.py [--fusec PATH] [--min-qubits N] [--max-qubits N] [--per-width N]
                             [--seed S] [--shots N] [--probs-max N] [--tol X]
                             [--target NAME [--target-option OPT]]
"""
import argparse, importlib.util, math, os, random, re, subprocess, sys, tempfile, warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import cudaq  # noqa: E402

try:
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
except Exception:  # noqa: BLE001
    QuantumCircuit = None

ap = argparse.ArgumentParser()
ap.add_argument("--fusec", default=os.path.join(os.path.dirname(__file__), "..", "..", "fusec"))
ap.add_argument("--min-qubits", type=int, default=10)
ap.add_argument("--max-qubits", type=int, default=20)
ap.add_argument("--per-width", type=int, default=2, help="random circuits per width")
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--shots", type=int, default=2000, help="shots of the unmodified kernel per circuit (0: skip that part)")
ap.add_argument("--probs-max", type=int, default=20, help="largest width compared with 'fusec probs' (at most 24)")
ap.add_argument("--tol", type=float, help="largest allowed sum |dp| between CUDA-Q and a reference (default from the precision the target reports)")
ap.add_argument("--target", help="CUDA-Q target passed to cudaq.set_target (default: leave the default target alone)")
ap.add_argument("--target-option", help="option passed with --target, e.g. fp64")
args = ap.parse_args()
if args.target_option and not args.target:
    ap.error("--target-option needs --target")
if not 2 <= args.min_qubits <= args.max_qubits:
    ap.error("need 2 <= --min-qubits <= --max-qubits")
if args.probs_max > 24:
    ap.error("--probs-max: 'fusec probs' takes at most 24 qubits")
if args.per_width < 1 or args.shots < 0:
    ap.error("need --per-width >= 1 and --shots >= 0")
if args.target:
    try:
        if args.target_option:
            cudaq.set_target(args.target, option=args.target_option)
        else:
            cudaq.set_target(args.target)
    except Exception as e:  # noqa: BLE001
        print(f"FAIL: cudaq.set_target({args.target!r}" + (f", option={args.target_option!r}" if args.target_option else "") + f") failed: {e}")
        sys.exit(1)
rng = random.Random(args.seed)

target = cudaq.get_target()
try:
    precision = str(target.get_precision()).rsplit(".", 1)[-1]
except Exception:  # noqa: BLE001
    precision = "precision not reported"
TARGET_TEXT = f"target '{target.name}' ({f'option {args.target_option!r}' if args.target_option else 'no target option'}, {precision})"
tol = args.tol if args.tol is not None else (1e-10 if precision == "fp64" else 1e-4)

ONE = ["h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx", "sxdg"]
ROT = ["rx", "ry", "rz", "p"]
TWO = ["cx", "cz", "cy", "swap"]
TWO_ROT = ["cp", "crx", "cry", "crz", "rxx", "ryy", "rzz"]


def angle(nparams):
    """(text for the .fz, (a, k, c)) for the angle a * p[k] + c, or the constant c when k is None."""
    const = f"{rng.uniform(-3, 3):.6f}"
    if rng.random() < 0.6:
        coef, k = rng.choice(["0.5", "-1", "2", "1", "-0.25"]), rng.randrange(nparams)
        return f"{coef} * p[{k}] + {const}", (float(coef), k, float(const))
    return const, (0.0, None, float(const))


def value(a, vals):
    coef, k, const = a
    return const if k is None else coef * vals[k] + const


def random_circuit(n):
    """A static circuit on n qubits: the gate list, the .fz text, the measured qubit of each bit."""
    nparams = rng.randint(1, 4)
    gates = [("ry", (q,), [angle(nparams)]) for q in range(n)]  # every qubit leaves |0> first
    for _ in range(rng.randint(6 * n, 10 * n)):
        r = rng.random()
        if r < 0.25:
            gates.append((rng.choice(ONE), (rng.randrange(n),), []))
        elif r < 0.5:
            gates.append((rng.choice(ROT), (rng.randrange(n),), [angle(nparams)]))
        elif r < 0.55:
            gates.append(("u", (rng.randrange(n),), [angle(nparams) for _ in range(3)]))
        elif r < 0.85:
            gates.append((rng.choice(TWO), tuple(rng.sample(range(n), 2)), []))
        else:
            gates.append((rng.choice(TWO_ROT), tuple(rng.sample(range(n), 2)), [angle(nparams)]))
    meas = list(range(n))
    rng.shuffle(meas)  # classical bit b reads qubit meas[b]
    lines = [f"qubit[{n}] q;", f"bit[{n}] c;", f"input array[float[64], {nparams}] p;"]
    for name, qs, angs in gates:
        par = f"({', '.join(a[0] for a in angs)})" if angs else ""
        lines.append(f"{name}{par} " + ", ".join(f"q[{x}]" for x in qs) + ";")
    lines += [f"c[{b}] = measure q[{meas[b]}];" for b in range(n)]
    body = "\n  ".join(lines)
    return gates, f"model xw;\ncircuit qc {{\n  {body}\n}}\n", meas, nparams


def run(cmd):
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip())
    return out.stdout


def load(tmp, name, src):
    path = os.path.join(tmp, name + ".py")
    with open(path, "w") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fail(msg):
    print(f"FAIL on {TARGET_TEXT}: {msg}")
    sys.exit(1)


MEAS_LINE = re.compile(r"^    c(\d+) = bool\(mz\(q\[(\d+)\]\)\)$")


def state_kernel(src, n, meas):
    """The exported kernel without its final measurement lines, renamed to qc_state."""
    lines = src.split("\n")
    at = [i for i, x in enumerate(lines) if MEAS_LINE.match(x)]
    if not at or at != list(range(at[0], at[0] + len(at))) or not (lines + [""])[at[-1] + 1].startswith("    return "):
        raise RuntimeError("the measurement lines of the exported kernel are not one block just before its return")
    found = {}
    keep = []
    for line in lines:
        m = MEAS_LINE.match(line)
        if m:
            found[int(m.group(1))] = int(m.group(2))
        else:
            keep.append(line)
    if len(at) != n or found != {b: meas[b] for b in range(n)}:
        raise RuntimeError(f"the measurement lines of the exported kernel do not match the .fz: {found}")
    if any("mz(" in x or x.startswith("    if ") for x in keep):
        raise RuntimeError("the exported kernel of a static circuit has a measurement or a condition before its end")
    defs = [i for i, x in enumerate(keep) if x.startswith("def qc(")]
    if len(defs) != 1:
        raise RuntimeError("the exported kernel does not define qc once")
    keep[defs[0]] = keep[defs[0]].replace("def qc(", "def qc_state(", 1)
    return "\n".join(keep)


def bits_little_endian(p, n, reversed_order):
    if not reversed_order:
        return p
    return p.reshape([2] * n).transpose(list(range(n))[::-1]).reshape(-1)


PROBE = '''import cudaq


@cudaq.kernel
def one_x(n: int, k: int):
    q = cudaq.qvector(n)
    x(q[k])
'''


def joint_checks(ref, n, meas, sample):
    """Largest deviation (standard errors) of single bits and neighbouring pairs; fails on an impossible outcome."""
    shots = sample.shape[0]
    idx = np.arange(1 << n)
    qbit = [((idx >> q) & 1).astype(bool) for q in range(n)]
    worst = 0.0
    groups = [(b,) for b in range(n)] + [(b, b + 1) for b in range(n - 1)]
    for grp in groups:
        for code in range(1 << len(grp)):
            want = [(code >> i) & 1 for i in range(len(grp))]
            mask = np.ones(1 << n, dtype=bool)
            seen = np.ones(shots, dtype=bool)
            for b, v in zip(grp, want):
                mask &= qbit[meas[b]] if v else ~qbit[meas[b]]
                seen &= sample[:, b] == v
            p = float(ref[mask].sum())
            got = float(seen.mean())
            if p < 1e-12:
                if got:
                    raise RuntimeError(f"classical bits {grp} = {want} have probability 0 but were observed")
                continue
            if p * shots > 5 and (1 - p) * shots > 5:
                z = abs(got - p) / math.sqrt(p * (1 - p) / shots)
                worst = max(worst, z)
                if z > 6:
                    raise RuntimeError(f"classical bits {grp} = {want}: exact {p:.5f}, CUDA-Q {got:.5f} ({z:.1f} standard errors)")
    return worst


PAIRS = (("CUDA-Q", "fusec probs"), ("CUDA-Q", "Qiskit"), ("fusec probs", "Qiskit"))


def merge(into, key, dmax, dsum):
    w = into.setdefault(key, [0.0, 0.0])
    w[0], w[1] = max(w[0], dmax), max(w[1], dsum)


def describe(table):
    return "; ".join(f"{k}: max |dp| {v[0]:.1e}, sum |dp| {v[1]:.1e}" for k, v in table.items())


if QuantumCircuit is None:
    print("note: qiskit is not installed, the comparison with qiskit.quantum_info.Statevector is skipped")
worst = {}  # "A vs B" -> [largest max |dp|, largest sum |dp|] over all circuits (comparisons that were made)
worst_z = 0.0
worst_inf = None  # largest 1 - |<a|b>|^2 over all circuits (when qiskit is there)
total = 0
with tempfile.TemporaryDirectory() as tmp:
    probe = load(tmp, "order_probe", PROBE)
    try:
        first = int(np.argmax(np.abs(np.array(cudaq.get_state(probe.one_x, 3, 0)))))
        second = int(np.argmax(np.abs(np.array(cudaq.get_state(probe.one_x, 3, 1)))))
    except Exception as e:  # noqa: BLE001
        fail(f"the state of a 3-qubit probe kernel could not be read as an array: {type(e).__name__}: {e}")
    if first not in (1, 4) or second != 2:
        fail("the state index convention of the target is neither qubit k = bit k nor qubit k = bit n-1-k")
    reversed_order = first == 4
    for n in range(args.min_qubits, args.max_qubits + 1):
        width = {}  # "A vs B" -> [largest max |dp|, largest sum |dp|] over the circuits of this width
        zmax = None
        winf = None  # largest 1 - |<a|b>|^2, CUDA-Q state vs Qiskit state, over the circuits of this width
        gates_in, ops_out, spread = [], [], []
        for i in range(args.per_width):
            gates, text, meas, nparams = random_circuit(n)
            vals = [rng.uniform(-3, 3) for _ in range(nparams)]
            fz = os.path.join(tmp, f"w{n}_{i}.fz")
            with open(fz, "w") as f:
                f.write(text)
            try:
                src = run([args.fusec, "export", fz, "--format", "cudaq"])
                kstate = state_kernel(src, n, meas)
            except RuntimeError as e:
                fail(f"{n} qubits, circuit {i}: {e}\n{text}")
            gates_in.append(len(gates))
            ops_out.append(sum(1 for x in kstate.split("\n") if re.match(r"^    [a-z][a-z0-9]*(\.ctrl|\.adj)?\(", x)))
            refs = {}
            ref_state = None
            if n <= args.probs_max:
                try:
                    refs["fusec probs"] = np.array(run([args.fusec, "probs", fz, "--inputs", ",".join(repr(v) for v in vals)]).split(), dtype=np.float64)
                except RuntimeError as e:
                    fail(f"{n} qubits, circuit {i}: fusec probs failed: {e}\n{text}")
            if QuantumCircuit is not None:
                qc = QuantumCircuit(n)
                for name, qs, angs in gates:
                    getattr(qc, name)(*[value(a[1], vals) for a in angs], *qs)
                ref_state = np.asarray(Statevector(qc).data, dtype=np.complex128)
                refs["Qiskit"] = np.abs(ref_state) ** 2
            if not refs:
                fail(f"{n} qubits: no reference (qiskit missing and {n} > --probs-max {args.probs_max})")
            for k, r in refs.items():
                if r.size != 1 << n:
                    fail(f"{n} qubits, circuit {i}: {k} gave {r.size} probabilities, expected {1 << n}")
            try:
                mod = load(tmp, f"ks{n}_{i}", kstate)
                amp = np.array(cudaq.get_state(mod.qc_state, vals))
            except Exception as e:  # noqa: BLE001
                fail(f"{n} qubits, circuit {i}: cudaq.get_state failed: {e}\n{kstate}")
            if amp.size != 1 << n:
                fail(f"{n} qubits, circuit {i}: cudaq.get_state gave {amp.size} amplitudes, expected {1 << n}")
            ac = bits_little_endian(amp.astype(np.complex128).reshape(-1), n, reversed_order)
            pc = np.abs(ac) ** 2
            spread.append(1.0 / float(np.sum(pc * pc)))  # effective number of outcomes
            probs = {**refs, "CUDA-Q": pc}
            for a, b in PAIRS:
                if a in probs and b in probs:
                    diff = np.abs(probs[a] - probs[b])
                    dmax, dsum = float(diff.max()), float(diff.sum())
                    lim = tol if a == "CUDA-Q" else 1e-10  # the two references both compute in double precision
                    if dsum > lim:
                        fail(f"{n} qubits, circuit {i}: {a} vs {b}, sum |dp| = {dsum:.3e} > {lim:g} (max |dp| = {dmax:.3e})\n{text}")
                    merge(width, f"{a} vs {b}", dmax, dsum)
            if ref_state is not None:
                ov = abs(np.vdot(ref_state, ac)) / (np.linalg.norm(ref_state) * np.linalg.norm(ac))
                infid = max(0.0, 1.0 - ov * ov)
                if infid > tol:
                    fail(f"{n} qubits, circuit {i}: CUDA-Q state vs Qiskit state, 1 - |<a|b>|^2 = {infid:.3e} > {tol:g}\n{text}")
                winf = infid if winf is None else max(winf, infid)
            if args.shots > 0:
                try:
                    mod_run = load(tmp, f"kr{n}_{i}", src)
                    res = cudaq.run(mod_run.qc, vals, shots_count=args.shots)
                except Exception as e:  # noqa: BLE001
                    fail(f"{n} qubits, circuit {i}: cudaq.run of the exported kernel failed: {e}\n{src}")
                if len(res) != args.shots or any(len(s) != n for s in res):
                    fail(f"{n} qubits, circuit {i}: cudaq.run returned {len(res)} results for {args.shots} shots")
                sample = np.array([[1 if v else 0 for v in s] for s in res], dtype=np.int8)
                try:
                    z = joint_checks(next(iter(refs.values())), n, meas, sample)
                except RuntimeError as e:
                    fail(f"{n} qubits, circuit {i}, {args.shots} shots of the exported kernel: {e}\n{text}")
                zmax = z if zmax is None else max(zmax, z)
            total += 1
        print(f"  {n:2d} qubits: {args.per_width} circuit{'s' if args.per_width != 1 else ''}, {min(gates_in)}-{max(gates_in)} gates written, "
              f"{min(ops_out)}-{max(ops_out)} operations exported, 1/sum(p^2) {min(spread):.0f}-{max(spread):.0f} of {1 << n} outcomes; "
              + describe(width)
              + (f"; CUDA-Q state vs Qiskit state: 1 - |<a|b>|^2 up to {winf:.1e}" if winf is not None else "")
              + (f"; {args.shots} shots of the exported kernel, largest deviation {zmax:.2f} standard errors" if zmax is not None else ""),
              flush=True)
        for key, (dmax, dsum) in width.items():
            merge(worst, key, dmax, dsum)
        if winf is not None:
            worst_inf = winf if worst_inf is None else max(worst_inf, winf)
        if zmax is not None:
            worst_z = max(worst_z, zmax)

widths = f"{args.min_qubits} to {args.max_qubits}" if args.min_qubits != args.max_qubits else f"{args.min_qubits}"
print(f"cudaq wide check: {total} circuit{'s' if total != 1 else ''} of {widths} qubits, state from cudaq.get_state on {TARGET_TEXT}; "
      f"largest values {describe(worst)}"
      + (f"; CUDA-Q state vs Qiskit state: 1 - |<a|b>|^2 {worst_inf:.1e} (tolerance {tol:g} on sum |dp| and on 1 - |<a|b>|^2)"
         if worst_inf is not None else f" (tolerance on sum |dp| {tol:g})")
      + (f"; {args.shots} shots of each unmodified kernel, largest deviation {worst_z:.2f} standard errors" if args.shots > 0 else "")
      + ": OK")
