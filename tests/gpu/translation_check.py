#!/usr/bin/env python3
"""Check fusec's circuit optimisation on circuits too large for its own validation, against the GPU.

fusec compares the unrolled source and the optimised form of a circuit itself only up to 14 qubits
(static) and up to 10 qubits / 12 classical bits / 14 measurements and resets (dynamic); larger
circuits are compiled with the report "translation validation: skipped" (docs/SPEC.md 5). This
script checks such circuits from outside, with CUDA-Q's state-vector simulator on the GPU as the
exact reference.

Circuits. Random circuits are written as .fz with input parameters p[0..K-1]. Among random
rotations, fixed gates, cx on arbitrary qubit pairs and composite gates (cz, cy, swap, cp, crx,
cry, crz, rxx, ryy, rzz, u, u2, u3), the generator inserts what the optimiser removes or merges:
adjacent rotations about the same axis with affine parameter angles (also p next to rz), chains
of them, pairs whose angles cancel exactly or add up to 2*pi, rotations by 0 or a multiple of
2*pi, inverse pairs (h h, s sdg, sx sxdg, ...), nested inverse pairs, repeated cx, composite gates
applied twice, with operations on other qubits in between. It also inserts pairs that must stay
(a cx, a measurement, a reset or a conditioned operation on the same qubit between two rotations
that would otherwise cancel). Dynamic circuits add mid-circuit measurements, resets and operations
conditioned on one classical bit (if, if not, if/else, blocks, conditioned measurement and reset,
measurements into other bits and resets inside blocks, conditions on bits not measured yet). A
conditioned block never measures into its own condition bit: fusec reads the condition bit again
for every statement of a block and of its else part, which differs from OpenQASM 3 when a
statement of the block rewrites that bit (a known difference, not tested here).

For every circuit, 'fusec check' must report that its own translation validation was skipped,
and the optimiser must have removed or merged at least one operation. The source circuit is
written as a CUDA-Q kernel directly from the generator's gate list, independently of fusec, with
CUDA-Q's own gates (z.ctrl for cz, y.ctrl for cy, swap, r1.ctrl for cp, rx.ctrl for crx, exp_pauli
for rzz, u3, h s h for sx, ...). fusec's final circuit is the kernel of 'fusec export --format cudaq'.

Static circuits (default 10 circuits, 15 to 28 qubits). For random parameter values both states
are computed with cudaq.get_state and compared up to a global phase: fidelity
F = |<a|b>|^2 / (<a|a><b|b>), largest amplitude difference max |b - e^(i phi) a| and the 2-norm
of b - e^(i phi) a. Pass: |1 - F| < TOL and largest difference < TOL (TOL = 1e-9, as in fusec's own
check). get_state collapses a kernel that measures, so the final measurement lines of the export
are removed and compared separately with the generator's map from classical bits to qubits. One
state at a time is kept on the GPU, the other in host memory (or, when host memory is short, in a
memory-mapped file of the working directory); they are compared in chunks. A circuit is made
narrower when free GPU memory (or host memory and disk space) is short; that is reported.

Dynamic circuits (default 10 circuits, 11 to 16 qubits, 13 to 20 classical bits).
  statistical: the source kernel (mz, reset and if inside the kernel) and the exported kernel are
    each run with cudaq.run, SHOTS shots each. Two-sample chi-square tests of homogeneity on the
    outcomes, on each classical bit and on each pair of classical bits. Categories seen fewer than
    10 times in the two runs together are pooled into one category, and that category takes the
    smallest other categories too until it has been seen at least 10 times (so every expected
    count is at least 5; without this rule, an outcome of probability 3e-6 seen once in 3000 shots
    gave p = 3e-22). Pass: every p-value above ALPHA (default 1e-6). With the one-sample tests
    below, 10 circuits make about 5,000 tests; by the union bound the chance of a false alarm is
    below 1%.
  exact: both circuits are turned into unitary circuits by deferring the measurements. Each
    measurement or reset copies the qubit into a fresh ancilla qubit with a cx (a reset then
    clears the qubit with a cx back from the ancilla); a conditioned operation becomes the same
    operation controlled by the qubit that holds the bit (with x on that qubit around it for a
    condition on 0); a qubit that is not used after its measurement holds the bit itself. The
    distribution over the classical bits is summed from cudaq.get_state of that circuit. Pass: the
    two exact distributions differ by less than TOL in every outcome, and every cudaq.run sample
    passes chi-square goodness-of-fit tests against its exact distribution (outcomes, each bit,
    each pair of bits; categories expected fewer than 5 times pooled by the same rule; p > ALPHA)
    without any outcome of probability 0.

Before the circuits, every CUDA-Q gate form used for the references (plain and controlled) is
compared with the matrix of the corresponding OpenQASM 3 gate on 3 qubits, and the deferred-
measurement distribution is compared with fusec's own branch enumeration ('fusec probs', and
'fusec probs --source' for the source) on small dynamic circuits of the same generator.

Needs: cudaq with a GPU target, cupy, numpy and scipy; a GPU with enough free memory (a 28-qubit
fp64 state takes 4 GiB of GPU memory and 4 GiB of host memory or disk space). Free GPU memory is
the smaller of what CUDA and nvidia-smi report.
Usage: python3 translation_check.py [--fusec PATH] [--static N] [--dynamic N] [--shots N]
       [--static-qubits 15:28] [--host-copy auto|ram|disk] [--seed S] [--keep DIR] [--json FILE]
       [--perturb]
"""
import argparse, collections, ctypes, gc, glob, importlib.util, json, math, os, random, re, shutil, subprocess, sys, tempfile, warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--fusec", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "fusec"))
ap.add_argument("--static", type=int, default=10, help="number of static circuits")
ap.add_argument("--static-qubits", default="15:28", help="qubit counts of the static circuits, LO:HI (spread evenly)")
ap.add_argument("--static-ops", type=float, default=20.0, help="generated statements per qubit in a static circuit")
ap.add_argument("--param-sets", type=int, default=2, help="random parameter vectors per static circuit")
ap.add_argument("--dynamic", type=int, default=10, help="number of dynamic circuits")
ap.add_argument("--dynamic-qubits", default="11:16", help="qubit counts of the dynamic circuits, LO:HI")
ap.add_argument("--dynamic-bits", default="13:20", help="classical bit counts of the dynamic circuits, LO:HI")
ap.add_argument("--max-deferred", type=int, default=26, help="widest deferred-measurement circuit (qubits)")
ap.add_argument("--ref-dynamic", type=int, default=8, help="small dynamic circuits for the self-check of the reference")
ap.add_argument("--shots", type=int, default=3000, help="cudaq.run shots per dynamic kernel")
ap.add_argument("--alpha", type=float, default=1e-6, help="smallest acceptable p-value of a single statistical test")
ap.add_argument("--tol", type=float, default=1e-9, help="tolerance of the exact comparisons")
ap.add_argument("--target", default="nvidia", help="CUDA-Q target")
ap.add_argument("--option", default="fp64", help="option of the CUDA-Q target ('' for none)")
ap.add_argument("--gpu-reserve-gib", type=float, default=3.0, help="GPU memory to leave free for other processes")
ap.add_argument("--host-reserve-gib", type=float, default=2.0, help="host memory to leave free for other processes")
ap.add_argument("--host-copy", choices=["auto", "ram", "disk"], default="auto",
                help="where the first state of a static pair is kept while the second is on the GPU (auto: a file "
                     "in the working directory when host memory is short)")
ap.add_argument("--seed", type=int, default=2026)
ap.add_argument("--keep", default=None, help="keep the generated .fz and kernel files in this directory")
ap.add_argument("--json", default=None, help="write every circuit (input values, measures, all p-values) to this file")
ap.add_argument("--perturb", action="store_true",
                help="negative control: change the exported kernels before the comparison (static: the last rx/ry angle "
                     "+ 0.001; dynamic: every condition negated); the check must then FAIL")
args = ap.parse_args()


def span(text):
    lo, hi = (int(x) for x in text.split(":"))
    return lo, hi


import cupy as cp  # noqa: E402


def ensure_nvrtc():
    """CuPy compiles its element-wise kernels with NVRTC. When the library is only present in the
    CUDA wheels of the Python environment, load it from there (by path) before CuPy looks for it."""
    try:
        cp.abs(cp.zeros(2)).sum().item()
        return
    except Exception:  # noqa: BLE001
        pass
    import nvidia  # namespace package of the CUDA wheels
    for base in list(nvidia.__path__):
        for pattern in ("libnvrtc-builtins.so*", "libnvrtc.so*"):
            for lib in sorted(glob.glob(os.path.join(base, "*", "lib", pattern))):
                ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
    cp.abs(cp.zeros(2)).sum().item()


ensure_nvrtc()
import cudaq  # noqa: E402
from scipy.stats import chi2 as chi2_dist  # noqa: E402

if args.option:
    cudaq.set_target(args.target, option=args.option)
else:
    cudaq.set_target(args.target)
cudaq.set_random_seed(args.seed)
TARGET = f"{args.target}" + (f" ({args.option})" if args.option else "")
rng = random.Random(args.seed)
RECORDS = []  # one dict per circuit, written with --json
TWO_PI = 2 * math.pi
HALF_PI = repr(math.pi / 2)
QUARTER_PI = repr(math.pi / 4)


def fail(msg):
    print(f"FAIL {msg}")
    sys.exit(1)


def run(cmd):
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}: {out.stderr.strip()}")
    return out.stdout


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def release():
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


def gpu_free_gib():
    """free GPU memory: the smaller of what CUDA and nvidia-smi report (in a virtual machine CUDA may not
    see the memory that other processes use)"""
    free = cp.cuda.runtime.memGetInfo()[0] / 2**30
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30)
        if out.returncode == 0 and out.stdout.split():
            free = min([free] + [float(x) / 1024 for x in out.stdout.split()])
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    return free


def host_free_gib():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    return float("inf")


# ------------------------------------------------------------------ circuit description
# An operation is a dict: g (gate name as written in .fz), q (qubits), a (angles), c (classical bit
# of a measurement), cond (None or (bit, value)). An angle is an affine form (const, ((k, coef), ...))
# over the inputs p[k], or (for operations read back from an export) the text of an expression.
# A block {"g": "if", "cond": (bit, value), "then": [...], "else": [...]} is one if / if-else statement.

FIXED = ["h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx", "sxdg"]
INV = {"h": "h", "x": "x", "y": "y", "z": "z", "s": "sdg", "sdg": "s", "t": "tdg", "tdg": "t", "sx": "sxdg", "sxdg": "sx"}
COMPOSITE = ["cz", "cy", "swap", "cp", "cphase", "cu1", "crx", "cry", "crz", "rxx", "ryy", "rzz"]


def Op(g, q, a=(), c=None, cond=None):
    return {"g": g, "q": tuple(q), "a": tuple(a), "c": c, "cond": cond}


def neg(e):
    return (-e[0], tuple((k, -x) for k, x in e[1]))


def aff_text(e):
    if isinstance(e, str):
        return e
    c, terms = e
    s = repr(float(c))
    for k, x in terms:
        s += f" + {float(x)!r} * p[{k}]" if x >= 0 else f" - {float(-x)!r} * p[{k}]"
    return s


class Gen:
    def __init__(self, n, K):
        self.n, self.K = n, K
        self.ops = []
        self.pat = collections.Counter()

    def ang(self):
        c = rng.uniform(-3.3, 3.3)
        terms = []
        if rng.random() < 0.7:
            k = rng.randrange(self.K)
            terms.append((k, rng.choice([1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 0.25, 1.5])))
            if rng.random() < 0.3:
                k2 = rng.randrange(self.K)
                if k2 != k:
                    terms.append((k2, rng.choice([1.0, -0.75, 0.5])))
        return (c, tuple(terms))

    def one(self, q):
        r = rng.random()
        if r < 0.35:
            return Op(rng.choice(FIXED), [q])
        if r < 0.8:
            return Op(rng.choice(["rx", "ry", "rz", "p"]), [q], [self.ang()])
        if r < 0.9:
            return Op(rng.choice(["u3", "u", "U"]), [q], [self.ang(), self.ang(), self.ang()])
        if r < 0.95:
            return Op("u2", [q], [self.ang(), self.ang()])
        if r < 0.98:
            return Op(rng.choice(["phase", "u1"]), [q], [self.ang()])
        return Op("id", [q])

    def cond_gate(self, q):
        """an operation that may stand in a conditioned position"""
        r = rng.random()
        if r < 0.4:
            return Op(rng.choice(FIXED), [q])
        if r < 0.8:
            return Op(rng.choice(["rx", "ry", "rz", "p"]), [q], [self.ang()])
        other = rng.choice([x for x in range(self.n) if x != q])
        return Op("cx", [q, other] if rng.random() < 0.5 else [other, q])

    def comp(self, a, b):
        g = rng.choice(COMPOSITE)
        return Op(g, [a, b], [] if g in ("cz", "cy", "swap") else [self.ang()])

    def filler(self, avoid, k):
        free = [x for x in range(self.n) if x not in avoid]
        for _ in range(k):
            if len(free) >= 2 and rng.random() < 0.35:
                a, b = rng.sample(free, 2)
                self.ops.append(Op("cx", [a, b]))
            elif free:
                self.ops.append(self.one(rng.choice(free)))

    def random_op(self):
        r = rng.random()
        if r < 0.45:
            self.ops.append(self.one(rng.randrange(self.n)))
        elif r < 0.85:
            a, b = rng.sample(range(self.n), 2)
            self.ops.append(Op(rng.choice(["cx", "cx", "CX", "cnot"]), [a, b]))
        else:
            a, b = rng.sample(range(self.n), 2)
            self.ops.append(self.comp(a, b))

    def pattern(self, kind=None):
        n = self.n
        kind = kind or rng.choice(["merge", "merge", "chain", "cancel", "cancel2pi", "zero", "inverse", "inverse", "nested",
                                   "cxpair", "twice", "keep_cx"])
        q = rng.randrange(n)

        def between():
            self.filler({q}, rng.randint(0, 3))

        if kind == "merge":
            g1 = rng.choice(["rx", "ry", "rz", "p"])
            g2 = rng.choice(["rz", "p", "phase", "u1"]) if g1 in ("rz", "p") else g1
            self.ops.append(Op(g1, [q], [self.ang()]))
            between()
            self.ops.append(Op(g2, [q], [self.ang()]))
        elif kind == "chain":
            g = rng.choice(["rx", "ry", "rz"])
            for _ in range(rng.randint(3, 5)):
                self.ops.append(Op(g, [q], [self.ang()]))
        elif kind == "cancel":
            g, e = rng.choice(["rx", "ry", "rz", "p"]), self.ang()
            self.ops.append(Op(g, [q], [e]))
            between()
            self.ops.append(Op(g, [q], [neg(e)]))
        elif kind == "cancel2pi":
            g, e = rng.choice(["rx", "ry", "rz"]), self.ang()
            self.ops.append(Op(g, [q], [e]))
            between()
            self.ops.append(Op(g, [q], [(TWO_PI - e[0], neg(e)[1])]))
        elif kind == "zero":
            g = rng.choice(["rx", "ry", "rz", "p"])
            self.ops.append(Op(g, [q], [(rng.choice([0.0, TWO_PI, -TWO_PI, 2 * TWO_PI]), ())]))
        elif kind == "inverse":
            g = rng.choice(FIXED)
            self.ops.append(Op(g, [q]))
            between()
            self.ops.append(Op(INV[g], [q]))
        elif kind == "nested":
            g1, g2 = rng.choice(FIXED), rng.choice(FIXED)
            self.ops += [Op(g1, [q]), Op(g2, [q]), Op(INV[g2], [q]), Op(INV[g1], [q])]
        elif kind == "cxpair":
            a, b = rng.sample(range(n), 2)
            self.ops.append(Op(rng.choice(["cx", "CX", "cnot"]), [a, b]))
            self.filler({a, b}, rng.randint(0, 3))
            self.ops.append(Op(rng.choice(["cx", "CX", "cnot"]), [a, b]))
        elif kind == "twice":
            a, b = rng.sample(range(n), 2)
            g = rng.choice(["cz", "cy", "swap", "rzz", "rxx", "ryy"])
            if g in ("cz", "cy", "swap"):
                self.ops += [Op(g, [a, b]), Op(g, [a, b])]
            else:
                e = self.ang()
                self.ops += [Op(g, [a, b], [e]), Op(g, [a, b], [neg(e)])]
        elif kind == "keep_cx":  # must stay: a cx on the same qubit between two rotations that would cancel
            r = rng.choice([x for x in range(n) if x != q])
            g, e = rng.choice(["rx", "ry", "rz"]), self.ang()
            self.ops += [Op(g, [q], [e]), Op("cx", [q, r] if rng.random() < 0.5 else [r, q]), Op(g, [q], [neg(e)])]
        self.pat[kind] += 1


def gen_static(n, K, length):
    G = Gen(n, K)
    for q in range(n):
        G.ops.append(G.one(q))
    while len(G.ops) < length:
        if rng.random() < 0.5:
            G.random_op()
        else:
            G.pattern()
    # classical bit b <- qubit perm[b]; about a fifth of the qubits is measured right after its last operation
    perm = list(range(n))
    rng.shuffle(perm)
    last = {}
    for i, op in enumerate(G.ops):
        for x in op["q"]:
            last[x] = i
    early = set(rng.sample(range(n), max(1, n // 5)))
    for pos, b, q in sorted(((last.get(q, -1), b, q) for b, q in enumerate(perm) if q in early), reverse=True):
        G.ops.insert(pos + 1, Op("measure", [q], c=b))
    for b, q in enumerate(perm):
        if q not in early:
            G.ops.append(Op("measure", [q], c=b))
    G.pat["early_measure"] = len(early)
    return G, perm


def gen_dynamic(nq, nc, K, max_width):
    G = Gen(nq, K)
    mid = list(range(nq, nc))
    rng.shuffle(mid)
    width = nq  # width of the deferred-measurement circuit, counted pessimistically
    written = []
    for q in range(nq):
        G.ops.append(G.one(q))
    for _ in range(nq):
        G.random_op() if rng.random() < 0.5 else G.pattern()
    for i, b in enumerate(mid):
        reserve = len(mid) - i - 1
        m = rng.randrange(nq)
        keep = rng.random() < 0.4
        if keep:  # rotations around the measurement must not cancel
            g, e = rng.choice(["rx", "ry"]), G.ang()
            G.ops.append(Op(g, [m], [e]))
        G.ops.append(Op("measure", [m], c=b))
        width += 1
        written.append(b)
        if keep:
            G.ops.append(Op(g, [m], [neg(e)]))
            G.pat["keep_measure"] += 1
        for _ in range(rng.randint(2, 4)):
            width = conditioned(G, written, nc, width, max_width - reserve)
        if rng.random() < 0.6 and width + 1 <= max_width - reserve:
            r = rng.randrange(nq)
            keep = rng.random() < 0.5
            if keep:
                g, e = rng.choice(["rx", "ry"]), G.ang()
                G.ops.append(Op(g, [r], [e]))
            G.ops.append(Op("reset", [r]))
            width += 1
            if keep:
                G.ops.append(Op(g, [r], [neg(e)]))
                G.pat["keep_reset"] += 1
        for _ in range(rng.randint(nq // 2, nq)):
            r = rng.random()
            if r < 0.4:
                G.random_op()
            elif r < 0.8:
                G.pattern()
            elif r < 0.9:  # merge across a conditioned operation on another qubit (allowed)
                q, o = rng.sample(range(nq), 2)
                g = rng.choice(["rx", "ry", "rz"])
                op = G.cond_gate(o)
                if q in op["q"]:
                    op = Op(rng.choice(FIXED), [o])
                op["cond"] = (rng.choice(written), rng.randint(0, 1))
                G.ops += [Op(g, [q], [G.ang()]), op, Op(g, [q], [G.ang()])]
                G.pat["merge_across_cond"] += 1
            else:  # must stay: a conditioned operation on the same qubit in between
                q = rng.randrange(nq)
                g, e = rng.choice(["rx", "ry", "x", "h"]), G.ang()
                mid_op = Op(rng.choice(FIXED), [q])
                mid_op["cond"] = (rng.choice(written), rng.randint(0, 1))
                if g in ("x", "h"):
                    G.ops += [Op(g, [q]), mid_op, Op(g, [q])]
                else:
                    G.ops += [Op(g, [q], [e]), mid_op, Op(g, [q], [neg(e)])]
                G.pat["keep_cond"] += 1
    perm = list(range(nq))
    rng.shuffle(perm)
    for b, q in enumerate(perm):
        G.ops.append(Op("measure", [q], c=b))
    return G, perm, width


def conditioned(G, written, nc, width, limit):
    nq = G.n
    b = rng.choice(written) if rng.random() < 0.9 else rng.randrange(nc)  # sometimes a bit that is still 0
    v = rng.randint(0, 1)
    r = rng.random()
    q = rng.randrange(nq)
    if r < 0.45:
        op = G.cond_gate(q)
        op["cond"] = (b, v)
        op["style"] = rng.choice(["short", "block"])
        G.ops.append(op)
        G.pat["cond_gate"] += 1
    elif r < 0.7:
        then = [G.cond_gate(rng.randrange(nq)) for _ in range(rng.randint(1, 3))]
        els = [G.cond_gate(rng.randrange(nq)) for _ in range(rng.randint(0, 2))]
        for part in (then, els):  # sometimes a measurement into another bit, or a reset, inside the block
            if rng.random() < 0.3 and width + 1 <= limit:
                if rng.random() < 0.6:
                    o = Op("measure", [rng.randrange(nq)], c=rng.choice([x for x in range(nc) if x != b]))
                else:
                    o = Op("reset", [rng.randrange(nq)])
                part.insert(rng.randrange(len(part) + 1), o)
                width += 1
                G.pat["block_measure_reset"] += 1
        G.ops.append({"g": "if", "q": (), "cond": (b, v), "then": then, "else": els})
        G.pat["cond_block_else" if els else "cond_block"] += 1
    elif r < 0.85 and width + 1 <= limit:
        b2 = rng.choice([x for x in range(nc) if x != b])
        G.ops.append(Op("measure", [q], c=b2, cond=(b, v)))
        G.pat["cond_measure"] += 1
        width += 1
    elif width + 1 <= limit:
        G.ops.append(Op("reset", [q], cond=(b, v)))
        G.pat["cond_reset"] += 1
        width += 1
    else:
        op = G.cond_gate(q)
        op["cond"] = (b, v)
        G.ops.append(op)
        G.pat["cond_gate"] += 1
    return width


# ------------------------------------------------------------------ writers

def fz_stmt(op):
    g, q = op["g"], op["q"]
    if g == "measure":
        return f"c[{op['c']}] = measure q[{q[0]}];"
    if g == "reset":
        return f"reset q[{q[0]}];"
    qs = ", ".join(f"q[{x}]" for x in q)
    if op["a"]:
        return f"{g}({', '.join(aff_text(e) for e in op['a'])}) {qs};"
    return f"{g} {qs};"


def fz_line(op):
    if op["g"] == "if":
        b, v = op["cond"]
        s = f"if (c[{b}] == {v}) {{ " + " ".join(fz_stmt(o) for o in op["then"]) + " }"
        if op["else"]:
            s += " else { " + " ".join(fz_stmt(o) for o in op["else"]) + " }"
        return s
    s = fz_stmt(op)
    if op["cond"]:
        b, v = op["cond"]
        if op.get("style") == "short":
            return f"if ({'' if v else '!'}c[{b}]) {s}"
        return f"if (c[{b}] == {v}) {{ {s} }}"
    return s


def fz_model(name, nq, nc, K, ops):
    lines = [f"qubit[{nq}] q;", f"bit[{nc}] c;", f"input array[float[64], {K}] p;"] + [fz_line(op) for op in ops]
    return f"model {name};\ncircuit qc {{\n  " + "\n  ".join(lines) + "\n}\n"


def ref_stmt(op):
    """CUDA-Q statements for one unconditioned operation, written without fusec's expansions"""
    g, A = op["g"], [aff_text(e) for e in op["a"]]
    q = [f"q[{x}]" for x in op["q"]]
    if g == "measure":
        return [f"c{op['c']} = bool(mz({q[0]}))"]
    if g == "reset":
        return [f"reset({q[0]})"]
    if g == "id":
        return []
    if g in ("x", "y", "z", "h", "s", "t"):
        return [f"{g}({q[0]})"]
    if g in ("sdg", "tdg"):
        return [f"{g[0]}.adj({q[0]})"]
    if g == "sx":
        return [f"h({q[0]})", f"s({q[0]})", f"h({q[0]})"]
    if g == "sxdg":
        return [f"h({q[0]})", f"s.adj({q[0]})", f"h({q[0]})"]
    if g in ("rx", "ry", "rz"):
        return [f"{g}({A[0]}, {q[0]})"]
    if g in ("p", "phase", "u1"):
        return [f"r1({A[0]}, {q[0]})"]
    if g in ("u3", "u", "U"):
        return [f"u3({A[0]}, {A[1]}, {A[2]}, {q[0]})"]
    if g == "u2":
        return [f"u3({HALF_PI}, {A[0]}, {A[1]}, {q[0]})"]
    if g in ("cx", "CX", "cnot"):
        return [f"x.ctrl({q[0]}, {q[1]})"]
    if g in ("cz", "cy"):
        return [f"{g[1]}.ctrl({q[0]}, {q[1]})"]
    if g == "swap":
        return [f"swap({q[0]}, {q[1]})"]
    if g in ("cp", "cphase", "cu1"):
        return [f"r1.ctrl({A[0]}, {q[0]}, {q[1]})"]
    if g in ("crx", "cry", "crz"):
        return [f"{g[1:]}.ctrl({A[0]}, {q[0]}, {q[1]})"]
    if g in ("rxx", "ryy", "rzz"):  # exp(-i theta/2 P P); exp_pauli(t, ...) is exp(+i t P P)
        return [f"exp_pauli(-0.5 * ({A[0]}), [{q[0]}, {q[1]}], \"{g[1].upper() * 2}\")"]
    raise ValueError(f"no CUDA-Q form for '{g}'")


def ctrl_stmt(op, ctl):
    """the operation controlled by qubit ctl; a global phase of the operation is irrelevant here,
    because ctl is only ever used as a control (or flipped with x) afterwards"""
    g, A, c = op["g"], [aff_text(e) for e in op["a"]], f"q[{ctl}]"
    q = [f"q[{x}]" for x in op["q"]]
    if g == "id":
        return []
    if g in ("x", "y", "z", "h"):
        return [f"{g}.ctrl({c}, {q[0]})"]
    if g in ("s", "sdg", "t", "tdg"):
        ang = {"s": HALF_PI, "sdg": "-" + HALF_PI, "t": QUARTER_PI, "tdg": "-" + QUARTER_PI}[g]
        return [f"r1.ctrl({ang}, {c}, {q[0]})"]
    if g in ("sx", "sxdg"):
        return [f"rx.ctrl({'' if g == 'sx' else '-'}{HALF_PI}, {c}, {q[0]})"]
    if g in ("rx", "ry", "rz"):
        return [f"{g}.ctrl({A[0]}, {c}, {q[0]})"]
    if g in ("p", "phase", "u1"):
        return [f"r1.ctrl({A[0]}, {c}, {q[0]})"]
    if g in ("cx", "CX", "cnot"):
        return [f"x.ctrl([{c}, {q[0]}], {q[1]})"]
    raise ValueError(f"no controlled form for '{g}'")


def kernel_lines(op, ind):
    if op["g"] == "if":
        b, v = op["cond"]
        out = [f"{ind}if {'' if v else 'not '}c{b}:"]
        out += [ln for o in op["then"] for ln in kernel_lines(o, ind + "    ")] or [ind + "    pass"]
        if op["else"]:
            out.append(f"{ind}else:")
            out += [ln for o in op["else"] for ln in kernel_lines(o, ind + "    ")] or [ind + "    pass"]
        return out
    if op["cond"]:
        b, v = op["cond"]
        return [f"{ind}if {'' if v else 'not '}c{b}:"] + ([ind + "    " + s for s in ref_stmt(op)] or [ind + "    pass"])
    return [ind + s for s in ref_stmt(op)]


def kernel_source(name, nq, nc, ops, bits):
    out = ["import cudaq", "", "", "@cudaq.kernel", f"def {name}(p: list[float]){' -> list[bool]' if bits else ''}:",
           f"    q = cudaq.qvector({nq})"]
    if bits:
        out += [f"    c{b} = False" for b in range(nc)]
    for op in ops:
        out += kernel_lines(op, "    ")
    if bits:
        out.append("    return [" + ", ".join(f"c{b}" for b in range(nc)) + "]")
    return "\n".join(out) + "\n"


def flatten(ops):
    """blocks -> one condition per operation (valid because no block writes its own condition bit)"""
    out = []
    for op in ops:
        if op["g"] == "if":
            b, v = op["cond"]
            for o in op["then"]:
                if o["g"] == "measure" and o["c"] == b:
                    raise ValueError("a block measures into its own condition bit")
                out.append(dict(o, cond=(b, v)))
            for o in op["else"]:
                if o["g"] == "measure" and o["c"] == b:
                    raise ValueError("a block measures into its own condition bit")
                out.append(dict(o, cond=(b, 1 - v)))
        else:
            out.append(op)
    return out


def deferred_source(name, nq, nc, ops):
    """unitary circuit equivalent to the dynamic circuit `ops` (flat), and the qubit holding each bit"""
    last = {}
    for i, op in enumerate(ops):
        for x in op["q"]:
            last[x] = i
    src, nxt, body = [None] * nc, nq, []
    for i, op in enumerate(ops):
        g, ctl, flip = op["g"], None, []
        if op["cond"]:
            b, v = op["cond"]
            if src[b] is None:  # the bit is still 0
                if v == 1:
                    continue
            else:
                ctl = src[b]
                flip = [f"x(q[{ctl}])"] if v == 0 else []
        if g == "measure":
            qm, bit = op["q"][0], op["c"]
            if ctl is None:
                if last[qm] == i:
                    src[bit] = qm
                    continue
                body.append(f"x.ctrl(q[{qm}], q[{nxt}])")
            else:
                old = src[bit]
                if old == ctl:
                    raise ValueError("a conditioned measurement writes its own condition bit")
                body += flip + [f"x.ctrl([q[{ctl}], q[{qm}]], q[{nxt}])", f"x(q[{ctl}])"]
                if old is not None:
                    body.append(f"x.ctrl([q[{ctl}], q[{old}]], q[{nxt}])")
                body += [f"x(q[{ctl}])"] + flip
            src[bit] = nxt
            nxt += 1
        elif g == "reset":
            qm = op["q"][0]
            if ctl is None:
                body.append(f"x.ctrl(q[{qm}], q[{nxt}])")
            else:
                body += flip + [f"x.ctrl([q[{ctl}], q[{qm}]], q[{nxt}])"] + flip
            body.append(f"x.ctrl(q[{nxt}], q[{qm}])")
            nxt += 1
        elif ctl is None:
            body += ref_stmt(op)
        else:
            body += flip + ctrl_stmt(op, ctl) + flip
    out = ["import cudaq", "", "", "@cudaq.kernel", f"def {name}(p: list[float]):", f"    q = cudaq.qvector({nxt})"]
    out += ["    " + s for s in body]
    return "\n".join(out) + "\n", nxt, src


RE_MZ = re.compile(r"^    c(\d+) = bool\(mz\(q\[(\d+)\]\)\)$")


def parse_export(text):
    """the operation list of a kernel written by 'fusec export --format cudaq'"""
    lines = text.splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith("def "))
    nq = int(re.match(r"^    q = cudaq\.qvector\((\d+)\)$", lines[i + 1]).group(1))
    ops, cond, nc = [], None, 0
    for ln in lines[i + 2:]:
        if ln.startswith("    return "):
            break
        m = re.match(r"^    c(\d+) = False$", ln)
        if m:
            nc = max(nc, int(m.group(1)) + 1)
            continue
        m = re.match(r"^    if (not )?c(\d+):$", ln)
        if m:
            cond = (int(m.group(2)), 0 if m.group(1) else 1)
            continue
        if ln.startswith("        "):
            if cond is None:
                raise ValueError(f"indented line without a condition: {ln}")
            this, cond = cond, None
        else:
            if cond is not None:
                raise ValueError(f"condition without a body before: {ln}")
            this = None
        s = ln.strip()
        if s == "pass":
            continue
        m = re.match(r"^(x|y|z|h|s|t)\(q\[(\d+)\]\)$", s)
        if m:
            ops.append(Op(m.group(1), [int(m.group(2))], cond=this))
            continue
        m = re.match(r"^(s|t)\.adj\(q\[(\d+)\]\)$", s)
        if m:
            ops.append(Op(m.group(1) + "dg", [int(m.group(2))], cond=this))
            continue
        m = re.match(r"^(rx|ry|rz|r1)\((.+), q\[(\d+)\]\)$", s)
        if m:
            ops.append(Op("p" if m.group(1) == "r1" else m.group(1), [int(m.group(3))], [m.group(2)], cond=this))
            continue
        m = re.match(r"^x\.ctrl\(q\[(\d+)\], q\[(\d+)\]\)$", s)
        if m:
            ops.append(Op("cx", [int(m.group(1)), int(m.group(2))], cond=this))
            continue
        m = re.match(r"^c(\d+) = bool\(mz\(q\[(\d+)\]\)\)$", s)
        if m:
            ops.append(Op("measure", [int(m.group(2))], c=int(m.group(1)), cond=this))
            continue
        m = re.match(r"^reset\(q\[(\d+)\]\)$", s)
        if m:
            ops.append(Op("reset", [int(m.group(1))], cond=this))
            continue
        raise ValueError(f"unexpected line in the exported kernel: {ln}")
    return nq, nc, ops


# ------------------------------------------------------------------ CUDA-Q helpers

def check_precision(dev):
    if args.option == "fp64" and dev.dtype != cp.complex128:
        fail(f"the target returned a state of type {dev.dtype}, not complex128")


def state_to_host(kernel, vals, n, path=None):
    """the state as complex128 in host memory, or in the file `path` (memory-mapped) when given"""
    st = cudaq.get_state(kernel, vals)
    dev = cudaq.to_cupy(st)[0]
    check_precision(dev)
    if path:
        host = np.lib.format.open_memmap(path, mode="w+", dtype=np.complex128, shape=(1 << n,))
    else:
        host = np.empty(1 << n, dtype=np.complex128)
    CH = 1 << 22
    for i in range(0, 1 << n, CH):
        host[i:i + CH] = cp.asnumpy(dev[i:i + CH])
    del dev, st
    release()
    return host


def compare_states(ka, kb, vals, n, spill=None):
    """fidelity, largest amplitude difference and 2-norm difference up to a global phase"""
    a = state_to_host(ka, vals, n, spill)
    st = cudaq.get_state(kb, vals)
    b = cudaq.to_cupy(st)[0]
    check_precision(b)
    if b.size != a.size:
        raise RuntimeError(f"state sizes differ: {a.size} vs {b.size}")
    CH = 1 << 22
    ov, na, nb = 0j, 0.0, 0.0
    for i in range(0, a.size, CH):
        da, db = cp.asarray(a[i:i + CH]), b[i:i + CH].astype(cp.complex128, copy=False)
        ov += complex(cp.vdot(da, db))
        na += float(cp.vdot(da, da).real)
        nb += float(cp.vdot(db, db).real)
    ph = ov / abs(ov) if abs(ov) > 0 else 1.0
    md, d2 = 0.0, 0.0
    for i in range(0, a.size, CH):
        da, db = cp.asarray(a[i:i + CH]), b[i:i + CH].astype(cp.complex128, copy=False)
        d = db - ph * da
        md = max(md, float(cp.abs(d).max()))
        d2 += float(cp.vdot(d, d).real)
    del b, st, a
    release()
    if spill:
        os.remove(spill)
    return abs(ov) ** 2 / (na * nb), md, math.sqrt(d2), na, nb


def bit_distribution(kernel, vals, width, nc, src):
    """distribution over the classical bits of a deferred-measurement circuit (index bit b = bit b)"""
    st = cudaq.get_state(kernel, vals)
    psi = cudaq.to_cupy(st)[0]
    check_precision(psi)
    prob = cp.abs(psi).astype(cp.float64, copy=False)
    cp.multiply(prob, prob, out=prob)
    del psi, st
    release()
    keep = sorted({s for s in src if s is not None})
    other = tuple(width - 1 - x for x in range(width) if x not in keep)  # axis of qubit x is width-1-x
    red = prob.reshape((2,) * width).sum(axis=other) if other else prob.reshape((2,) * width)
    flat = cp.asnumpy(red).reshape(-1)
    del prob, red
    release()
    order = sorted(keep, reverse=True)
    pos = {x: len(order) - 1 - j for j, x in enumerate(order)}
    idx = np.arange(flat.size, dtype=np.int64)
    out = np.zeros(flat.size, dtype=np.int64)
    for b, s in enumerate(src):
        if s is not None:
            out |= ((idx >> pos[s]) & 1) << b
    return np.bincount(out, weights=flat, minlength=1 << nc)


def outcomes(shots):
    return np.array([sum(1 << b for b, v in enumerate(s) if v) for s in shots], dtype=np.int64)


# ------------------------------------------------------------------ statistics

def p_chi2(stat, df):
    return float(chi2_dist.sf(stat, df)) if df > 0 else 1.0


def merge_small(size, minimum):
    """category -> group for a chi-square test: a category of size >= minimum is a group of its own;
    all smaller ones share one group, which also takes the smallest of the other categories until
    its size reaches the minimum (so that no group of a test has an expected count below it)"""
    size = np.asarray(size, float)
    order = [int(i) for i in np.argsort(size, kind="stable")]
    small = [i for i in order if size[i] < minimum]
    big = [i for i in order if size[i] >= minimum]  # ascending
    total = float(sum(size[i] for i in small))
    while small and total < minimum and big:
        i = big.pop(0)
        small.append(i)
        total += float(size[i])
    group = np.zeros(size.size, dtype=np.int64)
    for g, i in enumerate(big):
        group[i] = g + 1
    return group  # group 0 is the pooled one (possibly empty)


def homogeneity(a, b, min_total=10.0):
    """chi-square test that two count vectors come from one distribution; categories seen fewer than
    min_total times in both samples together are pooled (expected count >= 5 per sample when the
    two samples have the same size)"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    k = (a + b) > 0
    a, b = a[k], b[k]
    g = merge_small(a + b, min_total)
    A, B = np.bincount(g, weights=a), np.bincount(g, weights=b)
    k = (A + B) > 0
    A, B = A[k], B[k]
    if A.size < 2:
        return 1.0
    na, nb = A.sum(), B.sum()
    T = A + B
    ea, eb = T * na / (na + nb), T * nb / (na + nb)
    return p_chi2(float(((A - ea) ** 2 / ea).sum() + ((B - eb) ** 2 / eb).sum()), A.size - 1)


def goodness(obs, exp, min_exp=5.0):
    """chi-square goodness of fit; categories expected fewer than min_exp times are pooled (see
    merge_small). A category of exact probability 0 (expected below 1e-12 of the shots) that was
    observed makes the test fail outright (p = 0)."""
    obs, exp = np.asarray(obs, float), np.asarray(exp, float)
    if ((exp < 1e-12 * max(obs.sum(), 1.0)) & (obs > 0)).any():
        return 0.0
    g = merge_small(exp, min_exp)
    O, E = np.bincount(g, weights=obs), np.bincount(g, weights=exp)
    k = E > 0
    if (O[~k] > 0).any():
        return 0.0
    O, E = O[k], E[k]
    if E.size < 2:
        return 1.0
    return p_chi2(float(((O - E) ** 2 / E).sum()), E.size - 1)


def two_sample_tests(xs, ys, nc):
    keys, inv = np.unique(np.concatenate([xs, ys]), return_inverse=True)
    ca = np.bincount(inv[:xs.size], minlength=keys.size)
    cb = np.bincount(inv[xs.size:], minlength=keys.size)
    ps = [homogeneity(ca, cb)]
    bx = ((xs[:, None] >> np.arange(nc)) & 1).astype(np.int64)
    by = ((ys[:, None] >> np.arange(nc)) & 1).astype(np.int64)
    for b in range(nc):
        ps.append(homogeneity(np.bincount(bx[:, b], minlength=2), np.bincount(by[:, b], minlength=2)))
    for a in range(nc):
        for b in range(a + 1, nc):
            ps.append(homogeneity(np.bincount(bx[:, a] * 2 + bx[:, b], minlength=4), np.bincount(by[:, a] * 2 + by[:, b], minlength=4)))
    return ps


def one_sample_tests(xs, P, nc):
    S = xs.size
    cnt = np.bincount(xs, minlength=P.size)
    impossible = int((cnt[P < 1e-12] > 0).sum())
    ps = [goodness(cnt, S * P)]
    idx = np.arange(P.size, dtype=np.int64)
    bp = ((idx[:, None] >> np.arange(nc)) & 1).astype(np.int8)
    bx = ((xs[:, None] >> np.arange(nc)) & 1).astype(np.int64)
    for b in range(nc):
        p1 = float(P[bp[:, b] == 1].sum())
        ps.append(goodness(np.bincount(bx[:, b], minlength=2), [S * (1 - p1), S * p1]))
    for a in range(nc):
        for b in range(a + 1, nc):
            pab = np.bincount(bp[:, a].astype(np.int64) * 2 + bp[:, b], weights=P, minlength=4)
            ps.append(goodness(np.bincount(bx[:, a] * 2 + bx[:, b], minlength=4), S * pab))
    return ps, impossible


# ------------------------------------------------------------------ reference self-check

def matrices():
    c, s = math.cos, math.sin
    I2 = np.eye(2)
    X = np.array([[0, 1], [1, 0]], complex)
    Y = np.array([[0, -1j], [1j, 0]])
    Z = np.diag([1, -1]).astype(complex)
    H = np.array([[1, 1], [1, -1]], complex) / math.sqrt(2)
    S = np.diag([1, 1j])
    T = np.diag([1, np.exp(1j * math.pi / 4)])
    SX = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]])

    def RX(t): return np.array([[c(t / 2), -1j * s(t / 2)], [-1j * s(t / 2), c(t / 2)]])
    def RY(t): return np.array([[c(t / 2), -s(t / 2)], [s(t / 2), c(t / 2)]], complex)
    def RZ(t): return np.diag([np.exp(-0.5j * t), np.exp(0.5j * t)])
    def P(t): return np.diag([1, np.exp(1j * t)])
    def U(t, f, l): return np.array([[c(t / 2), -np.exp(1j * l) * s(t / 2)], [np.exp(1j * f) * s(t / 2), np.exp(1j * (f + l)) * c(t / 2)]])
    def ctl(m): return np.block([[I2, np.zeros((2, 2))], [np.zeros((2, 2)), m]])
    def pp(m, t): return c(t / 2) * np.eye(4) - 1j * s(t / 2) * np.kron(m, m)

    one = {"h": lambda a: H, "x": lambda a: X, "y": lambda a: Y, "z": lambda a: Z, "s": lambda a: S, "sdg": lambda a: S.conj().T,
           "t": lambda a: T, "tdg": lambda a: T.conj().T, "sx": lambda a: SX, "sxdg": lambda a: SX.conj().T,
           "rx": lambda a: RX(a[0]), "ry": lambda a: RY(a[0]), "rz": lambda a: RZ(a[0]), "p": lambda a: P(a[0]),
           "phase": lambda a: P(a[0]), "u1": lambda a: P(a[0]), "u3": lambda a: U(*a), "u": lambda a: U(*a), "U": lambda a: U(*a),
           "u2": lambda a: U(math.pi / 2, a[0], a[1])}
    two = {"cx": lambda a: ctl(X), "cz": lambda a: ctl(Z), "cy": lambda a: ctl(Y),
           "swap": lambda a: np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], complex),
           "cp": lambda a: ctl(P(a[0])), "crx": lambda a: ctl(RX(a[0])), "cry": lambda a: ctl(RY(a[0])), "crz": lambda a: ctl(RZ(a[0])),
           "rxx": lambda a: pp(X, a[0]), "ryy": lambda a: pp(Y, a[0]), "rzz": lambda a: pp(Z, a[0])}
    return one, two


def apply_np(st, m, qubits, n):
    k = len(qubits)
    ax = [n - 1 - q for q in qubits]
    out = np.tensordot(m.reshape((2,) * (2 * k)), st, axes=(list(range(k, 2 * k)), ax))
    return np.moveaxis(out, list(range(k)), ax)


def self_check(tmp):
    """every CUDA-Q form used above against the OpenQASM 3 matrix of the gate, on 3 qubits"""
    one, two = matrices()
    pv = [0.37, -1.21, 2.03]
    th = [(repr(pv[0]), ()), (repr(pv[1]), ()), (repr(pv[2]), ())]
    cases = []
    for g in one:
        na = {"rx": 1, "ry": 1, "rz": 1, "p": 1, "phase": 1, "u1": 1, "u3": 3, "u": 3, "U": 3, "u2": 2}.get(g, 0)
        cases.append(("plain", Op(g, [1], th[:na]), one[g](pv[:na]), [1]))
        if g in ("x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "sxdg", "rx", "ry", "rz", "p"):
            cases.append(("ctrl", Op(g, [0], th[:na]), None, [2, 0]))
    for g in two:
        na = 0 if g in ("cx", "cz", "cy", "swap") else 1
        cases.append(("plain", Op(g, [2, 0], th[:na]), two[g](pv[:na]), [2, 0]))
    cases.append(("ctrl", Op("cx", [1, 0]), None, [2, 1, 0]))
    src = ["import cudaq", ""]
    for i, (mode, op, _, qs) in enumerate(cases):
        src += ["", "@cudaq.kernel", f"def k{i}():", "    q = cudaq.qvector(3)"]
        src += [f"    ry({0.3 + 0.5 * j!r}, q[{j}])\n    rz({0.2 + 0.7 * j!r}, q[{j}])" for j in range(3)]
        src += ["    " + s for s in (ref_stmt(op) if mode == "plain" else ctrl_stmt(op, qs[0]))]
    path = os.path.join(tmp, "selfcheck_kernels.py")
    with open(path, "w") as f:
        f.write("\n".join(src) + "\n")
    mod = load(path, "selfcheck_kernels")
    worst = 0.0
    for i, (mode, op, m, qs) in enumerate(cases):
        st = np.zeros((2, 2, 2), complex)
        st[0, 0, 0] = 1
        for j in range(3):
            st = apply_np(st, one["ry"]([0.3 + 0.5 * j]), [j], 3)
            st = apply_np(st, one["rz"]([0.2 + 0.7 * j]), [j], 3)
        if mode == "plain":
            st = apply_np(st, m, qs, 3)
        else:  # controlled form: control qs[0] on the operation's matrix (up to the operation's global phase)
            g = op["g"]
            if g == "cx":
                big = np.block([[np.eye(4), np.zeros((4, 4))], [np.zeros((4, 4)), two["cx"](None)]])
                st = apply_np(st, big, qs, 3)
            else:
                mm = one[g](pv[:1])
                if g in ("sx", "sxdg"):
                    mm = one["rx"]([math.pi / 2 if g == "sx" else -math.pi / 2])
                elif g in ("s", "sdg", "t", "tdg"):
                    mm = one["p"]([{"s": math.pi / 2, "sdg": -math.pi / 2, "t": math.pi / 4, "tdg": -math.pi / 4}[g]])
                big = np.block([[np.eye(2), np.zeros((2, 2))], [np.zeros((2, 2)), mm]])
                st = apply_np(st, big, qs, 3)
        ref = st.reshape(-1)
        got = np.array(cudaq.get_state(getattr(mod, f"k{i}")))
        ov = np.vdot(ref, got)
        err = float(np.max(np.abs(got - ov / abs(ov) * ref)))
        worst = max(worst, err)
        if err > 1e-12:
            fail(f"reference self-check: CUDA-Q form of '{op['g']}' ({mode}) differs from the OpenQASM 3 matrix by {err:.3e}")
    return len(cases), worst


def dynamic_self_check(tmp, count):
    """the deferred-measurement reference against fusec's own exact branch enumeration ('fusec probs'),
    on small circuits of the same generator: source and final circuit each; exact to TOL"""
    global rng
    saved, rng = rng, random.Random(args.seed + 1)
    worst, ncirc = 0.0, 0
    try:
        for i in range(count):
            nq = 4 + i % 4
            nc = nq + 2 + i % 3
            K = 3
            G, _, _ = gen_dynamic(nq, nc, K, nq + 10)
            fz = os.path.join(tmp, f"ref{i:02d}.fz")
            with open(fz, "w") as f:
                f.write(fz_model(f"ref{i:02d}", nq, nc, K, G.ops))
            vals = [rng.uniform(-math.pi, math.pi) for _ in range(K)]
            inputs = ",".join(repr(v) for v in vals)
            xnq, xnc, xops = parse_export(run([args.fusec, "export", fz, "--format", "cudaq"]))
            for tag, ops, extra in (("source", flatten(G.ops), ["--source"]), ("final", xops, [])):
                text, width, bmap = deferred_source("dfr", nq, nc, ops)
                path = os.path.join(tmp, f"ref{i:02d}_{tag}.py")
                with open(path, "w") as f:
                    f.write(text)
                P = bit_distribution(load(path, f"ref{i:02d}_{tag}").dfr, vals, width, nc, bmap)
                Q = np.array([float(x) for x in run([args.fusec, "probs", fz, "--inputs", inputs] + extra).split()])
                if Q.size != P.size:
                    fail(f"reference self-check: 'fusec probs' printed {Q.size} values for {nc} bits")
                d = float(np.max(np.abs(P - Q)))
                worst = max(worst, d)
                if not d < args.tol:
                    fail(f"reference self-check: deferred-measurement distribution of ref{i:02d} ({tag}) differs from "
                         f"'fusec probs' by {d:.3e} (files kept with --keep)")
            ncirc += 1
    finally:
        rng = saved
    return ncirc, worst


# ------------------------------------------------------------------ main

def check_report(fz, dynamic):
    out = run([args.fusec, "check", fz])
    m = re.search(r"(\d+) operations after peephole optimisation \((\d+) as written\)", out)
    v = re.search(r"translation validation: (.*)", out)
    if not m or not v:
        fail(f"{fz}: unexpected 'fusec check' report:\n{out}")
    circ_line = next(ln for ln in out.splitlines() if ln.startswith("circuit"))
    if ("dynamic" in circ_line) != dynamic:
        fail(f"{fz}: fusec classifies the circuit as {'dynamic' if not dynamic else 'static'}:\n{circ_line}")
    if not v.group(1).startswith("skipped"):
        fail(f"{fz}: expected fusec's own validation to be skipped, the report says: {v.group(1)}")
    after, written = int(m.group(1)), int(m.group(2))
    if written - after <= 0:
        fail(f"{fz}: the optimiser removed or merged nothing ({written} -> {after})")
    return after, written, v.group(1)


def pat_text(pat):
    return ", ".join(f"{k} {v}" for k, v in sorted(pat.items()))


def static_case(i, n_req, tmp):
    lo = span(args.static_qubits)[0]
    n, note = n_req, ""

    def host_ok(need):
        if args.host_copy == "ram":
            return host_free_gib() >= need + 0.5 + args.host_reserve_gib
        return args.host_copy == "disk" or host_free_gib() >= need + 0.5 + args.host_reserve_gib or \
            shutil.disk_usage(tmp).free / 2**30 >= need + 1.0

    while n > lo:
        need = 16 * 2**n / 2**30
        if gpu_free_gib() >= 1.15 * need + 0.5 + args.gpu_reserve_gib and host_ok(need):
            break
        n -= 1
    if n != n_req:
        note = f" (made narrower from {n_req}: free GPU memory {gpu_free_gib():.1f} GiB, free host memory {host_free_gib():.1f} GiB)"
    need = 16 * 2**n / 2**30
    spill = None
    if args.host_copy == "disk" or (args.host_copy == "auto" and host_free_gib() < need + 0.5 + args.host_reserve_gib):
        spill = os.path.join(tmp, f"s{i:02d}_state_a.npy")
        note += f" (first state kept in a file, free host memory {host_free_gib():.1f} GiB)"
    K = rng.randint(4, 8)
    G, perm = gen_static(n, K, int(args.static_ops * n))
    name = f"s{i:02d}"
    fz = os.path.join(tmp, name + ".fz")
    with open(fz, "w") as f:
        f.write(fz_model(f"wide_{name}", n, n, K, G.ops))
    after, written, _ = check_report(fz, False)
    exported = run([args.fusec, "export", fz, "--format", "cudaq"])
    lines = exported.splitlines()
    ret = next(k for k, ln in enumerate(lines) if ln.startswith("    return ["))
    j = ret
    while RE_MZ.match(lines[j - 1]):
        j -= 1
    meas = {int(b): int(q) for b, q in (RE_MZ.match(ln).groups() for ln in lines[j:ret])}
    if any(RE_MZ.match(ln) for ln in lines[:j]) or "mz(" in "\n".join(lines[:j]):
        fail(f"{name}: the exported static kernel measures before its last gate")
    if meas != {b: q for b, q in enumerate(perm)}:
        fail(f"{name}: measurement map of the export {meas} differs from the circuit's {dict(enumerate(perm))}")
    body = lines[:j]
    if args.perturb:
        k = max(k for k, ln in enumerate(body) if re.match(r"^    r[xy]\(.+, q\[\d+\]\)$", ln))
        body[k] = re.sub(r"^    (r[xy])\((.+), (q\[\d+\])\)$", r"    \1((\2) + 0.001, \3)", body[k])
    fin_path = os.path.join(tmp, f"{name}_final.py")
    with open(fin_path, "w") as f:
        f.write("\n".join(body + lines[ret:]) + "\n")
    src_path = os.path.join(tmp, f"{name}_source.py")
    with open(src_path, "w") as f:
        f.write(kernel_source("src", n, n, [op for op in G.ops if op["g"] != "measure"], False))
    fin, src = load(fin_path, f"{name}_final"), load(src_path, f"{name}_source")
    res, used = [], []
    for t in range(args.param_sets):
        vals = [rng.uniform(-math.pi, math.pi) * (3.0 if t % 2 else 1.0) for _ in range(K)]
        F, md, d2, na, nb = compare_states(src.src, fin.qc, vals, n, spill)
        res.append((abs(1 - F), md, d2, max(abs(na - 1), abs(nb - 1))))
        used.append(vals)
        if not (abs(1 - F) < args.tol and md < args.tol):
            fail(f"{name} ({n} qubits), parameter set {t}: 1 - F = {1 - F:.3e}, largest amplitude difference {md:.3e} "
                 f"(files kept with --keep)")
    w1 = max(r[0] for r in res)
    wm = max(r[1] for r in res)
    w2 = max(r[2] for r in res)
    print(f"static  {name}: {n:2d} qubits{note}, {K} inputs; {written} operations as written -> {after} after optimisation "
          f"({written - after} removed or merged); fusec check: validation skipped; {len(res)} parameter sets on {TARGET}: "
          f"|1-F| <= {w1:.1e}, max |amplitude difference| {wm:.1e}, 2-norm {w2:.1e}; patterns: {pat_text(G.pat)}")
    sys.stdout.flush()
    RECORDS.append(dict(kind="static", name=name, qubits=n, requested_qubits=n_req, inputs=used, written=written, after=after,
                        one_minus_f=[r[0] for r in res], max_amplitude_difference=[r[1] for r in res],
                        two_norm=[r[2] for r in res], norm_error=[r[3] for r in res]))
    return n, written - after, w1, wm, len(res)


def dynamic_case(i, nq, nc, tmp):
    K = rng.randint(3, 6)
    G, perm, _ = gen_dynamic(nq, nc, K, args.max_deferred)
    name = f"d{i:02d}"
    fz = os.path.join(tmp, name + ".fz")
    with open(fz, "w") as f:
        f.write(fz_model(f"wide_{name}", nq, nc, K, G.ops))
    after, written, _ = check_report(fz, True)
    exported = run([args.fusec, "export", fz, "--format", "cudaq"])
    if args.perturb:
        exported = re.sub(r"(?m)^    if (not )?c(\d+):$", lambda m: f"    if {'' if m.group(1) else 'not '}c{m.group(2)}:", exported)
    fin_path = os.path.join(tmp, f"{name}_final.py")
    with open(fin_path, "w") as f:
        f.write(exported)
    src_path = os.path.join(tmp, f"{name}_source.py")
    with open(src_path, "w") as f:
        f.write(kernel_source("src", nq, nc, G.ops, True))
    xnq, xnc, xops = parse_export(exported)
    if (xnq, xnc) != (nq, nc):
        fail(f"{name}: export has {xnq} qubits / {xnc} bits, the circuit {nq} / {nc}")
    dsrc, wsrc, srcmap = deferred_source("dfr", nq, nc, flatten(G.ops))
    dfin, wfin, finmap = deferred_source("dfr", nq, nc, xops)
    for tag, text in (("source", dsrc), ("final", dfin)):
        with open(os.path.join(tmp, f"{name}_deferred_{tag}.py"), "w") as f:
            f.write(text)
    if max(wsrc, wfin) > args.max_deferred + 2:
        fail(f"{name}: deferred circuits too wide ({wsrc}, {wfin})")
    vals = [rng.uniform(-math.pi, math.pi) for _ in range(K)]
    k_src, k_fin = load(src_path, f"{name}_source"), load(fin_path, f"{name}_final")
    k_dsrc = load(os.path.join(tmp, f"{name}_deferred_source.py"), f"{name}_deferred_source")
    k_dfin = load(os.path.join(tmp, f"{name}_deferred_final.py"), f"{name}_deferred_final")
    P_src = bit_distribution(k_dsrc.dfr, vals, wsrc, nc, srcmap)
    P_fin = bit_distribution(k_dfin.dfr, vals, wfin, nc, finmap)
    dmax = float(np.max(np.abs(P_src - P_fin)))
    tvd = 0.5 * float(np.abs(P_src - P_fin).sum())
    if abs(P_src.sum() - 1) > 1e-9 or abs(P_fin.sum() - 1) > 1e-9:
        fail(f"{name}: exact distributions are not normalised ({P_src.sum()}, {P_fin.sum()})")
    xs = outcomes(cudaq.run(k_src.src, vals, shots_count=args.shots))
    ys = outcomes(cudaq.run(k_fin.qc, vals, shots_count=args.shots))
    p2 = two_sample_tests(xs, ys, nc)
    p_s, imp_s = one_sample_tests(xs, P_src, nc)
    p_f, imp_f = one_sample_tests(ys, P_fin, nc)
    worst = min(min(p2), min(p_s), min(p_f))
    problems = []
    if not dmax < args.tol:
        problems.append(f"exact outcome distributions differ: largest |dp| {dmax:.3e}, TVD {tvd:.3e}")
    if imp_s or imp_f:
        problems.append(f"cudaq.run produced {imp_s} + {imp_f} outcome(s) of exact probability 0")
    if worst < args.alpha:
        problems.append(f"smallest p-value {worst:.2e} below {args.alpha:g} (two-sample {min(p2):.2e}, "
                        f"source vs exact {min(p_s):.2e}, final vs exact {min(p_f):.2e}; {args.shots} shots per kernel)")
    if problems:
        fail(f"{name} ({nq} qubits, {nc} bits): " + "; ".join(problems))
    nmeas = sum(1 for op in flatten(G.ops) if op["g"] == "measure")
    nres = sum(1 for op in flatten(G.ops) if op["g"] == "reset")
    ncond = sum(1 for op in flatten(G.ops) if op["cond"])
    print(f"dynamic {name}: {nq:2d} qubits, {nc:2d} bits, {K} inputs, {nmeas} measurements, {nres} resets, {ncond} conditioned; "
          f"{written} operations as written -> {after} after optimisation ({written - after} removed or merged); "
          f"fusec check: validation skipped; deferred widths {wsrc}/{wfin}; exact: max |dp| {dmax:.1e}, TVD {tvd:.1e}; "
          f"cudaq.run {args.shots}+{args.shots} shots on {TARGET}: smallest p two-sample {min(p2):.2e}, source vs exact {min(p_s):.2e}, "
          f"final vs exact {min(p_f):.2e} ({len(p2) + len(p_s) + len(p_f)} tests); patterns: {pat_text(G.pat)}")
    sys.stdout.flush()
    RECORDS.append(dict(kind="dynamic", name=name, qubits=nq, bits=nc, inputs=vals, measurements=nmeas, resets=nres,
                        conditioned=ncond, written=written, after=after, deferred_widths=[wsrc, wfin], exact_max_dp=dmax,
                        exact_tvd=tvd, shots=args.shots, p_two_sample=p2, p_source_exact=p_s, p_final_exact=p_f))
    return dmax, tvd, worst, len(p2) + len(p_s) + len(p_f), written - after


def main():
    tmpobj = None
    if args.keep:
        os.makedirs(args.keep, exist_ok=True)
        tmp = args.keep
    else:
        tmpobj = tempfile.TemporaryDirectory()
        tmp = tmpobj.name
    sys.path.insert(0, tmp)
    nself, wself = self_check(tmp)
    print(f"reference self-check: {nself} CUDA-Q gate forms agree with the OpenQASM 3 matrices on 3 qubits "
          f"(largest difference {wself:.1e}) on {TARGET}")
    sys.stdout.flush()
    if args.dynamic and args.ref_dynamic:
        nref, wref = dynamic_self_check(tmp, args.ref_dynamic)
        print(f"reference self-check: deferred-measurement distributions of {nref} small dynamic circuits (4-7 qubits, "
              f"source and final) agree with 'fusec probs' (branch enumeration) to {wref:.1e}")
        sys.stdout.flush()
    try:
        stat = []
        lo, hi = span(args.static_qubits)
        for i in range(args.static):
            n = lo if args.static == 1 else round(lo + (hi - lo) * i / (args.static - 1))
            stat.append(static_case(i, n, tmp))
        dyn = []
        qlo, qhi = span(args.dynamic_qubits)
        blo, bhi = span(args.dynamic_bits)
        for i in range(args.dynamic):
            nq = qlo if args.dynamic == 1 else round(qlo + (qhi - qlo) * i / (args.dynamic - 1))
            nc = max(nq + 2, rng.randint(blo, bhi))
            dyn.append(dynamic_case(i, nq, nc, tmp))
    finally:
        if tmpobj:
            tmpobj.cleanup()
    parts = []
    if stat:
        parts.append(f"{len(stat)} static circuits ({min(s[0] for s in stat)}-{max(s[0] for s in stat)} qubits, "
                     f"{sum(s[4] for s in stat)} state pairs; {min(s[1] for s in stat)}-{max(s[1] for s in stat)} operations removed or merged "
                     f"per circuit; worst |1-F| {max(s[2] for s in stat):.1e}, worst amplitude difference {max(s[3] for s in stat):.1e})")
    if dyn:
        parts.append(f"{len(dyn)} dynamic circuits ({min(d[4] for d in dyn)}-{max(d[4] for d in dyn)} operations removed or merged per circuit; "
                     f"worst exact |dp| {max(d[0] for d in dyn):.1e}; {sum(d[3] for d in dyn)} statistical tests, smallest p-value "
                     f"{min(d[2] for d in dyn):.2e}, threshold {args.alpha:g})")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"target": TARGET, "seed": args.seed, "tol": args.tol, "alpha": args.alpha, "circuits": RECORDS}, f, indent=1)
    print("translation check: " + " and ".join(parts) + ": OK")


main()
