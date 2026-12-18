#!/usr/bin/env python3
"""Accuracy of fusec's matrix-product-state backend when it reaches chi, against the exact state on the GPU.

The mps backend (runtime/backend_mps.c) keeps at most chi singular values at every bond. When it has
to drop more, it renormalises the state and reports the largest relative weight it dropped ("largest
discarded weight" in the backend line); results with weight 0 are exact up to rounding. This script
measures how far the approximate results are from the exact ones for random brickwork circuits.

Circuits. N qubits on a line (default 16, 20, 24 and 26) and D layers (default 4, 8, 12 and 16).
Every layer applies rz and ry with random angles to every qubit, then cx (random direction) on the
pairs (i, i+1), i even in even layers and odd in odd layers. The number of layers sets how much
entanglement the circuit builds up: in the brick family a bond has been crossed by at most ceil(D/2)
cx after D layers, so it needs at most 2^ceil(D/2) singular values, 4, 16, 64 and 256 for the default
depths; with the default chi list, depths 4, 8 and 12 are truncated at the smaller chi and exact from
chi 4, 16 and 64 on, and depth 16 may be truncated at every chi. Two families (--families):
  brick: exactly that. All cx act on neighbours, so the backend never moves a qubit and every cx is
    one two-site update.
  long: the same, but in every layer a fraction (--long-fraction, default 0.25) of the pairs is
    replaced by a cx between a qubit and one 2 to 6 places away that has no cx in that layer yet.
    The backend brings such a pair together by moving one qubit with swaps (each one a two-site
    update that may truncate) and keeps the new order, so later neighbour pairs may need moves too.
Each circuit is written as .fz with one sample statement and no inputs.

For every circuit:
  exact: the final circuit of 'fusec export --format cudaq', without its final measurements, run
    with cudaq.get_state on the GPU target 'nvidia' in fp64.
  approximate: tests/gpu/mps_probe.c (compiled here) runs runtime/backend_mps.c unchanged on the
    operations of 'fusec ir --json' for every chi of the list (default 2, 4, 8, 16, 32, 64), takes the
    weight w_k discarded by every operation and writes the tensors; they are contracted into a state
    vector on the GPU (and put back into the order of the logical qubits when the backend moved some).
  measures (exact psi, approximate phi, p = |amplitude|^2): 1 - F with F = |<psi|phi>|^2; the total
    variation distance TVD = 1/2 sum |p_phi - p_psi| over all 2^N outcomes; the largest |p_phi - p_psi|
    of one outcome; the largest relative error of the probabilities of the K most probable outcomes;
    the largest error of <Z_i> over all qubits and of <Z_i Z_j> over all pairs of qubits.
  checks (the script fails if one does not hold):
    - weight 0 (nothing discarded): |1 - F| and the largest |p_phi - p_psi| below 1e-9;
    - weight > 0: arccos(sqrt(F)) <= sum_k arcsin(sqrt(w_k)), i.e. 1 - F <= sin^2(sum_k arcsin(sqrt(w_k))).
      Every truncation of the backend keeps the fidelity 1 - w_k with the state just before it when it
      truncates in canonical form, and the angle between states obeys the triangle inequality, so this
      holds in exact arithmetic; a violation would mean that the backend truncates differently from
      what it reports. In the long family a cx d places apart makes d two-site updates and only the
      largest weight w of them is known, so d * arcsin(sqrt(w)) is used for it (an upper bound);
    - the probe's largest bond is at most chi and its running maximum equals the per-operation one;
      it made one two-site update per cx plus one per move (no move in the brick family), and its
      final order of the qubits is a permutation;
    - consistency of the measures: TVD <= sqrt(1 - F) (the trace distance of two pure states bounds
      the difference of any outcome distribution), and the approximate state is normalised;
    - shots (circuits up to --e2e-max-qubits qubits): the program built with 'fusec build --backend
      mps' and run with --opt chi=E2E_CHI reports the same largest bond and largest discarded weight
      as the probe, and its shots agree with the probe's approximate distribution |phi|^2 (chi-square
      goodness-of-fit tests on every qubit and every pair of qubits, categories expected fewer than
      5 times pooled, every p-value above ALPHA).
  reported, not checked (per chi and family, and over all truncated cases), with the number of cases
    in which each relation held and the largest ratio of the two sides:
    - with the per-operation weights, which only the probe sees: 1 - F <= sum_k w_k and
      TVD <= sqrt(sum_k w_k);
    - with the numbers a user sees, w = the largest discarded weight of the backend line and n2 = the
      number of two-qubit operations in the report of 'fusec check' (the cx; in the long family the
      backend makes more two-site updates than that, which a user does not see):
      1 - F <= n2 * w, TVD <= sqrt(n2 * w), max(max|d<Z>|, max|d<ZZ>|) <= sqrt(n2 * w), and the
      largest max|d<Z>| / w and max|d<ZZ>| / w.
    These relations are not theorems (the triangle inequality above allows 1 - F to grow like
    (sum_k sqrt(w_k))^2 when the truncation errors add up coherently). Comparisons allow for rounding
    (relative 1e-9), since some hold with equality when a single operation truncated. This is an
    empirical characterisation of these circuit families, not a bound for other circuits.

Needs: cudaq with a GPU target, cupy, numpy, scipy, a C compiler (CC, default cc). A 26-qubit circuit
needs about 2.4 GiB of GPU memory (2 GiB with --families brick) and 1.5 GiB of host memory. Free GPU
memory is the smaller of what CUDA and nvidia-smi report.
Usage: python3 mps_accuracy.py [--qubits 16,20,24,26] [--depths 4,8,12,16] [--chis 2,4,8,16,32,64]
       [--families brick,long] [--instances 1] [--e2e-shots 200000] [--jobs 4] [--seed S]
       [--keep DIR] [--json FILE]
"""
import argparse, concurrent.futures, ctypes, gc, glob, importlib.util, json, math, os, random, re, subprocess, sys, tempfile, warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--fusec", default=os.path.join(ROOT, "fusec"))
ap.add_argument("--cc", default=os.environ.get("CC", "cc"))
ap.add_argument("--qubits", default="16,20,24,26", help="qubit counts, comma separated")
ap.add_argument("--depths", default="4,8,12,16", help="brickwork layers, comma separated")
ap.add_argument("--chis", default="2,4,8,16,32,64", help="bond-dimension limits, comma separated (1..256)")
ap.add_argument("--families", default="brick,long", help="circuit families, comma separated: brick, long")
ap.add_argument("--long-fraction", type=float, default=0.25, help="share of the cx pairs made long-range in the long family")
ap.add_argument("--instances", type=int, default=1, help="random circuits per (family, qubits, layers)")
ap.add_argument("--top", type=int, default=16, help="number of most probable outcomes whose probabilities are compared")
ap.add_argument("--e2e-max-qubits", type=int, default=20, help="largest circuit run as a generated program with shots")
ap.add_argument("--e2e-chi", type=int, default=8, help="chi of the generated programs")
ap.add_argument("--e2e-shots", type=int, default=200000, help="shots of the generated programs (at most 1000000)")
ap.add_argument("--alpha", type=float, default=1e-6, help="smallest acceptable p-value of a single statistical test")
ap.add_argument("--tol", type=float, default=1e-9, help="tolerance when nothing was discarded")
ap.add_argument("--jobs", type=int, default=4, help="probe processes run at the same time")
ap.add_argument("--target", default="nvidia", help="CUDA-Q target")
ap.add_argument("--option", default="fp64", help="option of the CUDA-Q target ('' for none)")
ap.add_argument("--gpu-reserve-gib", type=float, default=3.0, help="GPU memory to leave free for other processes")
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--keep", default=None, help="keep the generated files in this directory")
ap.add_argument("--json", default=None, help="write every measured row to this file")
args = ap.parse_args()
QUBITS = [int(x) for x in args.qubits.split(",")]
DEPTHS = [int(x) for x in args.depths.split(",")]
CHIS = [int(x) for x in args.chis.split(",")]
FAMILIES = [x for x in args.families.split(",") if x]
if not FAMILIES or any(f not in ("brick", "long") for f in FAMILIES):
    sys.exit("FAIL --families takes brick and/or long")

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
TARGET = args.target + (f" ({args.option})" if args.option else "")
RE_MZ = re.compile(r"^    c(\d+) = bool\(mz\(q\[(\d+)\]\)\)$")
GATES = ["id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "sxdg", "rx", "ry", "rz", "p", "cx"]  # order of fz_abi.h


def fail(msg):
    print(f"FAIL {msg}")
    sys.exit(1)


def run(cmd, **kw):
    out = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if out.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}: exit {out.returncode}: {out.stderr.strip()[-2000:]}")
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


# ------------------------------------------------------------------ circuits

def brickwork(n, depth, rnd, family):
    lines, ncx, nlong = [], 0, 0
    for layer in range(depth):
        for q in range(n):
            lines.append(f"rz({rnd.uniform(-math.pi, math.pi)!r}) q[{q}];")
            lines.append(f"ry({rnd.uniform(-math.pi, math.pi)!r}) q[{q}];")
        pairs = [(i, i + 1) for i in range(layer % 2, n - 1, 2)]
        if family == "long":
            busy = {x for p in pairs for x in p}
            for k, (i, j) in enumerate(pairs):
                if rnd.random() < args.long_fraction:
                    far = [x for x in range(n) if 2 <= abs(x - i) <= 6 and x not in busy]  # j is next to i
                    if far:
                        x = rnd.choice(far)
                        busy.discard(j)
                        busy.add(x)
                        pairs[k] = (i, x)
                        nlong += 1
        for i, j in pairs:
            a, b = (i, j) if rnd.random() < 0.5 else (j, i)
            lines.append(f"cx q[{a}], q[{b}];")
            ncx += 1
    return lines, ncx, nlong


def model(name, n, body, shots):
    return (f"model {name};\ndt = 1*ms;\ncircuit qc {{\n  qubit[{n}] q;\n  bit[{n}] c;\n  " + "\n  ".join(body) +
            f"\n  c = measure q;\n}}\nloop {{\n  m = sample qc() shots {shots};\n}}\n")


def probe_input(ir, path):
    c = ir["circuits"][0]
    if c["dynamic"] or c["inputs"] or c["slots"] or c["meas"] != list(range(c["nq"])):
        fail(f"{path}: unexpected circuit in the IR (dynamic, inputs or measurement map)")
    lines = [f"{c['nq']} 0 {len(c['ops'])}"]
    for o in c["ops"]:
        q = o["q"]
        lines.append(f"{GATES.index(o['g'])} {q[0]} {q[1] if len(q) > 1 else 0} -1 {float(o.get('angle', 0.0))!r}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return sum(1 for o in c["ops"] if o["g"] == "cx"), len(c["ops"])


def run_probe(exe, inp, chi, out):
    text = run([exe, inp, str(chi), out])
    stats = dict(kv.split("=", 1) for kv in text.split("\n")[0].split())
    return {k: (float(v) if k in ("discarded_max", "reported_max", "discarded_sum", "angle_sum", "angle_bound") else int(v))
            for k, v in stats.items()}


def read_mps(path):
    raw = open(path, "rb").read()
    n = int(np.frombuffer(raw, np.int32, 1, 0)[0])
    D = np.frombuffer(raw, np.int32, n + 1, 4).astype(int)
    at = np.frombuffer(raw, np.int32, n, 4 + 4 * (n + 1)).astype(int)
    off, tensors = 8 * n + 8, []
    for p in range(n):
        cnt = D[p] * 2 * D[p + 1]
        tensors.append(np.frombuffer(raw, np.complex128, cnt, off).reshape(D[p], 2, D[p + 1]))
        off += 16 * cnt
    if off != len(raw):
        fail(f"{path}: {len(raw) - off} unexpected bytes after the tensors")
    return n, D, at, tensors


def contract(n, tensors):
    """state vector of the chain; index bit p = state of site p (sites 0..h-1 from the left, the rest
    from the right, joined by one matrix product)"""
    h = n // 2
    L = cp.ones((1, 1), cp.complex128)
    for p in range(h):
        A = cp.asarray(tensors[p])
        out = cp.empty((2, L.shape[0], A.shape[2]), cp.complex128)
        for s in (0, 1):
            cp.matmul(L, A[:, s, :], out=out[s])
        L = out.reshape(-1, A.shape[2])
    R = cp.ones((1, 1), cp.complex128)
    for p in range(n - 1, h - 1, -1):
        A = cp.asarray(tensors[p])
        out = cp.empty((R.shape[0], 2, A.shape[0]), cp.complex128)
        for s in (0, 1):
            out[:, s, :] = R @ A[:, s, :].T
        R = out.reshape(-1, A.shape[0])
    phi = (R @ L.T).reshape(-1)
    del L, R, out
    return phi


def to_logical(phi, at, n):
    """state indexed by sites (index bit p = site p) -> indexed by logical qubits (bit q = qubit q);
    site p holds logical qubit at[p]"""
    if list(at) == list(range(n)):
        return phi
    where = [0] * n
    for p, q in enumerate(at):
        where[q] = p
    # axis k of the (2,)*n view is index bit n-1-k
    axes = [n - 1 - where[n - 1 - k] for k in range(n)]
    out = cp.ascontiguousarray(phi.reshape((2,) * n).transpose(axes)).reshape(-1)
    del phi
    return out


def marginals(p, n):
    """one- and two-qubit marginals of a vector over the 2^n outcomes (index bit q = qubit q)"""
    one = np.array([cp.asnumpy(p.reshape(1 << (n - 1 - i), 2, 1 << i).sum(axis=(0, 2))) for i in range(n)])
    two = {}
    for i in range(n):
        for j in range(i + 1, n):
            m = p.reshape(1 << (n - 1 - j), 2, 1 << (j - i - 1), 2, 1 << i).sum(axis=(0, 2, 4))
            two[i, j] = cp.asnumpy(m)  # [bit j][bit i]
    return one, two


def compare(psi, phi, n, top):
    CH = 1 << 22
    dp = cp.empty(1 << n, cp.float64)
    ov, npsi, nphi, tvd, mdp = 0j, 0.0, 0.0, 0.0, 0.0
    for i in range(0, 1 << n, CH):
        a, b = cp.asarray(psi[i:i + CH]), phi[i:i + CH]
        ov += complex(cp.vdot(a, b))
        npsi += float(cp.vdot(a, a).real)
        nphi += float(cp.vdot(b, b).real)
        pa, pb = cp.abs(a), cp.abs(b)
        d = pb * pb - pa * pa
        dp[i:i + CH] = d
        ad = cp.abs(d)
        tvd += float(ad.sum())
        mdp = max(mdp, float(ad.max()))
        del a, b, pa, pb, d, ad
    pt = cp.abs(phi[cp.asarray(top[0])]) ** 2
    rel = float(np.max(np.abs(cp.asnumpy(pt) - top[1]) / top[1]))
    return abs(ov) ** 2 / (npsi * nphi), 0.5 * tvd, mdp, rel, nphi, dp


# ------------------------------------------------------------------ statistics

def merge_small(size, minimum):
    """category -> group: a category expected at least `minimum` times is a group of its own; the
    others share one group, which also takes the smallest of the other categories until its expected
    count reaches the minimum (no group of a test is expected fewer than `minimum` times)"""
    size = np.asarray(size, float)
    order = [int(i) for i in np.argsort(size, kind="stable")]
    small = [i for i in order if size[i] < minimum]
    big = [i for i in order if size[i] >= minimum]
    total = float(sum(size[i] for i in small))
    while small and total < minimum and big:
        i = big.pop(0)
        small.append(i)
        total += float(size[i])
    group = np.zeros(size.size, dtype=np.int64)
    for g, i in enumerate(big):
        group[i] = g + 1
    return group


def goodness(obs, exp, min_exp=5.0):
    """chi-square goodness of fit with pooled small categories; a category of probability 0 (expected
    below 1e-12 of the shots) that was observed gives p = 0"""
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
    return float(chi2_dist.sf(float(((O - E) ** 2 / E).sum()), E.size - 1))


def read_shots(path, n):
    with open(path) as f:
        for line in f:
            if line.startswith("B "):
                toks = line.split()[3:]
                arr = np.frombuffer("".join(toks).encode(), dtype=np.uint8).reshape(len(toks), n) - 48
                return arr[:, ::-1]  # column q = classical bit q (written c[n-1] ... c[0])
    fail(f"{path}: no shots")


def shot_tests(bits, one, two):
    S = bits.shape[0]
    ps, zmax = [], 0.0
    for i in range(one.shape[0]):
        k = int(bits[:, i].sum())
        ps.append(goodness([S - k, k], S * one[i]))
    for (i, j), m in two.items():
        cnt = np.bincount(bits[:, j].astype(np.int64) * 2 + bits[:, i], minlength=4)
        ps.append(goodness(cnt, S * m.reshape(-1)))
    return ps


def zscores(bits, one):
    S = bits.shape[0]
    f = bits.mean(axis=0)
    p1 = one[:, 1]
    return np.abs(f - p1) / np.sqrt(np.maximum(p1 * (1 - p1), 1e-300) / S)


# ------------------------------------------------------------------ main

def main():
    tmpobj = None
    if args.keep:
        os.makedirs(args.keep, exist_ok=True)
        tmp = args.keep
    else:
        tmpobj = tempfile.TemporaryDirectory()
        tmp = tmpobj.name
    exe = os.path.join(tmp, "mps_probe")
    run([args.cc, "-std=c11", "-O2", "-ffp-contract=off", "-fno-math-errno", "-I" + os.path.join(ROOT, "runtime"),
         os.path.join(HERE, "mps_probe.c"), "-o", exe, "-lm"])
    rnd = random.Random(args.seed)
    rows, e2e = [], []
    try:
        for n in QUBITS:
            # exact state, approximate state and its reordered copy (long family) at the same time
            need = 2 ** n * 16 * (2.1 if "long" in FAMILIES else 1.7) / 2**30 + 0.3
            if gpu_free_gib() < need + args.gpu_reserve_gib:
                fail(f"{n} qubits need about {need:.1f} GiB of GPU memory and {args.gpu_reserve_gib} GiB must stay free; "
                     f"free now: {gpu_free_gib():.1f} GiB (use fewer qubits)")
            for family in FAMILIES:
                for depth in DEPTHS:
                    for inst in range(args.instances):
                        rows += circuit_case(family, n, depth, inst, rnd, exe, tmp, e2e)
    finally:
        if tmpobj:
            tmpobj.cleanup()
    summary(rows, e2e)


def circuit_case(family, n, depth, inst, rnd, exe, tmp, e2e):
    name = f"mps_{family}_n{n}_d{depth}_{inst}"
    body, ncx, nlong = brickwork(n, depth, rnd, family)
    fz = os.path.join(tmp, name + ".fz")
    with open(fz, "w") as f:
        f.write(model(name, n, body, args.e2e_shots))
    chk = run([args.fusec, "check", fz])
    m = re.search(r"(\d+) operations after peephole optimisation \((\d+) as written\): (\d+) single-qubit, (\d+) two-qubit", chk)
    if not m or "dynamic" in chk.split("circuit", 1)[1].split("\n")[0]:
        fail(f"{fz}: unexpected 'fusec check' report:\n{chk}")
    ir = json.loads(run([args.fusec, "ir", "--json", fz]))
    inp = os.path.join(tmp, name + ".ops")
    n2, nops = probe_input(ir, inp)
    if n2 != ncx or n2 != int(m.group(4)):
        fail(f"{name}: {n2} cx in the IR, {ncx} written, {m.group(4)} in the report")
    # exact state from the exported final circuit, without its final measurements
    lines = run([args.fusec, "export", fz, "--format", "cudaq"]).splitlines()
    ret = next(k for k, ln in enumerate(lines) if ln.startswith("    return ["))
    j = ret
    while RE_MZ.match(lines[j - 1]):
        j -= 1
    if {int(b): int(q) for b, q in (RE_MZ.match(ln).groups() for ln in lines[j:ret])} != {q: q for q in range(n)} or \
            "mz(" in "\n".join(lines[:j]):
        fail(f"{name}: unexpected measurements in the exported kernel")
    kpath = os.path.join(tmp, name + "_kernel.py")
    with open(kpath, "w") as f:
        f.write("\n".join(lines[:j] + lines[ret:]) + "\n")
    st = cudaq.get_state(load(kpath, name + "_kernel").qc)
    dev = cudaq.to_cupy(st)[0]
    psi = np.empty(1 << n, np.complex128)
    if dev.dtype != cp.complex128:
        fail(f"{name}: the target returned {dev.dtype}, not complex128")
    dev.get(out=psi)
    del dev, st
    release()
    # exact probabilities: norm, the most probable outcomes, marginals
    pe, CH, cand, norm = cp.empty(1 << n, cp.float64), 1 << 22, [], 0.0
    for i in range(0, 1 << n, CH):
        pc = np.abs(psi[i:i + CH]) ** 2
        norm += float(pc.sum())
        k = min(args.top, pc.size)
        cand += [(float(pc[x]), i + int(x)) for x in np.argpartition(pc, -k)[-k:]]
        pe[i:i + CH] = cp.asarray(pc)
    cand.sort(reverse=True)
    top = (np.array([x for _, x in cand[:args.top]]), np.array([v for v, _ in cand[:args.top]]))
    one_e, two_e = marginals(pe, n)
    print(f"{name}: {n} qubits, {depth} layers, {nops} operations ({n2} cx, {nlong} of them 2 to 6 places apart); exact state "
          f"on {TARGET}, norm {norm:.15f}, largest outcome probability {top[1][0]:.2e}")
    del pe
    release()
    # probes, several at a time (CPU only)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futs = {chi: pool.submit(run_probe, exe, inp, chi, os.path.join(tmp, f"{name}_chi{chi}.mps")) for chi in CHIS}
        stats = {chi: f.result() for chi, f in futs.items()}
    out = []
    for chi in CHIS:
        s = stats[chi]
        if s["max_bond"] > chi or s["reported_max"] != s["discarded_max"] or s["two_site"] != n2 + s["moves"] or \
                (family == "brick" and s["moves"] != 0) or (family == "long" and nlong and s["moves"] == 0):
            fail(f"{name} chi={chi}: inconsistent probe report {s}")
        nn, D, at, tensors = read_mps(os.path.join(tmp, f"{name}_chi{chi}.mps"))
        if nn != n or sorted(at) != list(range(n)) or (family == "brick" and list(at) != list(range(n))) or max(D) > chi:
            fail(f"{name} chi={chi}: unexpected tensors (n {nn}, order {list(at)[:8]}..., largest bond {max(D)})")
        phi = to_logical(contract(n, tensors), at, n)
        F, tvd, mdp, rel, nphi, dp = compare(psi, phi, n, top)
        del phi
        release()
        one_d, two_d = marginals(dp, n)
        del dp
        release()
        dz = float(np.max(np.abs(one_d[:, 0] - one_d[:, 1])))
        dzz = max(abs(float(t[0, 0] - t[0, 1] - t[1, 0] + t[1, 1])) for t in two_d.values())
        w, wsum, asum, nt = s["discarded_max"], s["discarded_sum"], s["angle_bound"], s["truncating_ops"]
        infid = 1 - F
        row = dict(name=name, family=family, n=n, depth=depth, chi=chi, bond=s["max_bond"], w=w, wsum=wsum, asum=asum, nt=nt,
                   n2=n2, two_site=s["two_site"], moves=s["moves"], infid=infid, tvd=tvd, mdp=mdp, rel=rel, dz=dz, dzz=dzz,
                   norm=abs(nphi - 1))
        if w == 0:
            if not (abs(infid) < args.tol and mdp < args.tol and nt == 0):
                fail(f"{name} chi={chi}: nothing discarded, but 1-F = {infid:.3e}, largest |dp| = {mdp:.3e}")
        else:
            bound = math.sin(min(asum, math.pi / 2)) ** 2
            if not infid <= bound + 1e-12:
                fail(f"{name} chi={chi}: 1-F = {infid:.6e} above sin^2(sum asin(sqrt(w))) = {bound:.6e} "
                     f"(largest weight {w:.3e}, sum {wsum:.3e}, {nt} truncating operations)")
            row["bound"] = bound
        if abs(nphi - 1) > 1e-9:
            fail(f"{name} chi={chi}: approximate state not normalised (|<phi|phi> - 1| = {abs(nphi - 1):.2e})")
        if tvd > math.sqrt(max(infid, 0.0)) + 1e-9:  # TVD <= trace distance of the two pure states
            fail(f"{name} chi={chi}: TVD {tvd:.3e} above sqrt(1-F) = {math.sqrt(max(infid, 0.0)):.3e} (inconsistent measures)")
        out.append(row)
        print(f"{name} chi={chi:3d}: bond {s['max_bond']:3d}, {nt:3d} of {n2} cx truncated ({s['two_site']} two-site updates), "
              f"discarded weight largest {w:.2e} sum {wsum:.2e}; "
              f"1-F {max(infid, 0):.2e}, TVD {tvd:.2e}, max|dp| {mdp:.1e}, top-{args.top} rel {rel:.1e}, max|d<Z>| {dz:.1e}, "
              f"max|d<ZZ>| {dzz:.1e}" + (f"; (1-F)/sum w {infid / wsum:.2f}, (1-F)/(n2*w) {infid / (n2 * w):.3f}" if w > 0 else ""))
        sys.stdout.flush()
        if n <= args.e2e_max_qubits and chi == args.e2e_chi:
            e2e.append(shot_case(name, fz, tmp, n, s, one_e, two_e, one_d, two_d))
    return out


def shot_case(name, fz, tmp, n, s, one_e, two_e, one_d, two_d):
    prog = os.path.join(tmp, name + "_prog")
    run([args.fusec, "build", fz, "-o", prog, "--backend", "mps"], cwd=tmp)
    rec = os.path.join(tmp, name + ".rec")
    text = run([prog, "--ticks", "1", "--opt", f"chi={args.e2e_chi}", "--record", rec, "--seed", "11"])
    m = re.search(r"chi=(\d+); largest bond used (\d+); largest discarded weight ([-+.0-9eE]+)", text)
    if not m:
        fail(f"{name}: no backend line in the program's report:\n{text}")
    if int(m.group(1)) != args.e2e_chi or int(m.group(2)) != s["max_bond"] or float(m.group(3)) != float(f"{s['discarded_max']:.3g}"):
        fail(f"{name}: program reports chi {m.group(1)}, bond {m.group(2)}, weight {m.group(3)}; "
             f"probe: bond {s['max_bond']}, weight {s['discarded_max']:.3g}")
    bits = read_shots(rec, n)
    one_a = one_e + one_d
    two_a = {k: two_e[k] + two_d[k] for k in two_e}
    ps = shot_tests(bits, one_a, two_a)
    z_exact = float(zscores(bits, one_e).max())
    z_appr = float(zscores(bits, one_a).max())
    if min(ps) < args.alpha:
        fail(f"{name}: shots of the generated program disagree with the probe's distribution (smallest p {min(ps):.2e})")
    print(f"{name} program chi={args.e2e_chi}: backend line 'largest bond used {m.group(2)}; largest discarded weight {m.group(3)}' "
          f"= probe; {bits.shape[0]} shots vs approximate distribution: {len(ps)} tests, smallest p {min(ps):.2e}; "
          f"largest |z| of a qubit mean vs approximate {z_appr:.1f}, vs exact {z_exact:.1f}")
    sys.stdout.flush()
    return dict(name=name, p=min(ps), tests=len(ps), w=s["discarded_max"], z_exact=z_exact, z_appr=z_appr)


def le(a, b):
    """a <= b up to rounding (some of the relations below hold with equality when one operation truncated)"""
    return a <= b * (1 + 1e-9) + 1e-15


def relations(tr, indent):
    """the empirical relations of the header, over the truncated cases tr: how often each held, largest ratio"""
    k = len(tr)

    def held(lhs, rhs):
        return f"in {sum(1 for r in tr if le(lhs(r), rhs(r)))} of {k} (largest ratio {max(lhs(r) / rhs(r) for r in tr):.3f})"

    print(f"{indent}1-F <= sin^2(sum_k asin(sqrt(w_k))) (checked): in all {k} (largest ratio {max(r['infid'] / r['bound'] for r in tr):.3f})")
    print(f"{indent}per-operation weights (seen by the probe only): 1-F <= sum w_k {held(lambda r: r['infid'], lambda r: r['wsum'])}; "
          f"TVD <= sqrt(sum w_k) {held(lambda r: r['tvd'], lambda r: math.sqrt(r['wsum']))}")
    print(f"{indent}numbers a user sees (w: largest discarded weight of the backend line, n2: two-qubit operations of 'fusec check'): "
          f"1-F <= n2*w {held(lambda r: r['infid'], lambda r: r['n2'] * r['w'])}; "
          f"TVD <= sqrt(n2*w) {held(lambda r: r['tvd'], lambda r: math.sqrt(r['n2'] * r['w']))}; "
          f"max(max|d<Z>|, max|d<ZZ>|) <= sqrt(n2*w) {held(lambda r: max(r['dz'], r['dzz']), lambda r: math.sqrt(r['n2'] * r['w']))}; "
          f"max|d<Z>| / w up to {max(r['dz'] / r['w'] for r in tr):.2f}, max|d<ZZ>| / w up to {max(r['dzz'] / r['w'] for r in tr):.2f}")


def summary(rows, e2e):
    for family in FAMILIES:
        fr = [r for r in rows if r["family"] == family]
        print(f"\n{family} family, per chi: largest discarded weight w; 1-F; TVD; max|d<Z>|; max|d<ZZ>|; top-{args.top} relative error; "
              f"largest (1-F)/sum w_k and (1-F)/(n2*w)")
        for chi in CHIS:
            rs = [r for r in fr if r["chi"] == chi]
            tr = [r for r in rs if r["w"] > 0]
            rat = max((r["infid"] / r["wsum"] for r in tr), default=0.0)
            rat2 = max((r["infid"] / (r["n2"] * r["w"]) for r in tr), default=0.0)
            print(f"  chi={chi:3d}: {len(rs)} circuits, {len(tr)} truncated; w {min(r['w'] for r in rs):.1e}..{max(r['w'] for r in rs):.1e}; "
                  f"1-F {max(min(r['infid'] for r in rs), 0):.1e}..{max(max(r['infid'] for r in rs), 0):.1e}; "
                  f"TVD up to {max(r['tvd'] for r in rs):.1e}; max|d<Z>| up to {max(r['dz'] for r in rs):.1e}; "
                  f"max|d<ZZ>| up to {max(r['dzz'] for r in rs):.1e}; top rel up to {max(r['rel'] for r in rs):.1e}; "
                  f"ratios up to {rat:.2f} and {rat2:.3f}")
        tr = [r for r in fr if r["w"] > 0]
        if tr:
            print(f"  {family} family, {len(tr)} truncated cases:")
            relations(tr, "    ")
    exact = [r for r in rows if r["w"] == 0]
    tr = [r for r in rows if r["w"] > 0]
    print(f"\nexact cases (nothing discarded): {len(exact)}, worst |1-F| {max((abs(r['infid']) for r in exact), default=0):.1e}, "
          f"worst max|dp| {max((r['mdp'] for r in exact), default=0):.1e}")
    if tr:
        print(f"truncated cases: {len(tr)} (largest discarded weight {min(r['w'] for r in tr):.1e} to {max(r['w'] for r in tr):.1e}), "
              f"all families:")
        relations(tr, "  ")
        print("(an empirical characterisation of these circuit families, not a bound for other circuits)")
    if e2e:
        print(f"generated programs: {len(e2e)} runs with {args.e2e_shots} shots, backend line equal to the probe in all, "
              f"{sum(e['tests'] for e in e2e)} tests, smallest p {min(e['p'] for e in e2e):.2e} (threshold {args.alpha:g} per test)")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"target": TARGET, "rows": rows, "programs": e2e}, f, indent=1)
    qs = sorted({r["n"] for r in rows})
    print(f"mps accuracy: {len(rows) // len(CHIS)} circuits ({','.join(FAMILIES)}; {qs[0]}-{qs[-1]} qubits, layers "
          f"{','.join(map(str, DEPTHS))}), chi {','.join(map(str, CHIS))}, {len(exact)} exact and {len(tr)} truncated cases "
          f"checked on {TARGET}: OK")


main()
