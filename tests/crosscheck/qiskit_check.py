#!/usr/bin/env python3
"""Cross-check fusec's circuit front end, optimiser and simulator kernel against Qiskit.

Part 1, static circuits. Random circuits are built with the Qiskit API,
exported with qiskit.qasm3.dumps, read back by fusec, and the outcome
probabilities are compared with qiskit.quantum_info.Statevector. Two variants
per circuit:
  defs   - the exported file as is (gate definitions emitted by Qiskit are expanded)
  nodefs - gate definitions removed, so fusec's built-in expansions are used

Part 2, dynamic circuits (mid-circuit measurement, reset, if/else on a
measured bit). The exact distribution over the classical bits that fusec
computes is compared with an exact branch-by-branch evaluation that uses
Qiskit's gate matrices, and, when qiskit-aer is installed, with the counts of
Aer's own simulation of the same circuit (a statistical test).

Part 3, export. Circuits written by 'fusec export --format qasm3' are read
back with qiskit.qasm3.loads (needs qiskit-qasm3-import) and compared again.

Aer. Every Aer run uses the device chosen with --device (CPU, the default, or
GPU) and the precision chosen with --precision (double, the default, or
single); an Aer run that does not succeed, or whose result reports another
device than the one requested, stops the check. With --aer-statevector,
which --device GPU turns on, every bound circuit of parts 1 and 3 is also run
once by Aer (method statevector, with save_statevector), and each probability
vector fusec computes for it is compared with the squared amplitudes Aer
returns (tolerance 1e-10 in double precision, 1e-5 in single). The random
circuits do not depend on these options, so runs on different devices check
the same circuits. Without the options the script does what it always did.

Needs: qiskit; qiskit-aer for the Aer parts; for --device GPU the GPU build of
qiskit-aer (package qiskit-aer-gpu, module qiskit_aer) and a GPU it can use.
If Aer does not offer the requested device, or a one-qubit test run on it
fails, the script stops with exit status 2 before checking anything.
Usage: python3 qiskit_check.py [--fusec PATH] [--trials N] [--seed S]
                               [--device CPU|GPU] [--precision double|single] [--aer-statevector]
"""
import argparse, os, random, re, subprocess, sys, tempfile

import numpy as np
from qiskit import QuantumCircuit, qasm3
from qiskit.circuit import Parameter
from qiskit.quantum_info import Statevector

try:
    from qiskit_aer import AerSimulator
except Exception:  # noqa: BLE001
    AerSimulator = None

ap = argparse.ArgumentParser()
ap.add_argument("--fusec", default=os.path.join(os.path.dirname(__file__), "..", "..", "fusec"))
ap.add_argument("--trials", type=int, default=60)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--device", choices=["CPU", "GPU"], default="CPU", help="device of every Aer run (default CPU)")
ap.add_argument("--precision", choices=["double", "single"], default="double", help="precision of every Aer run (default double)")
ap.add_argument("--aer-statevector", action="store_true",
                help="also compare Aer's state vector of every static circuit with fusec (implied by --device GPU)")
args = ap.parse_args()
rng = random.Random(args.seed)

AER = {"method": "statevector", "device": args.device, "precision": args.precision}
aer_sv = args.aer_statevector or args.device != "CPU"
aer_where = "" if (args.device, args.precision) == ("CPU", "double") else f"{args.device}, {args.precision} precision"
aer_note = f" ({aer_where})" if aer_where else ""
if aer_sv or aer_note:
    if AerSimulator is None:
        ap.error("--device, --precision and --aer-statevector need qiskit-aer")
    have = AerSimulator().available_devices()
    if args.device not in have:
        ap.error(f"this qiskit-aer cannot run on the device {args.device} (it offers: {', '.join(have)})")
    if args.device != "CPU":
        # a build can offer a device it cannot use here (the GPU build without a usable GPU); try it once
        probe = QuantumCircuit(1)
        probe.save_statevector()
        try:
            why = None if AerSimulator(**AER).run(probe, shots=1).result().success else "a one-qubit test run did not succeed"
        except Exception as e:  # noqa: BLE001
            why = f"{type(e).__name__}: {e}"
        if why:
            ap.error(f"this qiskit-aer offers the device {args.device} but cannot run on it here ({why})")
SV_TOL = 1e-10 if args.precision == "double" else 1e-5


def check_device(res, what):
    """Stop unless the Aer run succeeded and every experiment of its result reports the requested device."""
    failed = [r for r in res.results if not r.success]
    if not res.success or failed:
        print(f"FAIL {what}: the Aer run ({args.device}, {args.precision} precision) did not succeed: {failed[0].status if failed else res.status}")
        sys.exit(1)
    used = {r.metadata.get("device") for r in res.results}
    if used != {args.device} and not (used == {None} and args.device == "CPU"):
        print(f"FAIL {what}: the Aer result reports device {', '.join(map(str, sorted(used, key=str)))}, {args.device} was requested")
        sys.exit(1)


sv_sim = AerSimulator(**AER) if aer_sv else None


def aer_probs(bound, what):
    """Squared amplitudes of the final state Aer computes for a bound circuit without measurements."""
    c = bound.copy()
    c.save_statevector()
    res = sv_sim.run(c, shots=1).result()
    check_device(res, what)
    return np.abs(np.asarray(res.get_statevector(), dtype=complex)) ** 2


ONE_CONST = ["h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx", "sxdg", "id"]
ONE_ROT = ["rx", "ry", "rz", "p"]
TWO_CONST = ["cx", "cz", "cy", "swap"]
TWO_ROT = ["cp", "crx", "cry", "crz", "rzz", "rxx", "ryy"]


def angle(params):
    """A constant or an affine expression of up to two parameters."""
    r = rng.random()
    if r < 0.3 or not params:
        return rng.uniform(-4, 4)
    p = rng.choice(params)
    e = rng.choice([1, -1, 2, 0.5, -0.25]) * p
    if rng.random() < 0.4:
        e = e + rng.uniform(-3, 3)
    if rng.random() < 0.25:
        e = e + rng.choice([1, -1, 0.5]) * rng.choice(params)
    return e


def random_circuit():
    n = rng.randint(2, 6)
    params = [Parameter(f"p{i}") for i in range(rng.randint(1, 5))]
    qc = QuantumCircuit(n, n)
    for _ in range(rng.randint(5, 40)):
        r = rng.random()
        q = rng.sample(range(n), 2)
        if r < 0.3:
            getattr(qc, rng.choice(ONE_CONST))(q[0])
        elif r < 0.55:
            getattr(qc, rng.choice(ONE_ROT))(angle(params), q[0])
        elif r < 0.62:
            qc.u(angle(params), angle(params), angle(params), q[0])
        elif r < 0.82:
            getattr(qc, rng.choice(TWO_CONST))(q[0], q[1])
        else:
            getattr(qc, rng.choice(TWO_ROT))(angle(params), q[0], q[1])
    qc.measure(range(n), range(n))
    return qc, params


def strip_gate_defs(text):
    return re.sub(r"^gate [^{]*\{[^}]*\}\n", "", text, flags=re.M)


def fusec_probs(fz, values, source):
    cmd = [args.fusec, "probs", fz, "--inputs", ",".join(repr(float(v)) for v in values)]
    if source:
        cmd.append("--source")
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip())
    return np.array([float(x) for x in out.stdout.split()])


worst = 0.0
ncheck = 0
sv_runs = 0
sv_n = 0
sv_worst = 0.0
sv_vs_qi = 0.0
with tempfile.TemporaryDirectory() as tmp:
    for trial in range(args.trials):
        qc, params = random_circuit()
        used = {p.name for p in qc.parameters}
        text = qasm3.dumps(qc)
        vals = {p: rng.uniform(-3.5, 3.5) for p in qc.parameters}
        bare = qc.remove_final_measurements(inplace=False)
        ref = Statevector.from_instruction(bare.assign_parameters(vals)).probabilities()
        if sv_sim is not None:
            aref = aer_probs(bare.assign_parameters(vals), f"trial {trial}")
            sv_vs_qi = max(sv_vs_qi, float(np.max(np.abs(aref - ref))))
            sv_runs += 1
        for variant, qasm in (("defs", text), ("nodefs", strip_gate_defs(text))):
            order = re.findall(r"^input float\[64\] (\w+);", qasm, flags=re.M)
            assert set(order) == used, (order, used)
            byname = {p.name: v for p, v in vals.items()}
            path = os.path.join(tmp, f"c{trial}_{variant}")
            with open(path + ".qasm", "w") as f:
                f.write(qasm)
            with open(path + ".fz", "w") as f:
                f.write(f'model xc;\ncircuit qc from "{os.path.basename(path)}.qasm";\n')
            for source in (False, True):
                try:
                    got = fusec_probs(path + ".fz", [byname[n] for n in order], source)
                except RuntimeError as e:
                    print(f"FAIL trial {trial} ({variant}): fusec rejected the circuit: {e}\n{qasm}")
                    sys.exit(1)
                err = float(np.max(np.abs(got - ref)))
                worst = max(worst, err)
                ncheck += 1
                if err > 1e-10:
                    print(f"FAIL trial {trial} ({variant}, {'source' if source else 'final'}): max |dp| = {err:.3e}\n{qasm}")
                    sys.exit(1)
                if sv_sim is not None:
                    err = float(np.max(np.abs(got - aref)))
                    sv_worst = max(sv_worst, err)
                    sv_n += 1
                    if err > SV_TOL:
                        print(f"FAIL trial {trial} ({variant}, {'source' if source else 'final'}): fusec and the Aer state vector"
                              f" ({args.device}, {args.precision} precision) differ, max |dp| = {err:.3e}\n{qasm}")
                        sys.exit(1)
print(f"static circuits: {ncheck} comparisons over {args.trials} random circuits, worst |dp| = {worst:.2e}")
if sv_sim is not None:
    print(f"static circuits, Aer state vector ({args.device}, {args.precision} precision): {sv_n} comparisons with fusec over {sv_runs} Aer runs,"
          f" worst |dp| = {sv_worst:.2e} (Aer against Statevector: {sv_vs_qi:.2e})")

# ------------------------------------------------------------------ part 2: dynamic circuits


def random_dynamic():
    n = rng.randint(2, 4)
    nmid = rng.randint(1, 3)
    params = [Parameter(f"p{i}") for i in range(rng.randint(1, 3))]
    qc = QuantumCircuit(n, nmid + n)
    used_c = 0

    def gates(k):
        for _ in range(k):
            r = rng.random()
            q = rng.sample(range(n), 2)
            if r < 0.35:
                getattr(qc, rng.choice(["h", "x", "y", "z", "s", "sdg", "t", "sx"]))(q[0])
            elif r < 0.7:
                getattr(qc, rng.choice(ONE_ROT))(angle(params), q[0])
            else:
                getattr(qc, rng.choice(["cx", "cz"]))(q[0], q[1])

    gates(rng.randint(2, 8))
    for _ in range(nmid):
        q = rng.randrange(n)
        qc.measure(q, used_c)
        bit = used_c
        used_c += 1
        r = rng.random()
        if r < 0.3:
            qc.reset(q)
        target = rng.randrange(n)
        val = rng.randint(0, 1)
        if r < 0.65:
            with qc.if_test((qc.clbits[bit], val)):
                getattr(qc, rng.choice(["x", "z", "h"]))(target)
                if rng.random() < 0.5:
                    qc.ry(angle(params), target)
        else:
            with qc.if_test((qc.clbits[bit], val)) as else_:
                qc.x(target)
            with else_:
                qc.rz(angle(params), target)
                qc.h(target)
        gates(rng.randint(1, 5))
    for q in range(n):
        qc.measure(q, nmid + q)
    return qc, params


def exact_outcomes(qc):
    """Distribution over classical bit strings by following every measurement outcome."""
    nq, nc = qc.num_qubits, qc.num_clbits
    out = np.zeros(1 << nc)
    qi = {q: i for i, q in enumerate(qc.qubits)}
    ci = {c: i for i, c in enumerate(qc.clbits)}

    def project(sv, q, v):
        d = np.array(sv.data, copy=True)
        idx = np.arange(d.size)
        d[((idx >> q) & 1) != v] = 0
        p = float(np.sum(np.abs(d) ** 2))
        return Statevector(d / np.sqrt(p)) if p > 1e-14 else None, p

    def run(ops, pos, sv, creg, w, qmap, cmap, rest):
        """ops[pos:] in the current block, then the continuations in `rest`."""
        while pos < len(ops):
            inst = ops[pos]
            op, name = inst.operation, inst.operation.name
            qs = [qmap[q] for q in inst.qubits]
            cs = [cmap[c] for c in inst.clbits]
            pos += 1
            if name == "measure" or name == "reset":
                for v in (0, 1):
                    sv2, p = project(sv, qs[0], v)
                    if sv2 is None:
                        continue
                    cr = creg
                    if name == "measure":
                        cr = (creg & ~(1 << cs[0])) | (v << cs[0])
                    elif v:
                        x = QuantumCircuit(1)
                        x.x(0)
                        sv2 = sv2.evolve(x, [qs[0]])
                    run(ops, pos, sv2, cr, w * p, qmap, cmap, rest)
                return
            if name == "if_else":
                bit, val = op.condition
                blk = op.blocks[0] if ((creg >> ci[bit]) & 1) == val else (op.blocks[1] if len(op.blocks) > 1 and op.blocks[1] is not None else None)
                if blk is not None:
                    bq = {b: qs[i] for i, b in enumerate(blk.qubits)}
                    bc = {b: cs[i] for i, b in enumerate(blk.clbits)}
                    run(list(blk.data), 0, sv, creg, w, bq, bc, [(ops, pos, qmap, cmap)] + rest)
                    return
                continue
            if name == "barrier":
                continue
            sv = sv.evolve(op, qs)
        if rest:
            ops2, pos2, qm2, cm2 = rest[0]
            run(ops2, pos2, sv, creg, w, qm2, cm2, rest[1:])
        else:
            out[creg] += w

    run(list(qc.data), 0, Statevector.from_label("0" * nq), 0, 1.0, qi, ci, [])
    return out


dworst = 0.0
dn = 0
aer_n = 0
aer_worst = 0.0
dyn_trials = max(10, args.trials // 2)
with tempfile.TemporaryDirectory() as tmp:
    for trial in range(dyn_trials):
        qc, params = random_dynamic()
        vals = {p: rng.uniform(-3.5, 3.5) for p in qc.parameters}
        text = qasm3.dumps(qc)
        order = re.findall(r"^input float\[64\] (\w+);", text, flags=re.M)
        byname = {p.name: v for p, v in vals.items()}
        path = os.path.join(tmp, f"d{trial}")
        with open(path + ".qasm", "w") as f:
            f.write(text)
        with open(path + ".fz", "w") as f:
            f.write(f'model xd;\ncircuit qc from "{os.path.basename(path)}.qasm";\n')
        bound = qc.assign_parameters(vals)
        ref = exact_outcomes(bound)
        for source in (False, True):
            try:
                got = fusec_probs(path + ".fz", [byname[n] for n in order], source)
            except RuntimeError as e:
                print(f"FAIL dynamic trial {trial}: fusec rejected the circuit: {e}\n{text}")
                sys.exit(1)
            if got.size != ref.size:
                print(f"FAIL dynamic trial {trial}: fusec did not treat the circuit as dynamic ({got.size} vs {ref.size} outcomes)\n{text}")
                sys.exit(1)
            err = float(np.max(np.abs(got - ref)))
            dworst = max(dworst, err)
            dn += 1
            if err > 1e-10:
                print(f"FAIL dynamic trial {trial} ({'source' if source else 'final'}): max |dp| = {err:.3e}\n{text}")
                sys.exit(1)
        if AerSimulator is not None and trial < 12:
            shots = 40000
            res = AerSimulator(**AER, seed_simulator=1000 + trial).run(bound, shots=shots).result()
            check_device(res, f"dynamic trial {trial}")
            counts = res.get_counts()
            emp = np.zeros(ref.size)
            for key, c in counts.items():
                emp[int(key.replace(" ", ""), 2)] = c / shots
            # 6 sigma of a binomial proportion, plus a floor for outcomes of probability 0
            tol = 6 * np.sqrt(np.maximum(ref * (1 - ref), 1e-6) / shots)
            dev = float(np.max(np.abs(emp - ref) / tol))
            aer_worst = max(aer_worst, dev)
            aer_n += 1
            if dev > 1.0:
                print(f"FAIL dynamic trial {trial}: Aer counts{aer_note} deviate from fusec's exact distribution ({dev:.2f} x the 6-sigma bound)\n{text}")
                sys.exit(1)
print(f"dynamic circuits: {dn} exact comparisons over {dyn_trials} random circuits, worst |dp| = {dworst:.2e}"
      + (f"; {aer_n} circuits also agree with Aer counts ({aer_where + '; ' if aer_where else ''}largest deviation {aer_worst:.2f} of the 6-sigma bound)"
         if aer_n else "; qiskit-aer not installed, statistical check skipped"))

# ------------------------------------------------------------------ part 3: export round trip

try:
    import qiskit_qasm3_import  # noqa: F401
    have_import = True
except Exception:  # noqa: BLE001
    have_import = False
xn = 0
xworst = 0.0
xsv_n = 0
xsv_worst = 0.0
if have_import:
    with tempfile.TemporaryDirectory() as tmp:
        for trial in range(max(6, args.trials // 4)):
            qc, params = random_circuit()
            path = os.path.join(tmp, f"x{trial}")
            with open(path + ".qasm", "w") as f:
                f.write(qasm3.dumps(qc))
            with open(path + ".fz", "w") as f:
                f.write(f'model xx;\ncircuit qc from "{os.path.basename(path)}.qasm";\n')
            out = subprocess.run([args.fusec, "export", path + ".fz", "--format", "qasm3"], capture_output=True, text=True)
            if out.returncode != 0:
                print(f"FAIL export trial {trial}: {out.stderr}")
                sys.exit(1)
            back = qasm3.loads(out.stdout)
            order = re.findall(r"^input float\[64\] (\w+);", out.stdout, flags=re.M)
            vals = {n: rng.uniform(-3.5, 3.5) for n in order}
            bare = back.remove_final_measurements(inplace=False)
            bound = bare.assign_parameters({p: vals[p.name] for p in bare.parameters})
            ref = Statevector.from_instruction(bound).probabilities()
            order_in = re.findall(r"^input float\[64\] (\w+);", open(path + ".qasm").read(), flags=re.M)
            got = fusec_probs(path + ".fz", [vals.get(n, 0.0) for n in order_in], False)
            err = float(np.max(np.abs(got - ref)))
            xworst = max(xworst, err)
            xn += 1
            if err > 1e-10:
                print(f"FAIL export trial {trial}: exported circuit differs after re-import by Qiskit, max |dp| = {err:.3e}\n{out.stdout}")
                sys.exit(1)
            if sv_sim is not None:
                err = float(np.max(np.abs(got - aer_probs(bound, f"export trial {trial}"))))
                xsv_worst = max(xsv_worst, err)
                xsv_n += 1
                if err > SV_TOL:
                    print(f"FAIL export trial {trial}: the re-imported circuit run by Aer ({args.device}, {args.precision} precision)"
                          f" differs from fusec, max |dp| = {err:.3e}\n{out.stdout}")
                    sys.exit(1)
    print(f"export: {xn} circuits written as OpenQASM 3 and read back by Qiskit, worst |dp| = {xworst:.2e}")
    if sv_sim is not None:
        print(f"export, Aer state vector ({args.device}, {args.precision} precision): {xsv_n} re-imported circuits agree with fusec, worst |dp| = {xsv_worst:.2e}")
else:
    print("export: qiskit-qasm3-import not installed, round trip skipped")
extra = f" + {sv_n + xsv_n} Aer state-vector comparisons" if sv_sim is not None else ""
if aer_note or sv_sim is not None:
    extra += f"; Aer on {args.device}, {args.precision} precision"
print(f"qiskit cross-check: OK ({ncheck} static + {dn} dynamic comparisons" + (f" + {aer_n} Aer runs" if aer_n else "") + (f" + {xn} export round trips" if xn else "") + extra + ")")
