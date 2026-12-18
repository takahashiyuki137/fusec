#!/usr/bin/env python3
"""Time per tick of the matrix-product-state backend against chi, for a quiet machine.

What it measures: generated programs ('fusec build --backend mps') of the brickwork circuits of
tests/gpu/mps_accuracy.py (N qubits on a line, D layers; every layer applies rz and ry with random
angles to every qubit, then cx on alternating neighbour pairs) with one sample statement of SHOTS
shots per tick, run for TICKS ticks with --opt chi=X. For every run it reports the program's own
tick-time distribution (min, p50, p99, max, mean, in microseconds; it includes the simulation, which
the mps backend repeats every tick), the largest bond used and the largest discarded weight from the
backend line (so the cost of a chi is shown next to whether it was exact), and the involuntary
context switches of the loop (a run with many of them was disturbed).

How: every (circuit, chi) pair is run REPEAT times, one program at a time, nothing else started by
this script in between. With --cpu C each program pins itself to CPU C (its own --cpu option);
choose an isolated CPU on the measuring machine. --guard is passed, so the loop is also checked for
system calls. The circuits are generated from --seed and are the same on every machine.
Run length: one tick simulates the whole circuit again; at chi 64 and 16 layers that is of the
order of seconds per tick for 20 to 40 qubits, so the default is 20 ticks per run (the tick-time
distribution of a run is then a median and a maximum more than a tail; raise --ticks for small chi).

Needs: the fusec tree (compiler built) and a C compiler; no GPU, no Python package.
Usage: python3 mps_timing.py [--qubits 26,40] [--depths 4,8,12,16] [--chis 4,8,16,32,64]
       [--shots 100] [--ticks 20] [--repeat 3] [--cpu C] [--seed S] [--timeout SEC]
       [--keep DIR] [--json FILE]
Output: one line per run, then a table of medians per (circuit, chi); the last line ends in OK
when every program ran to the end.
"""
import argparse, json, math, os, random, re, statistics, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--fusec", default=os.path.join(ROOT, "fusec"))
ap.add_argument("--qubits", default="26,40", help="qubit counts, comma separated")
ap.add_argument("--depths", default="4,8,12,16", help="brickwork layers, comma separated")
ap.add_argument("--chis", default="4,8,16,32,64", help="bond-dimension limits, comma separated (1..256)")
ap.add_argument("--shots", type=int, default=100, help="shots per tick")
ap.add_argument("--ticks", type=int, default=20, help="ticks per run")
ap.add_argument("--repeat", type=int, default=3, help="runs per (circuit, chi)")
ap.add_argument("--cpu", type=int, default=None, help="pin every program to this CPU")
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--timeout", type=float, default=3600.0, help="seconds after which one run is abandoned")
ap.add_argument("--keep", default=None, help="keep the generated models and programs in this directory")
ap.add_argument("--json", default=None, help="write every run to this file")
args = ap.parse_args()

RE_BACKEND = re.compile(r"chi=(\d+); largest bond used (\d+); largest discarded weight ([-+.0-9eE]+)")
RE_TICK = re.compile(r"^tick time \[us\]\s+min ([.0-9]+)\s+p50 ([.0-9]+)\s+p99 ([.0-9]+)\s+p99\.9 ([.0-9]+)\s+max ([.0-9]+)\s+mean ([.0-9]+)", re.M)
RE_SWITCH = re.compile(r"involuntary switches (\d+)")


def fail(msg):
    print(f"FAIL {msg}")
    sys.exit(1)


def brickwork(n, depth, rnd):
    lines = []
    for layer in range(depth):
        for q in range(n):
            lines.append(f"rz({rnd.uniform(-math.pi, math.pi)!r}) q[{q}];")
            lines.append(f"ry({rnd.uniform(-math.pi, math.pi)!r}) q[{q}];")
        for i in range(layer % 2, n - 1, 2):
            a, b = (i, i + 1) if rnd.random() < 0.5 else (i + 1, i)
            lines.append(f"cx q[{a}], q[{b}];")
    return lines


def model(name, n, body, shots):
    return (f"model {name};\ndt = 1*ms;\ncircuit qc {{\n  qubit[{n}] q;\n  bit[{n}] c;\n  " + "\n  ".join(body) +
            f"\n  c = measure q;\n}}\nloop {{\n  m = sample qc() shots {shots};\n}}\n")


def one_run(prog, chi):
    cmd = [prog, "--ticks", str(args.ticks), "--opt", f"chi={chi}", "--guard"]
    if args.cpu is not None:
        cmd += ["--cpu", str(args.cpu)]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    if out.returncode != 0:
        return None, f"exit {out.returncode}: {(out.stderr or out.stdout).strip()[-300:]}"
    b, t, s = RE_BACKEND.search(out.stdout), RE_TICK.search(out.stdout), RE_SWITCH.search(out.stdout)
    if not b or not t:
        return None, "no backend or tick-time line in the report"
    return {"chi": int(b.group(1)), "bond": int(b.group(2)), "weight": float(b.group(3)),
            "min": float(t.group(1)), "p50": float(t.group(2)), "p99": float(t.group(3)), "max": float(t.group(5)),
            "mean": float(t.group(6)), "involuntary": int(s.group(1)) if s else -1}, None


def main():
    qubits = [int(x) for x in args.qubits.split(",")]
    depths = [int(x) for x in args.depths.split(",")]
    chis = [int(x) for x in args.chis.split(",")]
    if not 1 <= args.shots <= 1000000 or args.ticks < 1 or args.repeat < 1:
        fail("--shots must be 1..1000000, --ticks and --repeat at least 1")
    tmpobj = None
    if args.keep:
        os.makedirs(args.keep, exist_ok=True)
        tmp = args.keep
    else:
        tmpobj = tempfile.TemporaryDirectory()
        tmp = tmpobj.name
    rnd = random.Random(args.seed)
    runs, problems = [], []
    print(f"mps timing: {args.ticks} ticks per run, {args.shots} shots per tick, {args.repeat} runs per point, "
          f"cpu {'not pinned' if args.cpu is None else args.cpu}")
    try:
        for n in qubits:
            for depth in depths:
                name = f"mpst_n{n}_d{depth}"
                fz = os.path.join(tmp, name + ".fz")
                with open(fz, "w") as f:
                    f.write(model(name, n, brickwork(n, depth, rnd), args.shots))
                prog = os.path.join(tmp, name)
                b = subprocess.run([args.fusec, "build", fz, "-o", prog, "--backend", "mps"], capture_output=True, text=True, cwd=tmp)
                if b.returncode != 0:
                    fail(f"{name}: fusec build: {b.stderr.strip()[-500:]}")
                for chi in chis:
                    for r in range(args.repeat):
                        res, err = one_run(prog, chi)
                        if err:
                            problems.append(f"{name} chi={chi} run {r}: {err}")
                            print(f"{name} chi={chi:3d} run {r}: {err}")
                            continue
                        res.update(name=name, n=n, depth=depth, run=r)
                        runs.append(res)
                        print(f"{name} chi={chi:3d} run {r}: bond {res['bond']:3d}, discarded weight {res['weight']:.3g}; tick [us] "
                              f"min {res['min']:.1f} p50 {res['p50']:.1f} p99 {res['p99']:.1f} max {res['max']:.1f}; "
                              f"involuntary switches {res['involuntary']}")
                        sys.stdout.flush()
    finally:
        if tmpobj:
            tmpobj.cleanup()
    print("\nmedian over runs (tick p50 and p99 in us), bond, discarded weight:")
    for n in qubits:
        for depth in depths:
            for chi in chis:
                rs = [x for x in runs if x["n"] == n and x["depth"] == depth and x["chi"] == chi]
                if rs:
                    print(f"  {n:4d} qubits {depth:3d} layers chi={chi:3d}: p50 {statistics.median(x['p50'] for x in rs):12.1f}  "
                          f"p99 {statistics.median(x['p99'] for x in rs):12.1f}  bond {rs[0]['bond']:3d}  weight {rs[0]['weight']:.3g}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"ticks": args.ticks, "shots": args.shots, "cpu": args.cpu, "runs": runs, "problems": problems}, f, indent=1)
    if problems:
        fail(f"{len(problems)} run(s) did not complete: {problems[0]}")
    print(f"mps timing: {len(runs)} runs of {len(qubits) * len(depths)} circuits at chi {args.chis}: OK")


main()
