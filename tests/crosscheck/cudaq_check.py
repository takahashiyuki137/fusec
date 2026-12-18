#!/usr/bin/env python3
"""Cross-check 'fusec export --format cudaq' against CUDA-Q itself.

Random circuits (static, and dynamic with mid-circuit measurement, reset and
conditioned operations) are written as .fz, exported as CUDA-Q kernels,
imported as Python modules and executed shot by shot with cudaq.run on a
CUDA-Q simulator target. The observed frequencies of the classical bits are
compared with the exact outcome distribution that 'fusec probs' computes
(which tests/crosscheck/qiskit_check.py compares with Qiskit).

This is a statistical test: every outcome must lie within 6 standard errors
of its exact probability, and an outcome of probability zero must never
appear.

Target: without --target the script leaves CUDA-Q's default target alone,
as before these options existed (with cudaq 0.17 that is the CPU simulator
'qpp-cpu' on a machine without a GPU, and the GPU state-vector target
'nvidia' in single precision when a GPU is visible). --target NAME, with
--target-option OPT if given, is passed to cudaq.set_target as it is, e.g.
--target qpp-cpu, --target nvidia --target-option fp64 (double precision),
--target tensornet. The summary line names the target, the option and the
precision the target reports. A target name that CUDA-Q does not know gives
a FAIL line; an option that the target does not know can make CUDA-Q end the
process itself (non-zero exit status, no FAIL line from this script). The
tensor-network targets reserve scratch memory on the device when they are
set; the environment variable CUDAQ_TENSORNET_SCRATCH_SIZE_PERCENTAGE sets
its share of the device memory, in percent.

Every second trial is dynamic. --static-only skips the dynamic trials, for a
target on which dynamic kernels do not reproduce the exact distribution; the
dynamic models are still drawn, so the static trials are the same circuits
as without the option, and the summary line says that they were skipped.

Needs: cudaq (pip install cudaq; the CPU simulator is enough, no GPU needed;
a GPU target needs a GPU and a cudaq build for its CUDA version).
Usage: python3 cudaq_check.py [--fusec PATH] [--trials N] [--shots N] [--seed S]
                              [--target NAME [--target-option OPT]] [--static-only]
"""
import argparse, collections, importlib.util, math, os, random, subprocess, sys, tempfile, warnings

warnings.filterwarnings("ignore")
import cudaq  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--fusec", default=os.path.join(os.path.dirname(__file__), "..", "..", "fusec"))
ap.add_argument("--trials", type=int, default=16)
ap.add_argument("--shots", type=int, default=4000)
ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--target", help="CUDA-Q target passed to cudaq.set_target (default: leave the default target alone)")
ap.add_argument("--target-option", help="option passed with --target, e.g. fp64")
ap.add_argument("--static-only", action="store_true",
                help="skip the dynamic trials (the static trials stay the same circuits as without this option)")
args = ap.parse_args()
if args.target_option and not args.target:
    ap.error("--target-option needs --target")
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

ONE = ["h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx", "sxdg"]
ROT = ["rx", "ry", "rz", "p"]


def gate_lines(n, count, nparams):
    out = []
    for _ in range(count):
        r = rng.random()
        if r < 0.3 and n > 1:
            a, b = rng.sample(range(n), 2)
            out.append(f"cx q[{a}], q[{b}];")
        elif r < 0.7:
            ang = f"{rng.uniform(-3, 3):.6f}"
            if rng.random() < 0.6:
                ang = f"{rng.choice(['0.5', '-1', '2', '1'])} * p[{rng.randrange(nparams)}] + {ang}"
            out.append(f"{rng.choice(ROT)}({ang}) q[{rng.randrange(n)}];")
        else:
            out.append(f"{rng.choice(ONE)} q[{rng.randrange(n)}];")
    return out


def random_model(dynamic):
    n = rng.randint(2, 4)
    nparams = rng.randint(1, 3)
    nc = n + (rng.randint(1, 3) if dynamic else 0)
    lines = [f"qubit[{n}] q;", f"bit[{nc}] c;", f"input array[float[64], {nparams}] p;"]
    lines += gate_lines(n, rng.randint(3, 12), nparams)
    if dynamic:
        for mid in range(nc - n):
            bit = n + mid
            lines.append(f"c[{bit}] = measure q[{rng.randrange(n)}];")
            for _ in range(rng.randint(1, 3)):
                g = rng.choice(gate_lines(n, 1, nparams))
                cond = rng.choice([f"c[{bit}]", f"!c[{bit}]", f"c[{rng.randint(n, bit)}] == 1"])
                lines.append(f"if ({cond}) {{ {g} }}")
            if rng.random() < 0.5:
                lines.append(f"reset q[{rng.randrange(n)}];")
            lines += gate_lines(n, rng.randint(0, 4), nparams)
    for q in range(n):
        lines.append(f"c[{q}] = measure q[{q}];")
    body = "\n  ".join(lines)
    return f"model xq;\ncircuit qc {{\n  {body}\n}}\n", nc, nparams


def run(cmd):
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip())
    return out.stdout


def target_text():
    """Name, option and reported precision of the target the kernels ran on."""
    t = cudaq.get_target()
    try:
        prec = str(t.get_precision()).rsplit(".", 1)[-1]
    except Exception:  # noqa: BLE001
        prec = "precision not reported"
    opt = f"option '{args.target_option}'" if args.target_option else "no target option"
    return f"target '{t.name}' ({opt}, {prec})"


worst = 0.0
total = 0
ndyn = 0
with tempfile.TemporaryDirectory() as tmp:
    for trial in range(args.trials):
        dynamic = trial % 2 == 1
        text, nc, nparams = random_model(dynamic)
        fz = os.path.join(tmp, f"m{trial}.fz")
        with open(fz, "w") as f:
            f.write(text)
        vals = [rng.uniform(-3, 3) for _ in range(nparams)]
        if dynamic and args.static_only:
            continue  # model and inputs were drawn all the same: later trials stay as without the option
        try:
            exact = [float(x) for x in run([args.fusec, "probs", fz, "--inputs", ",".join(repr(v) for v in vals)]).split()]
            kernel_src = run([args.fusec, "export", fz, "--format", "cudaq"])
        except RuntimeError as e:
            print(f"FAIL trial {trial}: fusec rejected the model: {e}\n{text}")
            sys.exit(1)
        mod_path = os.path.join(tmp, f"k{trial}.py")
        with open(mod_path, "w") as f:
            f.write(kernel_src)
        spec = importlib.util.spec_from_file_location(f"k{trial}", mod_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        try:
            shots = cudaq.run(mod.qc, vals, shots_count=args.shots)
        except Exception as e:  # noqa: BLE001
            print(f"FAIL trial {trial}: CUDA-Q rejected the exported kernel on {target_text()}: {e}\n{kernel_src}")
            sys.exit(1)
        if len(shots) != args.shots or any(len(s) != nc for s in shots):
            print(f"FAIL trial {trial}: CUDA-Q on {target_text()} returned {len(shots)} results for {args.shots} shots, "
                  f"lengths {sorted({len(s) for s in shots})} for {nc} classical bits\n{kernel_src}")
            sys.exit(1)
        counts = collections.Counter(sum(1 << b for b, v in enumerate(s) if v) for s in shots)
        for outcome in range(1 << nc):
            p = exact[outcome]
            got = counts.get(outcome, 0) / args.shots
            if p < 1e-12:
                if got:
                    print(f"FAIL trial {trial}: outcome {outcome:0{nc}b} has probability 0 but was observed on {target_text()}\n{text}\n{kernel_src}")
                    sys.exit(1)
                continue
            # 'fusec probs' can print a certain outcome as 1.0000000000000002 (rounding): keep the variance >= 0
            z = abs(got - p) / math.sqrt(max(p * (1 - p), 0.0) / args.shots + 1e-18)
            if p * args.shots > 5:
                worst = max(worst, z)
            if z > 6 and p * args.shots > 5:
                print(f"FAIL trial {trial}: outcome {outcome:0{nc}b}: exact {p:.5f}, CUDA-Q {got:.5f} ({z:.1f} standard errors) on {target_text()}\n{text}\n{kernel_src}")
                sys.exit(1)
        total += 1
        ndyn += dynamic
skipped = ", dynamic trials skipped with --static-only" if args.static_only else ""
print(f"cudaq export: {total} circuits ({ndyn} dynamic{skipped}) run with cudaq.run on {target_text()}, "
      f"{args.shots} shots each, seed {args.seed}; largest deviation from the exact distribution {worst:.2f} standard errors")
print("cudaq cross-check: OK")
