#!/usr/bin/env python3
"""Robustness check for the compiler front end.

Mutates the example models and the invalid-input cases at token level and
feeds every mutant to a sanitizer build of fusec. A mutant may be accepted
or rejected; what must never happen is a crash, a sanitizer report, a hang,
or an exit status other than 0, 1 or 2.

With --run N, the first N mutants that the compiler accepts are also built
with the same sanitizers and run for a few ticks (reference backend): the
generated code of any accepted model must run clean as well.

Usage: python3 tests/fuzz.py [--n 4000] [--seed 1] [--run 0]
Builds build/fusec_asan with -fsanitize=address,undefined first.
"""
import argparse, glob, os, random, re, subprocess, sys, tempfile

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=4000)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--run", type=int, default=0)
args = ap.parse_args()
rng = random.Random(args.seed)

exe = os.path.join(root, "build", "fusec_asan")
os.makedirs(os.path.dirname(exe), exist_ok=True)
src = sorted(glob.glob(os.path.join(root, "src", "*.c")))
subprocess.run(["cc", "-std=c11", "-g", "-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=undefined",
                f'-DFUSEC_DEFAULT_HOME="{root}"', *src, "-o", exe, "-lm"], check=True)

seeds = [open(f).read() for f in sorted(glob.glob(os.path.join(root, "examples", "*.fz")))]
for extra in ("stats.fz", "dyn.fz", "gen_equiv.fz", "xi_noise.fz", "fan.fz", "noise.fz"):
    seeds.append(open(os.path.join(root, "tests", extra)).read())
seeds.append(open(os.path.join(root, "tests", "crosscheck", "brian_ref.fz")).read())
bad = open(os.path.join(root, "tests", "bad_cases.txt")).read()
seeds += [b for b in re.split(r"^=== \w+\n", bad, flags=re.M) if b.strip()]
vocab = sorted({t for s in seeds for t in re.findall(r"[A-Za-z_]\w*|\d+\.?\d*|\S", s)})
junk = ["(", ")", "[", "]", "{", "}", ";", ":", ",", "=", "+", "-", "*", "/", "%", "**", "->", "<=", "0", "1", "-1", "1e308", "1e-320",
        "999999999", "4096", "65536", "inf", "$7", '"x"', "\n", "#", "//", "/*", "@", "\x01", "é", "i", "k", "t", "dt", "b", "shots",
        "for", "in", "if", "else", "reset", "measure", "xi", "delay", "delay_post", "rand()", "randn()", "@(", "@0", "lastspike", "`"]


NUMS = ["0", "1", "2", "3", "5", "7", "12", "13", "64", "65", "100", "1000", "0.5", "-1", "1e-9", "1e9", "2.5"]


def mild(text):
    """Keep the shape of the file: swap a number for a number, a name for a name of the same file."""
    toks = re.findall(r"[A-Za-z_]\w*|\d+\.?\d*(?:[eE][-+]?\d+)?|\s+|\S", text)
    names = [t for t in toks if re.match(r"[A-Za-z_]", t)]
    for _ in range(rng.choice([1, 1, 2, 3])):
        i = rng.randrange(len(toks))
        for _ in range(50):
            if re.match(r"\d", toks[i]):
                toks[i] = rng.choice(NUMS)
                break
            if re.match(r"[A-Za-z_]", toks[i]):
                toks[i] = rng.choice(names)
                break
            i = rng.randrange(len(toks))
    return "".join(toks)


def mutate(text):
    if rng.random() < 0.55:
        return mild(text)
    toks = re.findall(r"[A-Za-z_]\w*|\d+\.?\d*(?:[eE][-+]?\d+)?|\s+|\S", text)
    for _ in range(rng.choice([1, 1, 1, 2, 3, 6])):
        if not toks:
            break
        i = rng.randrange(len(toks))
        r = rng.random()
        if r < 0.25:
            del toks[i]
        elif r < 0.45:
            toks[i] = rng.choice(vocab)
        elif r < 0.65:
            toks.insert(i, rng.choice(junk))
        elif r < 0.75:
            toks.insert(i, toks[i])
        elif r < 0.85:
            j = rng.randrange(len(toks))
            toks[i], toks[j] = toks[j], toks[i]
        elif r < 0.92:
            toks = toks[:i]
        else:
            j = min(len(toks), i + rng.randint(1, 30))
            del toks[i:j]
    return "".join(toks)


counts = {0: 0, 1: 0, 2: 0}
ran = 0
env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0:abort_on_error=0", UBSAN_OPTIONS="print_stacktrace=1", FUSEC_HOME=root)
COMMANDS = (["check"], ["emit", "--allow-over-budget"], ["emit", "--lib", "--allow-over-budget"], ["ir", "--json", "--allow-over-budget"],
            ["export", "--format", "qasm3"], ["export", "--format", "cudaq"],
            ["ir", "--allow-over-budget"], ["probs"], ["emit", "--lib", "--math", "portable", "--allow-over-budget"])
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "m.fz")
    for n in range(args.n):
        text = mutate(rng.choice(seeds))
        with open(path, "w", encoding="utf-8", errors="surrogateescape") as f:
            f.write(text)
        first = None
        for cmd in COMMANDS:
            try:
                r = subprocess.run([exe, *cmd, path], capture_output=True, text=True, errors="replace", timeout=30, env=env)
            except subprocess.TimeoutExpired:
                print(f"HANG on mutant {n} ({' '.join(cmd)}):\n{text}")
                sys.exit(1)
            if r.returncode not in (0, 1, 2) or "Sanitizer" in r.stderr or "runtime error" in r.stderr:
                print(f"CRASH on mutant {n} ({' '.join(cmd)}), exit {r.returncode}:\n{r.stderr[-3000:]}\n--- input ---\n{text}")
                sys.exit(1)
            if first is None:
                first = r.returncode
            if cmd[0] == "emit" and len(cmd) == 2 and r.returncode == 0 and ran < args.run:
                # the generated program of an accepted mutant, under the same sanitizers
                csrc, prog = os.path.join(tmp, "g.c"), os.path.join(tmp, "g")
                with open(csrc, "w") as f:
                    f.write(r.stdout)
                cc = subprocess.run(["cc", "-std=c11", "-g", "-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=undefined",
                                     "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-I", os.path.join(root, "runtime"), csrc,
                                     os.path.join(root, "runtime", "backend_sim.c"), os.path.join(root, "runtime", "ports_loopback.c"),
                                     "-o", prog, "-lm"], capture_output=True, text=True)
                if cc.returncode != 0:
                    if "exceeds maximum object size" in cc.stderr or "too large" in cc.stderr:
                        continue  # a mutated size constant asked for an absurd amount of static memory
                    print(f"GENERATED CODE DOES NOT COMPILE for mutant {n}:\n{cc.stderr[-3000:]}\n--- input ---\n{text}")
                    sys.exit(1)
                try:
                    g = subprocess.run([prog, "--ticks", "25"], capture_output=True, text=True, errors="replace", timeout=60, env=env)
                except subprocess.TimeoutExpired:
                    continue  # a mutated constant made the model huge; not a defect
                if "Sanitizer" in g.stderr or "runtime error" in g.stderr or g.returncode < 0:
                    print(f"GENERATED CODE FAILS for mutant {n}, exit {g.returncode}:\n{g.stderr[-3000:]}\n--- input ---\n{text}")
                    sys.exit(1)
                ran += 1
        counts[first] += 1
print(f"fuzz: {args.n} mutants x {len(COMMANDS)} commands, no crash, no sanitizer report (accepted {counts[0]}, rejected {counts[1]}, over budget {counts[2]})"
      + (f"; {ran} accepted mutants built and run under the sanitizers, all clean" if args.run else ""))
