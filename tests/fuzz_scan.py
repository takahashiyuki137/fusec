#!/usr/bin/env python3
"""Robustness check for 'fusec scan'.

The scanner reads Python files that it did not write and must cope with anything:
half-written code, other encodings, binary junk. This script mutates the example
files of tests/scan and the Python files of this package, at byte, token and line
level, and feeds every mutant to a sanitizer build of fusec. A mutant may produce
findings or none, or be refused as unreadable; what must never happen is a crash,
a sanitizer report, a hang, or an exit status other than 0, 1 or 2.

Usage: python3 tests/fuzz_scan.py [--n 3000] [--seed 1]
Builds build/fusec_asan with -fsanitize=address,undefined first.
"""
import argparse, glob, os, random, re, subprocess, sys, tempfile

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=3000)
ap.add_argument("--seed", type=int, default=1)
args = ap.parse_args()
rng = random.Random(args.seed)

exe = os.path.join(root, "build", "fusec_asan")
os.makedirs(os.path.dirname(exe), exist_ok=True)
src = sorted(glob.glob(os.path.join(root, "src", "*.c")))
subprocess.run(["cc", "-std=c11", "-g", "-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=undefined",
                f'-DFUSEC_DEFAULT_HOME="{root}"', *src, "-o", exe, "-lm"], check=True)

paths = sorted(glob.glob(os.path.join(root, "tests", "scan", "*.py")))
for sub in ("tools", "bridges", "bench", "tests", os.path.join("tests", "crosscheck")):
    paths += sorted(glob.glob(os.path.join(root, sub, "*.py")))
seeds = [open(p, "rb").read() for p in paths]
TOK = re.compile(rb"[A-Za-z_]\w*|\d+\.?\d*|\r?\n[ \t]*|[ \t]+|\"\"\"|'''|\S")
junk = [b"(", b")", b"[", b"]", b"{", b"}", b":", b",", b".", b"=", b":=", b"==", b"->", b"**", b"*", b"@", b"\\", b"\\\n", b";", b"#",
        b'"', b"'", b'"""', b"'''", b'f"', b'f"{', b"}", b'rb"', b"\n", b"\n    ", b"\n\t", b"\r\n", b"\x0c", b"\t", b" " * 9,
        b"for", b"in", b"if", b"else", b"elif", b"while", b"def", b"class", b"with", b"as", b"try", b"except", b"finally", b"lambda", b"return",
        b"yield", b"import", b"from", b"async", b"await", b"global", b"nonlocal", b"not", b"and", b"or", b"is", b"None", b"self", b"self.",
        b"run(", b".run(", b".result()", b"execute(", b"cudaq.sample(", b"cp.asnumpy(", b".get()", b".item()", b".to(dev)", b"time.perf_counter()",
        b"@network_operation", b"@cudaq.kernel", b"from qiskit import *", b"import cupy as cp", b"0", b"1e309", b"0x", b"1_0", b"\xe3\x81\x82",
        b"\xff", b"\xfe\xff", b"\xc3", b"\x00", b"\x1b", b"\xef\xbb\xbf"]


def mutate(data):
    kind = rng.random()
    if kind < 0.45:  # token level
        toks = TOK.findall(data) or [b"x"]
        for _ in range(rng.choice([1, 1, 2, 3, 6])):
            op = rng.random()
            toks = toks or [b"x"]
            i = rng.randrange(len(toks))
            if op < 0.25:
                del toks[i]
            elif op < 0.50:
                toks.insert(i, rng.choice(junk))
            elif op < 0.65:
                toks[i] = rng.choice(junk)
            elif op < 0.80:
                j = rng.randrange(len(toks))
                toks[i], toks[j] = toks[j], toks[i]
            elif op < 0.90:
                toks[i:i] = toks[i:i + rng.randrange(1, 8)] * rng.randrange(1, 4)
            else:
                toks[i] = toks[i] * rng.choice([2, 50, 3000])
        return b"".join(toks)
    if kind < 0.65:  # line level: move, repeat, indent, drop
        lines = data.split(b"\n")
        for _ in range(rng.choice([1, 2, 4])):
            op = rng.random()
            lines = lines or [b""]
            i = rng.randrange(len(lines))
            if op < 0.25:
                del lines[i]
            elif op < 0.50:
                lines[i] = rng.choice([b"    ", b"\t", b" ", b"        "]) + lines[i]
            elif op < 0.70:
                lines[i] = lines[i].lstrip()
            elif op < 0.85:
                j = rng.randrange(len(lines))
                lines[i], lines[j] = lines[j], lines[i]
            else:
                lines[i:i] = lines[i:i + rng.randrange(1, 6)] * rng.randrange(1, 5)
        return b"\n".join(lines)
    if kind < 0.85:  # byte level
        b = bytearray(data)
        for _ in range(rng.choice([1, 2, 8, 40])):
            if not b:
                break
            i = rng.randrange(len(b))
            op = rng.random()
            if op < 0.4:
                b[i] = rng.randrange(256)
            elif op < 0.7:
                del b[i:i + rng.randrange(1, 30)]
            else:
                b[i:i] = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 12)))
        return bytes(b)
    if kind < 0.93:  # cut off, as a file being written
        return data[:rng.randrange(len(data) + 1)]
    if kind < 0.97:  # deep nesting
        d = rng.choice([50, 400, 5000])
        return data + b"\nx = " + rng.choice([b"(", b"[", b"{", b"f("]) * d + b"1" + rng.choice([b")", b"]", b""]) * rng.randrange(d + 1) + b"\n"
    return b"\n".join(rng.choice([b"", b"for a in b:", b"    " * rng.randrange(60) + b"x = y.run(z).result()", b"def f(" + b"a, " * rng.randrange(300) + b"):",
                                  b"while x:" , b"\t" * rng.randrange(40) + b"if x: break"]) for _ in range(rng.randrange(1, 400)))


options = [[], [], [], ["--json"], ["--lang", "ja"], ["--dump"], ["--level", "note"], ["--rules"]]
counts = {"findings": 0, "clean": 0, "unreadable": 0}
with tempfile.TemporaryDirectory() as tmp:
    for k in range(args.n):
        data = mutate(rng.choice(seeds))
        if rng.random() < 0.15:
            data = mutate(data)
        path = os.path.join(tmp, "m.py")
        with open(path, "wb") as f:
            f.write(data)
        opt = rng.choice(options)
        try:
            p = subprocess.run([exe, "scan", "--brief", *opt, path], capture_output=True, timeout=60, env={**os.environ, "ASAN_OPTIONS": "detect_leaks=1"})
        except subprocess.TimeoutExpired:
            keep = os.path.join(root, "build", "fuzz_scan_hang.py")
            open(keep, "wb").write(data)
            print(f"FAIL mutant {k}: no answer within 60 s; input kept in {keep}")
            sys.exit(1)
        err = p.stderr.decode("utf-8", "replace")
        if p.returncode not in (0, 1, 2) or "Sanitizer" in err or "runtime error" in err:
            keep = os.path.join(root, "build", "fuzz_scan_crash.py")
            open(keep, "wb").write(data)
            print(f"FAIL mutant {k} (options {opt}): exit status {p.returncode}; input kept in {keep}\n{err[:3000]}")
            sys.exit(1)
        counts["unreadable" if p.returncode == 1 else "findings" if p.returncode == 2 else "clean"] += 1
print(f"scan fuzz: {args.n} mutants of {len(seeds)} files, no crash, no sanitizer report, no hang "
      f"({counts['findings']} with findings, {counts['clean']} without, {counts['unreadable']} refused as unreadable)")
