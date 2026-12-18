#!/usr/bin/env python3
"""same_bits.py - the portable math functions give the same bits on every compiler and machine.

What is checked: that the eleven functions of runtime/fz_math.h (exp, expm1, log, log10, sin, cos,
tan, sinh, cosh, tanh, pow) return the same bit pattern for the same input under every compiler
configuration found here, both with IEEE subnormal numbers and with subnormal numbers flushed to
zero (the default of native programs made by fusec), and that tools/fz_math.py (the Python
transliteration used by the IR executor) returns the same bits as the C code.

How: tests/math/fzm_bits.c is built once per configuration, always with -ffp-contract=off as fusec
builds generated programs:
    cc-O2           $CC (default cc) -O2                       the reference
    clang-O2        clang -O2
    cc-O3-native    $CC -O3 -march=native
    clang-O3-native clang -O3 -march=native
    aarch64         aarch64-linux-gnu-gcc -O2 -static, run under qemu-aarch64
    wasm32          clang --target=wasm32 -nostdlib, run with the Python module wasmtime
Each native build also runs with --ftz (labels ending in -ftz): subnormal numbers flushed to zero as
runtime/fz_main.inc sets it (x86-64 MXCSR FTZ and DAZ, AArch64 FPCR.FZ); these are compared with
cc-O2-ftz. wasm32 has no such mode. Results with and without flushing differ where subnormal
numbers occur; that difference is counted and shown, not failed. It also serves as a control of the
comparison: block 0 of every function (its edge set) is compared input by input between cc-O2 and
cc-O2-ftz, and the check fails if the two block hashes are equal although results differ (or differ
although no result does), or if results there are subnormal without flushing, from operands that
are not, and no result changes with flushing.
Each run hashes the first N inputs of every function in blocks of 2^20 (N is rounded up to whole
blocks); the input sequence starts with an edge set and continues pseudo-randomly (see fzm_bits.c).
Every block hash is compared with the reference, function by function. A block whose input hash
differs means that the input generator itself differs (a fault of this test); a block whose result
hash differs is a difference of fz_math.h and is located input by input. Results are compared with
all NaNs treated as one value; a difference only in the sign or payload of a NaN is shown separately
and does not fail the check (C leaves them unspecified: x86-64 makes negative NaNs, AArch64 positive
ones). The Python transliteration is compared input by input with the reference on the first
--n-python inputs of each function.
Hash files made elsewhere are compared with --import FILE LABEL, for example those written on Windows
by tests/math/msvc_bits.cmd (MSVC); the mode is taken from the file. An imported file must hold every
block of the reference, for every function (make it with at least the N of this run); a file with
fewer blocks fails the check, and the table names the label and the functions. Blocks of an imported
file beyond the blocks computed here are listed as not compared (use --n to cover them).
--control adds a build that allows contraction into fused multiply-add (-march=native
-ffp-contract=fast). Its differences are not counted, but on a CPU with FMA (the flag fma in
/proc/cpuinfo on x86-64; always on AArch64) at least one of its blocks must differ from the
reference, or the check fails: this shows that the comparison can see a difference.
A known difference is shown separately and not counted: with flushing, x86-64 decides after rounding
whether a result is below the smallest normal number 2^-1022 and AArch64 before rounding, so a
product whose exact value lies in [2^-1022 (1 - 2^-54), 2^-1022) becomes 2^-1022 on one and 0 on the
other. In fz_math.h only the integer-exponent path of pow multiplies two values that can give such a
product; FTZ_PROBES below are inputs of pow found by a search where this happens. They are evaluated
on every native build in both modes ('fzm_bits eval'); any other difference among them counts.

Needs: python3 and a C compiler. Used when present (skipped otherwise): clang; aarch64-linux-gnu-gcc
and qemu-aarch64; clang with the wasm32 target and wasm-ld, and the Python module wasmtime.

    python3 tests/math/same_bits.py           default sizes, per function: 8 blocks (8388608 inputs) natively,
                                              2 blocks under emulation, 4 in wasm32, 20000 inputs in Python
    python3 tests/math/same_bits.py --large   per function: 10^8 inputs (96 blocks) natively, 10^7 under
                                              emulation and in wasm32, 10^6 in Python, in both modes
    options: --n N --n-emu N --n-wasm N --n-python N --modes ieee,ftz --jobs J --control
             --import FILE LABEL --keep DIR

Exit status 0 when every compared result is identical and the controls pass; 1 when a result
differs, a build or run fails, a configuration (an imported file) has fewer blocks than the
reference, or a control fails; 2 when the reference cannot be built.
"""
import argparse
import array
import multiprocessing
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
RUNTIME = os.path.join(ROOT, 'runtime')
SRC = os.path.join(HERE, 'fzm_bits.c')
BLK = 1048576
NAMES = ['exp', 'expm1', 'log', 'log10', 'sin', 'cos', 'tan', 'sinh', 'cosh', 'tanh', 'pow']
MASK = (1 << 64) - 1
REF = {'ieee': 'cc-O2', 'ftz': 'cc-O2-ftz'}
LOCATE = 4  # differing blocks located input by input, per configuration and function
# pow(x, y) whose last product has an exact value in [2^-1022 (1 - 2^-54), 2^-1022): with flushing, 2^-1022 on x86-64
# and 0 on AArch64 (so 2^1022 and +inf for the negative exponent); 2^-1022 on both without flushing (see the header)
FTZ_PROBES = [('pow', '0x1.792193ebef38ap-4', '297'), ('pow', '0x1.792193ebef38ap-4', '-297')]


def have(cmd):
    return shutil.which(cmd) is not None


def run_quiet(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode == 0, (p.stdout + p.stderr).strip()


def cpu_fma():
    """whether this CPU has fused multiply-add: True or False, None when it cannot be told"""
    if platform.machine().lower() in ('aarch64', 'arm64'):
        return True  # FMADD belongs to the base AArch64 instruction set
    try:
        with open('/proc/cpuinfo') as fh:
            for line in fh:
                if line.startswith('flags') and ':' in line:
                    return 'fma' in line.split(':', 1)[1].split()
    except OSError:
        pass
    return None


def parse_hash(text):
    """'B func block first count hin hout hraw nan' lines -> {(func, block): (first, count, hin, hout, hraw, nan)}"""
    out = {}
    build = ''
    for line in text.splitlines():
        p = line.split()
        if line.startswith('# build'):
            build = line[len('# build '):].strip()
        if len(p) == 9 and p[0] == 'B':
            out[(p[1], int(p[2]))] = (int(p[3]), int(p[4]), p[5], p[6], p[7], int(p[8]))
    return out, build


def run_parts(cmd, nblocks, jobs):
    """run 'cmd hash all N PART NPARTS' in parallel processes and return the parsed hashes"""
    n = nblocks * BLK
    jobs = max(1, min(jobs, nblocks))
    procs = [subprocess.Popen(cmd + ['hash', 'all', str(n), str(p), str(jobs)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True) for p in range(jobs)]
    res = {}
    build = ''
    err = ''
    for p in procs:
        o, e = p.communicate()
        if p.returncode != 0:
            err += e or 'exit status %d' % p.returncode
        h, b = parse_hash(o)
        res.update(h)
        build = build or b
    if err:
        raise RuntimeError(err.strip()[:400])
    if len(res) != nblocks * len(NAMES):
        raise RuntimeError('%d block hashes instead of %d' % (len(res), nblocks * len(NAMES)))
    return res, build


def wasm_instance(path):
    import wasmtime
    store = wasmtime.Store()
    ex = wasmtime.Instance(store, wasmtime.Module.from_file(store.engine, path), []).exports(store)
    ex['fzm_init'](store)
    return store, ex


def wasm_worker(args):
    """the hash blocks of one share of the work, computed in wasm32 (runs in its own process)"""
    path, nblocks, part, nparts = args
    store, ex = wasm_instance(path)
    lines = []
    for f, name in enumerate(NAMES):
        for b in range(part, nblocks, nparts):
            hout = ex['fzm_block'](store, f, b * BLK, BLK) & MASK
            lines.append('B %s %d %d %d %016x %016x %016x %d' % (name, b, b * BLK, BLK, ex['fzm_hin'](store) & MASK, hout,
                                                                 ex['fzm_hraw'](store) & MASK, ex['fzm_nan'](store) & MASK))
    return '\n'.join(lines)


def block_values(runner, f, first, count):
    """inputs and results of inputs first..first+count-1: an array of x, y, result bit patterns"""
    kind, how = runner
    out = array.array('Q')
    if kind == 'wasm':
        store, ex = wasm_instance(how)
        for i in range(first, first + count):
            r = ex['fzm_one'](store, f, i) & MASK
            out.extend([ex['fzm_in_x'](store) & MASK, ex['fzm_in_y'](store) & MASK, r])
        return out
    exe, opts = how
    data = subprocess.run(exe + opts + ['dump', NAMES[f], str(first), str(count)], capture_output=True, check=True).stdout
    rec = array.array('Q')
    rec.frombytes(data)  # x, y, result, C library result (unused here)
    for k in range(0, len(rec), 4):
        out.extend(rec[k:k + 3])
    return out


def is_nan(u):
    return (u & 0x7FF0000000000000) == 0x7FF0000000000000 and (u & 0x000FFFFFFFFFFFFF) != 0


def is_sub(u):
    return (u & 0x7FF0000000000000) == 0 and (u & 0x000FFFFFFFFFFFFF) != 0


def as_double(u):
    return struct.unpack('<d', struct.pack('<Q', u))[0]


def locate(runners, label, ref, fname, blk, nan_only):
    """the inputs of one block where the results of label and ref differ"""
    f = NAMES.index(fname)
    a = block_values(runners[label], f, blk * BLK, BLK)
    b = block_values(runners[ref], f, blk * BLK, BLK)
    rows = []
    for k in range(0, len(a), 3):
        if a[k + 2] != b[k + 2] and (is_nan(a[k + 2]) and is_nan(b[k + 2])) == nan_only:
            rows.append((blk * BLK + k // 3, a[k], a[k + 1], a[k + 2], b[k + 2]))
    return rows


def ftz_block0(runners, fname):
    """block 0 of one function with and without flushing (cc-O2-ftz, cc-O2), input by input: the inputs whose results
    differ, the number of results that are subnormal without flushing although no operand is (flushing must change
    them), and how many of those it changes"""
    f = NAMES.index(fname)
    a = block_values(runners['cc-O2-ftz'], f, 0, BLK)
    b = block_values(runners['cc-O2'], f, 0, BLK)
    rows, nsub, nchanged = [], 0, 0
    for k in range(0, len(a), 3):
        mine, theirs = a[k + 2], b[k + 2]
        if mine == theirs and theirs & 0x7FF0000000000000:
            continue  # the same result, neither zero nor subnormal
        differ = mine != theirs and not (is_nan(mine) and is_nan(theirs))
        if differ:
            rows.append((k // 3, a[k], a[k + 1], mine, theirs))
        if is_sub(theirs) and not is_sub(b[k]) and not is_sub(b[k + 1]):
            nsub += 1
            nchanged += differ
    return rows, nsub, nchanged


def twin_worker(args):
    """compare tools/fz_math.py with the reference C results on inputs first..first+count-1 of one function"""
    exe, f, first, count = args
    sys.path.insert(0, os.path.join(ROOT, 'tools'))
    import fz_math as M
    fn = [M.exp, M.expm1, M.log, M.log10, M.sin, M.cos, M.tan, M.sinh, M.cosh, M.tanh, M.pow][f]
    data = subprocess.run([exe, 'dump', NAMES[f], str(first), str(count)], capture_output=True, check=True).stdout
    vals = array.array('d')
    vals.frombytes(data)
    bad = 0
    examples = []
    for k in range(0, len(vals), 4):
        x, y, c = vals[k], vals[k + 1], vals[k + 2]
        try:
            p = fn(x, y) if f == 10 else fn(x)
        except Exception as e:  # the Python version raised where C returned a value
            p = None
            why = 'Python raised %s' % type(e).__name__
        if p is not None:
            if struct.pack('<d', p) == struct.pack('<d', c) or (p != p and c != c):
                continue
            why = 'Python %s' % p.hex()
        bad += 1
        if len(examples) < 3:
            examples.append('%s(%s%s): C %s, %s' % (NAMES[f], x.hex(), ', ' + y.hex() if f == 10 else '', c.hex(), why))
    return f, len(vals) // 4, bad, examples


def show_rows(label, ref, rows, n=3):
    for i, x, y, mine, theirs in rows[:n]:
        print('      input %d x=%s y=%s: %s %016x (%r), %s %016x (%r)' % (i, as_double(x).hex(), as_double(y).hex(), label, mine,
                                                                         as_double(mine), ref, theirs, as_double(theirs)))


def compare(results, ref, label):
    """per function: blocks compared, blocks whose input hash differs, whose results differ, whose NaN bits only differ;
    blocks of label that the reference does not have, and blocks with a different extent"""
    per = {f: {'n': 0, 'din': 0, 'dout': [], 'draw': []} for f in NAMES}
    extra = mism = 0
    for key, v in sorted(results[label].items(), key=lambda kv: (NAMES.index(kv[0][0]), kv[0][1])):
        r = results[ref].get(key)
        if r is None:
            extra += 1
            continue
        if r[:2] != v[:2]:
            mism += 1
            continue
        s = per[key[0]]
        s['n'] += 1
        if r[2] != v[2]:
            s['din'] += 1
        elif r[3] != v[3]:
            s['dout'].append(key[1])
        elif r[4] != v[4]:
            s['draw'].append(key[1])
    return per, extra, mism


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--n', type=int, default=8 * BLK, help='inputs per function for native builds (default 8 blocks = 8388608)')
    ap.add_argument('--n-emu', type=int, default=2 * BLK, help='inputs per function under qemu-aarch64 (default 2 blocks)')
    ap.add_argument('--n-wasm', type=int, default=4 * BLK, help='inputs per function in wasm32 (default 4 blocks)')
    ap.add_argument('--n-python', type=int, default=20000, help='inputs per function for tools/fz_math.py (default 20000)')
    ap.add_argument('--large', action='store_true', help='10^8 native, 10^7 emulated and wasm32, 10^6 Python, per function '
                    '(an explicit --n-emu, --n-wasm or --n-python wins)')
    ap.add_argument('--modes', default='ieee,ftz', help='ieee (subnormal numbers kept), ftz (flushed to zero), or both (default)')
    ap.add_argument('--jobs', type=int, default=min(4, os.cpu_count() or 1), help='parallel processes (default min(4, CPUs))')
    ap.add_argument('--control', action='store_true', help='add a build with contraction allowed, which should differ')
    ap.add_argument('--import', dest='imports', nargs=2, action='append', default=[], metavar=('FILE', 'LABEL'),
                    help='compare a hash file made elsewhere (fzm_bits [--ftz] hash all N)')
    ap.add_argument('--keep', metavar='DIR', help='build in DIR and keep it (default: a temporary directory)')
    a = ap.parse_args()
    if a.large:
        given = {s.split('=')[0] for s in sys.argv[1:]}
        a.n = max(a.n, 10 ** 8)
        if '--n-emu' not in given:
            a.n_emu = 10 ** 7
        if '--n-wasm' not in given:
            a.n_wasm = 10 ** 7
        if '--n-python' not in given:
            a.n_python = 10 ** 6
    modes = [m for m in a.modes.split(',') if m]
    if not modes or any(m not in REF for m in modes):
        print('same bits: unknown mode in --modes %s (ieee, ftz)' % a.modes)
        return 2
    nb = {k: max(1, -(-v // BLK)) for k, v in (('native', a.n), ('emu', a.n_emu), ('wasm', a.n_wasm))}
    nb['native'] = max(nb.values())  # the references must cover every block that is compared
    cc = os.environ.get('CC', 'cc')
    work = a.keep or tempfile.mkdtemp(prefix='fzm_bits_')
    os.makedirs(work, exist_ok=True)
    common = ['-std=c11', '-ffp-contract=off', '-fno-math-errno', '-I' + RUNTIME, SRC]

    # (label, build command, run prefix, blocks); the first one is the reference
    builds_todo = [('cc-O2', [cc, '-O2'] + common, [], nb['native'])]
    skipped = []
    if have('clang'):
        builds_todo.append(('clang-O2', ['clang', '-O2'] + common, [], nb['native']))
    builds_todo.append(('cc-O3-native', [cc, '-O3', '-march=native'] + common, [], nb['native']))
    if have('clang'):
        builds_todo.append(('clang-O3-native', ['clang', '-O3', '-march=native'] + common, [], nb['native']))
    else:
        skipped.append('clang (not found)')
    if have('aarch64-linux-gnu-gcc') and have('qemu-aarch64'):
        builds_todo.append(('aarch64', ['aarch64-linux-gnu-gcc', '-O2', '-static'] + common, ['qemu-aarch64'], nb['emu']))
    else:
        skipped.append('aarch64 (aarch64-linux-gnu-gcc and qemu-aarch64 not found)')
    if a.control and 'ieee' in modes:
        builds_todo.append(('control-fma', [cc, '-O2', '-march=native', '-std=c11', '-ffp-contract=fast', '-I' + RUNTIME, SRC], [],
                            nb['native']))
    elif a.control:
        skipped.append('control (it needs the mode ieee)')

    results, builds, runners, group, failed = {}, {}, {}, {}, []
    expect = {}  # blocks per function computed for each configuration made here (an imported file must hold all of the reference)
    for label, cmd, prefix, blocks in builds_todo:
        exe = os.path.join(work, 'fzm_' + label)
        ok, msg = run_quiet(cmd + ['-o', exe, '-lm'])
        if not ok:
            if label == 'cc-O2':
                print('same bits: FAILED (the reference build failed: %s)' % msg[:300])
                return 2
            failed.append('%s: %s' % (label, msg.splitlines()[0] if msg else 'build failed'))
            continue
        for mode in modes:
            if mode == 'ftz' and label == 'control-fma':
                continue
            run_label = label + ('-ftz' if mode == 'ftz' else '')
            opts = ['--ftz'] if mode == 'ftz' else []
            print('%-20s %3d blocks x %d functions ...' % (run_label, blocks, len(NAMES)), flush=True)
            try:
                results[run_label], builds[run_label] = run_parts(prefix + [exe] + opts, blocks, a.jobs)
            except RuntimeError as e:
                failed.append('%s: %s' % (run_label, e))
                if run_label in REF.values():
                    print('same bits: FAILED (the reference run failed: %s)' % e)
                    return 2
                continue
            runners[run_label] = ('native', (prefix + [exe], opts))
            group[run_label] = mode
            expect[run_label] = blocks

    try:
        import wasmtime  # noqa: F401
        has_wasmtime = True
    except ImportError:
        has_wasmtime = False
    wasm = os.path.join(work, 'fzm_bits.wasm')
    if 'ieee' not in modes:
        pass
    elif have('clang') and have('wasm-ld') and has_wasmtime:
        ok, msg = run_quiet(['clang', '--target=wasm32', '-std=c11', '-O2', '-DFZM_FREESTANDING', '-ffreestanding', '-nostdlib',
                             '-ffp-contract=off', '-fno-builtin', '-I' + RUNTIME, SRC, os.path.join(RUNTIME, 'fz_freestanding.c'),
                             '-Wl,--no-entry', '-o', wasm])
        if ok:
            print('%-20s %3d blocks x %d functions ...' % ('wasm32', nb['wasm'], len(NAMES)), flush=True)
            jobs = max(1, min(a.jobs, nb['wasm']))
            with multiprocessing.Pool(jobs) as pool:
                outs = pool.map(wasm_worker, [(wasm, nb['wasm'], p, jobs) for p in range(jobs)])
            results['wasm32'], _ = parse_hash('\n'.join(outs))
            try:
                from importlib.metadata import version
                wv = version('wasmtime')
            except Exception:
                wv = '?'
            builds['wasm32'] = 'clang --target=wasm32 -O2, wasmtime %s (Python module)' % wv
            runners['wasm32'] = ('wasm', wasm)
            group['wasm32'] = 'ieee'
            expect['wasm32'] = nb['wasm']
        else:
            failed.append('wasm32: %s' % (msg.splitlines()[0] if msg else 'build failed'))
    else:
        skipped.append('wasm32 (needs clang, wasm-ld and the Python module wasmtime)')

    imported = []
    for path, label in a.imports:
        if label in results or label in imported:
            failed.append('%s: this label is already used (%s not read)' % (label, path))
            continue
        imported.append(label)
        with open(path) as fh:
            hashes, builds[label] = parse_hash(fh.read())
        group[label] = 'ftz' if 'flush to zero' in builds[label] else 'ieee'
        if not hashes:
            failed.append('%s: no block hashes in %s' % (label, path))
        elif group[label] not in modes:
            print('  skip  %s (made in a mode that is not compared in this run)' % label)
        else:
            results[label] = hashes

    total_bad = 0
    located = []
    incomplete = []
    for mode in modes:
        ref = REF[mode]
        if ref not in results:
            continue
        nref_f = {f: 0 for f in NAMES}
        for f, _ in results[ref]:
            nref_f[f] += 1
        print()
        print('mode %s: reference %s (%s), -std=c11 -O2 -ffp-contract=off' % (
            'ieee (subnormal numbers kept)' if mode == 'ieee' else 'ftz (subnormal numbers flushed to zero)', ref, builds.get(ref, '')))
        print('number of blocks of %d inputs whose results differ from the reference, per function (INn: n blocks whose inputs differ)'
              % BLK)
        print('%-20s %6s %11s  %s  %s' % ('configuration', 'blocks', 'inputs/func', ' '.join('%5s' % f for f in NAMES), 'compiler'))
        nref = len({k[1] for k in results[ref]})
        print('%-20s %6d %11d  %s  %s' % (ref, nref, nref * BLK, ' '.join('%5s' % '-' for _ in NAMES), builds.get(ref, '')))
        notes = []
        for label in results:
            if group.get(label) != mode or label == ref:
                continue
            per, extra, mism = compare(results, ref, label)
            nblk = min(per[f]['n'] for f in NAMES)
            cells = []
            for f in NAMES:
                s = per[f]
                cells.append('%5s' % (len(s['dout']) if not s['din'] else 'IN%d' % s['din']))
                if s['dout']:
                    located.append((label, ref, f, s['dout'], False))
                if s['draw']:
                    located.append((label, ref, f, s['draw'], True))
                if label != 'control-fma':
                    total_bad += s['din'] + len(s['dout'])
            print('%-20s %6d %11d  %s  %s' % (label, nblk, nblk * BLK, ' '.join(cells), builds.get(label, '')))
            raw = ['%s %d' % (f, len(per[f]['draw'])) for f in NAMES if per[f]['draw']]
            if raw:
                notes.append('  %s: blocks where only the sign or payload of a NaN differs (not counted): %s' % (label, ', '.join(raw)))
            if extra:
                notes.append('  %s: %d blocks beyond the reference were not compared (give a larger --n)' % (label, extra))
            if mism:
                notes.append('  %s: %d blocks have a different extent from the reference (counted as differing)' % (label, mism))
                if label != 'control-fma':
                    total_bad += mism
            # every block of the reference must have been compared (a configuration made here: every block it was given)
            want = {f: min(expect.get(label, nref_f[f]), nref_f[f]) for f in NAMES}
            few = ['%s %d of %d' % (f, per[f]['n'], want[f]) for f in NAMES if per[f]['n'] < want[f]]
            if few:
                incomplete.append('%s: compared on fewer blocks than the reference: %s%s' % (
                    label, ', '.join(few), ' (an imported file must hold every block of the reference: make it with N >= %d)'
                    % (max(nref_f.values()) * BLK) if label in imported else ''))
                notes.append('  %s: FEWER BLOCKS than the reference for %d functions (counted as failed, listed below)' % (
                    label, len(few)))
        if notes:
            print('\n'.join(notes))

    # locate the differing inputs (the control build is only counted)
    for label, ref, fname, blks, nan_only in located:
        if label == 'control-fma':
            continue
        if label not in runners:
            print('  %s %s: %d block(s) differ (an imported file: list them with fzm_bits list on that machine)' % (
                label, fname, len(blks)))
            continue
        what = 'NaN sign or payload differs' if nan_only else 'RESULTS DIFFER'
        total = 0
        first_rows = None
        for blk in blks[:LOCATE]:
            rows = locate(runners, label, ref, fname, blk, nan_only)
            total += len(rows)
            first_rows = first_rows or rows
        more = ' (in the first %d of %d blocks)' % (LOCATE, len(blks)) if len(blks) > LOCATE else ''
        print('  %s %s: %s at %d inputs%s, e.g.' % (label, fname, what, total, more))
        show_rows(label, ref, first_rows or [])

    py_bad = 0
    py_n = 0
    if a.n_python > 0 and 'ieee' in modes:
        exe = runners['cc-O2'][1][0][-1]
        chunk = 25000
        tasks = [(exe, f, s, min(chunk, a.n_python - s)) for f in range(len(NAMES)) for s in range(0, a.n_python, chunk)]
        with multiprocessing.Pool(max(1, a.jobs)) as pool:
            outs = pool.map(twin_worker, tasks)
        examples = [e for o in outs for e in o[3]]
        py_bad = sum(o[2] for o in outs)
        py_n = sum(o[1] for o in outs)
        bad_f = {}
        for o in outs:
            bad_f[NAMES[o[0]]] = bad_f.get(NAMES[o[0]], 0) + o[2]
        print()
        print('tools/fz_math.py under Python %s against %s, input by input: %d inputs per function; differing results: %s' % (
            sys.version.split()[0], REF['ieee'], a.n_python, ', '.join('%s %d' % (f, bad_f.get(f, 0)) for f in NAMES)))
        for e in examples[:5]:
            print('    ' + e)
    # the inputs where the flushing rules of x86-64 and AArch64 give different results (see the header)
    probe_bad = probe_known = 0
    natives = [l for l in runners if runners[l][0] == 'native' and not l.startswith('control')]
    if natives:
        print()
        print('flushing rule (x86-64 decides after rounding, AArch64 before): known inputs, evaluated on every native build')
    for f, xs, ys in FTZ_PROBES:
        res = {}
        for label in natives:
            how, opts = runners[label][1]
            p = subprocess.run(how + opts + ['eval', f, xs, ys], capture_output=True, text=True)
            res[label] = int(p.stdout.split()[0], 16) if p.returncode == 0 and p.stdout.split() else None
        groups = {}
        for label, u in res.items():
            groups.setdefault(u, []).append(label)
        print('  %s(%s, %s): %s' % (f, xs, ys, '; '.join('%s %s' % ('failed' if u is None else as_double(u).hex(), ', '.join(ls))
                                                       for u, ls in groups.items())))
        for mode in modes:
            for arch in ('aarch64', 'host'):
                vals = {u for l, u in res.items() if group.get(l) == mode and l.startswith('aarch64') == (arch == 'aarch64')}
                if None in vals or len(vals) > 1:
                    probe_bad += 1
                    print('    DIFFER within one architecture (%s, mode %s): counted' % (arch, mode))
            if mode == 'ieee' and len({u for l, u in res.items() if group.get(l) == 'ieee'}) > 1:
                probe_bad += 1
                print('    DIFFER without flushing: counted')
        if 'ftz' in modes and len({u for l, u in res.items() if group.get(l) == 'ftz'}) > 1:
            probe_known += 1
            print('    with flushing the architectures differ here (known; not counted)')
    print()
    for s in skipped:
        print('  skip  ' + s)
    for s in failed + incomplete:
        print('  FAIL  ' + s)

    # the controls of the comparison itself (see the header); their own differences are not counted
    control_bad = []
    controls = []
    if 'control-fma' in results:
        per, _, _ = compare(results, REF['ieee'], 'control-fma')
        cdiff = sum(len(per[f]['dout']) for f in NAMES)
        fma = cpu_fma()
        print('control: with contraction allowed, %d of %d blocks differ from the reference (%s)' % (
            cdiff, sum(per[f]['n'] for f in NAMES), 'the CPU has FMA: must be > 0' if fma else
            'the CPU has no FMA: not required' if fma is False else 'not known whether the CPU has FMA: not required'))
        if fma and not cdiff:
            control_bad.append('control: no block differs although contraction into FMA was allowed on a CPU with FMA: the '
                               'comparison does not see differences of results')
        controls.append('contraction changes %d blocks' % cdiff)
    # flush to zero against IEEE: results differ where subnormal numbers occur (shown, not failed). Block 0 is also compared
    # input by input: its hash must differ exactly when its results do, and results that are subnormal without flushing
    # (made from operands that are not) must change with flushing
    if 'cc-O2' in results and 'cc-O2-ftz' in results:
        diff = sorted(k for k, v in results['cc-O2-ftz'].items() if k in results['cc-O2'] and results['cc-O2'][k][3] != v[3])
        print('flush to zero against IEEE (cc-O2-ftz and cc-O2): %d of %d blocks differ (expected where subnormal numbers occur)' % (
            len(diff), len(results['cc-O2-ftz'])))
        nsub_all = nfunc = 0
        for fname in NAMES:
            rows, nsub, nchanged = ftz_block0(runners, fname)
            hdiff = (fname, 0) in diff
            nsub_all += nsub
            nfunc += hdiff
            if rows or nsub:
                print('    %s: %d inputs of block 0 (the edge set and the first random inputs) differ%s%s' % (
                    fname, len(rows), '; %d results are subnormal without flushing (from operands that are not), flushing '
                    'changes %d' % (nsub, nchanged) if nsub else '', ', e.g.' if rows else ''))
                show_rows('ftz', 'ieee', rows, 1)
            if bool(rows) != hdiff:
                control_bad.append('flush to zero: %s: the hashes of block 0 %s, but %d of its results differ' % (
                    fname, 'differ' if hdiff else 'are equal', len(rows)))
            if nsub and not nchanged:
                control_bad.append('flush to zero: %s: %d results of block 0 are subnormal without flushing, and flushing changes '
                                   'none of them' % (fname, nsub))
        if not nsub_all:
            control_bad.append('flush to zero: no result of block 0 is subnormal without flushing: this control sees nothing')
        controls.append('flushing changes block 0 of %d functions' % nfunc)
    for s in control_bad:
        print('  FAIL  ' + s)
    if not a.keep:
        shutil.rmtree(work, ignore_errors=True)
    compared = [l for l in results if l not in REF.values() and l != 'control-fma']
    if total_bad or py_bad or probe_bad or failed or incomplete or control_bad:
        print('same bits: FAILED (%d differing blocks, %d differing Python results, %d differing results at the flushing probes, '
              '%d failed builds or runs, %d configurations compared on fewer blocks than the reference, %d failed controls)' % (
                  total_bad, py_bad, probe_bad, len(failed), len(incomplete), len(control_bad)))
        return 1
    print('same bits: OK (%s%s compared with %s on 11 functions; no compared result differs%s%s)' % (
        ', '.join(compared), ' and Python (%d results)' % py_n if py_n else '', ' and '.join(REF[m] for m in modes if REF[m] in results),
        '; the known difference of the flushing rules at %d probe inputs is shown above' % probe_known if probe_known else '',
        '; controls: ' + ', '.join(controls) if controls else ''))
    return 0


if __name__ == '__main__':
    sys.exit(main())
