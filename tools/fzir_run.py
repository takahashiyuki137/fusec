#!/usr/bin/env python3
"""Reference executor for the fusion IR (fzir JSON, written by 'fusec ir --json').

It knows nothing about fusec's internals: it reads the JSON, turns every block
into Python source, and runs the ticks. The quantum side is replayed from an
fzrec record (written by a generated program run with --record), so the
executor needs no simulator:

    fusec ir --json model.fz > model.json
    ./model --ticks 300 --record run.fzrec
    python3 tools/fzir_run.py model.json --record run.fzrec

It then checks, tick by tick, that the slot values it computes are bit-identical
to the recorded ones, and finally that the state checksum equals the one the
compiled program reported. That is a differential test of the C generator
against the IR, and a demonstration that the IR is complete.

All arithmetic is IEEE-754 double in the same operation order as the generated
C. Elementary functions come from the C library through Python's math module,
or from tools/fz_math.py with --math portable.
"""
import argparse
import json
import math
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fz_math  # noqa: E402

M64 = (1 << 64) - 1
INF = math.inf
NAN = math.nan


# ----------------------------------------------------------------- runtime helpers (mirror runtime/fz_rt.h)

def mix64(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64
    return x ^ (x >> 31)


def rand_bits(seed, tag, idx):
    return mix64(mix64(seed) ^ mix64(((tag << 40) ^ idx) & M64))


def rand01(seed, tag, idx):
    return float(rand_bits(seed, tag, idx) >> 11) * (1.0 / 9007199254740992.0)


def tick_seed(seed, k):
    return seed ^ mix64((0x7469636b00000000 + k) & M64)


def fdiv(a, b):
    try:
        return a / b
    except ZeroDivisionError:
        if a != a or a == 0.0:
            return NAN
        return math.copysign(INF, a) * math.copysign(1.0, b)


def ffloor(x):
    if x != x or x in (INF, -INF):
        return x
    return float(math.floor(x))


def fceil(x):
    if x != x or x in (INF, -INF):
        return x
    return float(math.ceil(x))


def ftrunc(x):
    if x != x or x in (INF, -INF):
        return x
    return float(math.trunc(x))


def fmod_(a, b):
    return a - b * ffloor(fdiv(a, b))


def fmin_(a, b):
    return b if a != a else (a if b != b else (a if a < b else b))


def fmax_(a, b):
    return b if a != a else (a if b != b else (a if a > b else b))


def clip(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def sign(x):
    return float((x > 0) - (x < 0))


def _wrap1(fn):
    def g(x):
        try:
            return fn(x)
        except OverflowError:
            return INF
        except ValueError:
            return NAN
    return g


class LibmMath:
    name = 'C library (through Python math)'
    exp = staticmethod(_wrap1(math.exp))
    expm1 = staticmethod(_wrap1(math.expm1))
    log10 = staticmethod(_wrap1(math.log10))
    log1p = staticmethod(_wrap1(math.log1p))
    sin = staticmethod(_wrap1(math.sin))
    cos = staticmethod(_wrap1(math.cos))
    tan = staticmethod(_wrap1(math.tan))
    asin = staticmethod(_wrap1(math.asin))
    acos = staticmethod(_wrap1(math.acos))
    atan = staticmethod(_wrap1(math.atan))
    sinh = staticmethod(_wrap1(math.sinh))
    cosh = staticmethod(_wrap1(math.cosh))
    tanh = staticmethod(_wrap1(math.tanh))

    @staticmethod
    def log(x):
        if x == 0.0:
            return -INF
        try:
            return math.log(x)
        except ValueError:
            return NAN

    @staticmethod
    def atan2(y, x):
        return math.atan2(y, x)

    @staticmethod
    def pow(x, y):
        try:
            return math.pow(x, y)
        except OverflowError:
            return INF
        except ValueError:
            return NAN if x < 0 else INF


class PortableMath:
    name = 'portable (tools/fz_math.py)'
    exp = staticmethod(fz_math.exp)
    expm1 = staticmethod(fz_math.expm1)
    log = staticmethod(fz_math.log)
    log10 = staticmethod(fz_math.log10)
    sin = staticmethod(fz_math.sin)
    cos = staticmethod(fz_math.cos)
    tan = staticmethod(fz_math.tan)
    sinh = staticmethod(fz_math.sinh)
    cosh = staticmethod(fz_math.cosh)
    tanh = staticmethod(fz_math.tanh)
    pow = staticmethod(fz_math.pow)


def fsqrt(x):
    if x != x:
        return x
    if x < 0:
        return NAN
    return math.sqrt(x)


# ----------------------------------------------------------------- IR -> Python source

BINOP = {'+': '({a} + {b})', '-': '({a} - {b})', '*': '({a} * {b})', '/': 'fdiv({a}, {b})', '%': 'fmod_({a}, {b})',
         '<': '(1.0 if {a} < {b} else 0.0)', '<=': '(1.0 if {a} <= {b} else 0.0)', '>': '(1.0 if {a} > {b} else 0.0)',
         '>=': '(1.0 if {a} >= {b} else 0.0)', '==': '(1.0 if {a} == {b} else 0.0)', '!=': '(1.0 if {a} != {b} else 0.0)',
         'and': '(1.0 if ({a} != 0.0 and {b} != 0.0) else 0.0)', 'or': '(1.0 if ({a} != 0.0 or {b} != 0.0) else 0.0)'}
CALL1 = {'exp': 'MATH.exp', 'expm1': 'MATH.expm1', 'log': 'MATH.log', 'log10': 'MATH.log10', 'log1p': 'MATH.log1p',
         'sin': 'MATH.sin', 'cos': 'MATH.cos', 'tan': 'MATH.tan', 'asin': 'MATH.asin', 'acos': 'MATH.acos', 'atan': 'MATH.atan',
         'sinh': 'MATH.sinh', 'cosh': 'MATH.cosh', 'tanh': 'MATH.tanh', 'sqrt': 'fsqrt', 'abs': 'abs', 'floor': 'ffloor',
         'ceil': 'fceil', 'int': 'ftrunc', 'sign': 'sign'}


def bufname(n):
    return 'B_' + n.replace('%', '_')


def num(v):
    if isinstance(v, str):
        return {'inf': 'INF', '-inf': '(-INF)', 'nan': 'NAN'}[v]
    return repr(float(v))


def index(ix):
    kind = ix[0]
    if kind == 'var':
        return ix[1]
    if kind == 'const':
        return str(ix[1])
    if kind == 'tab':
        return f'{bufname(ix[1])}[{ix[2]}]'
    if kind == 'expr':
        return f'int({expr(ix[1])})'
    raise ValueError(kind)


def raw_load(e):
    assert e[0] in ('load', 'iload'), e
    if e[1] == 'fz_b':
        return f'fz_b[{index(e[2])}]'
    return f'{bufname(e[1])}[{index(e[2])}]'


def expr(e):
    if not isinstance(e, list):
        return num(e)
    op = e[0]
    if op == 'load':
        return raw_load(e)
    if op == 'iload':
        return f'float({raw_load(e)})'
    if op == 't':
        return 't'
    if op == 'k':
        return 'float(k)'
    if op == 'idx':
        return f'float({e[1]})'
    if op == 'local':
        return e[1]
    if op == 'stress':
        return '0.0'
    if op == 'rand':
        tag, var, normal, tick = e[1], e[2], e[3], e[4]
        seed = 'tick_seed(seed, k)' if tick else 'seed'
        return f'{"randn" if normal else "rand01"}({seed}, {tag}, {var})'
    if op == 'neg':
        return f'(-{expr(e[1])})'
    if op == 'not':
        return f'(1.0 if {expr(e[1])} == 0.0 else 0.0)'
    if op == '**':
        if not isinstance(e[2], list) and not isinstance(e[2], str) and float(e[2]) == 2.0:
            return f'sq({expr(e[1])})'
        return f'MATH.pow({expr(e[1])}, {expr(e[2])})'
    if op in BINOP:
        return BINOP[op].format(a=expr(e[1]), b=expr(e[2]))
    if op == 'call':
        name, args = e[1], e[2:]
        if name == '%since_ge':
            return f'(1.0 if (k - {raw_load(args[0])}) >= int({expr(args[1])}) else 0.0)'
        if name == '%elapsed':
            return f'float(k - {raw_load(args[0])})'
        a = [expr(x) for x in args]
        if name in CALL1:
            return f'{CALL1[name]}({a[0]})'
        if name == 'clip':
            return f'clip({a[0]}, {a[1]}, {a[2]})'
        if name == 'min':
            return f'fmin_({a[0]}, {a[1]})'
        if name == 'max':
            return f'fmax_({a[0]}, {a[1]})'
        if name == 'sigmoid':
            return f'fdiv(1.0, (1.0 + MATH.exp(-{a[0]})))'
        if name == 'exprel':
            return f'exprel({a[0]})'
        if name == 'ifelse':
            return f'({a[1]} if {a[0]} != 0.0 else {a[2]})'
        if name == 'atan2':
            return f'MATH.atan2({a[0]}, {a[1]})'
        if name == 'pow':
            return f'MATH.pow({a[0]}, {a[1]})'
        if name == 'mod':
            return f'fmod_({a[0]}, {a[1]})'
        raise ValueError(f'unknown function {name}')
    raise ValueError(f'unknown expression {e!r}')


STORE_OP = {'+': '{l} + {r}', '-': '{l} - {r}', '*': '{l} * {r}', '/': 'fdiv({l}, {r})'}


def stmt(s, ind, out):
    if 'local' in s:
        out.append(f'{ind}{s["local"]} = {expr(s["e"])}')
        return
    buf, ix = s['store']
    lhs = f'{bufname(buf)}[{index(ix)}]'
    rhs = expr(s['e'])
    if 'op' in s:
        rhs = STORE_OP[s['op']].format(l=lhs, r=rhs)
    if s['type'] == 'u8':
        rhs = f'(1 if ({rhs}) != 0.0 else 0)'
    elif s['type'] in ('i64', 'u64', 'i32'):
        rhs = f'int({rhs})'
    if 'guard' in s:
        out.append(f'{ind}if {expr(s["guard"])} != 0.0:')
        out.append(f'{ind}    {lhs} = {rhs}')
    else:
        out.append(f'{ind}{lhs} = {rhs}')


def block(b, ind, out):
    kind, var, n = b['kind'], b['var'], b['n']
    if kind == 'map':
        out.append(f'{ind}for {var} in range({n}):')
        for xv, xt in b.get('aux', []):
            out.append(f'{ind}    {xv} = {bufname(xt)}[{var}]')
        if 'filter' in b:
            out.append(f'{ind}    if not ({expr(b["filter"])} != 0.0):')
            out.append(f'{ind}        continue')
        if not b['body']:
            out.append(f'{ind}    pass')
        for s in b['body']:
            stmt(s, ind + '    ', out)
    elif kind == 'events':
        ovar, otab = b['other']
        start = bufname(b['start'])
        out.append(f'{ind}for {var} in range({n}):')
        out.append(f'{ind}    if not ({expr(b["cond"])} != 0.0):')
        out.append(f'{ind}        continue')
        if b['list']:
            out.append(f'{ind}    for fz_q in range({start}[{var}], {start}[{var} + 1]):')
            out.append(f'{ind}        s = {bufname(b["list"])}[fz_q]')
        else:
            out.append(f'{ind}    for s in range({start}[{var}], {start}[{var} + 1]):')
        out.append(f'{ind}        {ovar} = {bufname(otab)}[s]')
        for s in b['body']:
            stmt(s, ind + '        ', out)
    elif kind == 'fold':
        acc, op = b['acc'], b['op']
        out.append(f'{ind}{acc} = {"(-INF)" if op == "max" else "INF" if op == "min" else "0.0"}')
        out.append(f'{ind}for {var} in range({n}):')
        out.append(f'{ind}    fz_x = {expr(b["e"])}')
        if op in ('sum', 'mean'):
            out.append(f'{ind}    {acc} += fz_x')
        else:
            out.append(f'{ind}    if fz_x {">" if op == "max" else "<"} {acc}:')
            out.append(f'{ind}        {acc} = fz_x')
        if op == 'mean':
            out.append(f'{ind}{acc} /= {float(n)!r}')
    else:
        raise ValueError(kind)


class Ports:
    """Mirror of runtime/ports_loopback.c."""

    def __init__(self, seed):
        self.seed = seed
        self.count = [0] * 64
        self.sum = 1469598103934665603

    def recv(self, port, dst, n):
        base = (mix64(self.seed ^ mix64((port + 0x51) & M64)) + self.count[port & 63] * 0x9E3779B97F4A7C15) & M64
        self.count[port & 63] += 1
        for i in range(n):
            dst[i] = float(mix64((base + i) & M64) >> 11) * (1.0 / 9007199254740992.0)

    def fold(self, data):
        h = self.sum
        for byte in data:
            h = ((h ^ byte) * 1099511628211) & M64
        self.sum = h

    def send_f64(self, port, src, n):
        self.fold(struct.pack('<i', port))
        self.fold(struct.pack(f'<{n}d', *src[:n]))

    def send_bits(self, port, words, nbits):
        self.fold(struct.pack('<i', port))
        nw = (nbits + 63) // 64
        self.fold(struct.pack(f'<{nw}Q', *words[:nw]))


def read_record(path):
    """fzrec -> {'S': {(tick, sample): [floats]}, 'B': {(tick, sample): [bit strings]}, 'checksum': str or None}"""
    rec = {'S': {}, 'B': {}, 'checksum': None, 'ticks': None, 'seed': None}
    with open(path) as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            if p[0] == 'S':
                rec['S'][(int(p[1]), int(p[2]))] = [float.fromhex(x) for x in p[3:]]
            elif p[0] == 'B':
                rec['B'][(int(p[1]), int(p[2]))] = p[3:]
            elif p[0] == 'checksum':
                rec['checksum'] = p[1]
            elif p[0] == 'ticks':
                rec['ticks'] = int(p[1])
            elif p[0] == 'seed':
                rec['seed'] = int(p[1])
    return rec


def build(ir, portable):
    """Return (namespace, python source) for the model."""
    src = []
    for b in ir['buffers']:
        if 'data' in b:
            src.append(f'{bufname(b["name"])} = {b["data"]!r}')
        elif b['type'] == 'f64':
            src.append(f'{bufname(b["name"])} = [0.0] * {b["len"]}')
        else:
            src.append(f'{bufname(b["name"])} = [0] * {b["len"]}')
    src.append('def fz_init(seed):')
    src.append('    t = 0.0')
    src.append('    k = 0')
    for b in ir['init']:
        block(b, '    ', src)
    for i, st in enumerate(ir['steps']):
        src.append(f'def fz_step{i}(k, t, seed):')
        if not st:
            src.append('    pass')
        for b in st:
            block(b, '    ', src)
    # the tick: record access goes through RT
    src.append('def fz_tick(k, seed, RT):')
    src.append(f'    t = float(k) * {float(ir["dt"])!r}')
    if not ir['tick']:
        src.append('    pass')
    for task in ir['tick']:
        kind = task['task']
        src.append(f'    # {task["label"]}')
        if kind == 'blocks':
            for b in task['blocks']:
                block(b, '    ', src)
        elif kind == 'step':
            src.append(f'    fz_step{task["id"]}(k, t, seed)')
        elif kind == 'submit':
            for b in task['blocks']:
                block(b, '    ', src)
            src.append(f'    RT.submit(k, {task["sample"]}, {bufname(task["slots"])}, {task["nslots"]})')
        elif kind == 'collect':
            w = bufname(task['words'])
            src.append(f'    RT.collect(k, {task["sample"]}, {w}, {task["shots"]}, {task["W"]}, {task["nc"]})')
            for ro in task['readouts']:
                src.append(f'    for i in range({ro["len"]}):')
                src.append(f'        {bufname(ro["dst"])}[i] = 0.0')
            src.append(f'    for fz_s in range({task["shots"]}):')
            src.append(f'        fz_b = [({w}[fz_s * {task["W"]} + (c >> 6)] >> (c & 63)) & 1 for c in range({task["nc"]})]')
            for ro in task['readouts']:
                src.append(f'        for i in range({ro["len"]}):')
                src.append(f'            {bufname(ro["dst"])}[i] += {expr(ro["e"])}')
            for ro in task['readouts']:
                src.append(f'    for i in range({ro["len"]}):')
                src.append(f'        {bufname(ro["dst"])}[i] /= {float(task["shots"])!r}')
        elif kind == 'recv':
            src.append(f'    RT.ports.recv({task["port"]}, {bufname(task["buf"])}, {task["len"]})')
        elif kind == 'send':
            if task['bits']:
                pw, nw = bufname(task['words']), (task['len'] + 63) // 64
                src.append(f'    for j in range({nw}):')
                src.append(f'        {pw}[j] = 0')
                src.append(f'    for i in range({task["len"]}):')
                src.append(f'        {pw}[i >> 6] |= (1 if {bufname(task["buf"])}[i] != 0.0 else 0) << (i & 63)')
                src.append(f'    RT.ports.send_bits({task["port"]}, {pw}, {task["len"]})')
            else:
                src.append(f'    RT.ports.send_f64({task["port"]}, {bufname(task["buf"])}, {task["len"]})')
        else:
            raise ValueError(kind)
    mathlib = PortableMath if portable else LibmMath

    def randn(seed, tag, idx):
        u1 = (float(rand_bits(seed, tag, idx) >> 11) + 0.5) * (1.0 / 9007199254740992.0)
        u2 = float(rand_bits(seed ^ 0x6e6f726d616c3231, tag, idx) >> 11) * (1.0 / 9007199254740992.0)
        return math.sqrt(-2.0 * mathlib.log(u1)) * mathlib.cos(float.fromhex('0x1.921fb54442d18p+2') * u2)

    def exprel(x):
        return 1.0 if abs(x) < 1e-16 else mathlib.expm1(x) / x

    ns = {'INF': INF, 'NAN': NAN, 'MATH': mathlib, 'fdiv': fdiv, 'fmod_': fmod_, 'fmin_': fmin_, 'fmax_': fmax_, 'clip': clip,
          'sign': sign, 'ffloor': ffloor, 'fceil': fceil, 'ftrunc': ftrunc, 'fsqrt': fsqrt, 'sq': lambda x: x * x,
          'rand01': rand01, 'randn': randn, 'tick_seed': tick_seed, 'exprel': exprel}
    code = '\n'.join(src) + '\n'
    exec(compile(code, '<fzir>', 'exec'), ns)
    return ns, code


class Runtime:
    def __init__(self, rec, seed):
        self.rec = rec
        self.ports = Ports(seed)
        self.slot_checks = 0
        self.slot_mismatch = 0
        self.first_mismatch = None

    def submit(self, k, sample, buf, nslots):
        want = self.rec['S'].get((k, sample))
        if want is None:
            return
        self.slot_checks += 1
        got = buf[:nslots]
        if [x.hex() for x in got] != [x.hex() for x in want[:nslots]]:
            self.slot_mismatch += 1
            if self.first_mismatch is None:
                j = next(i for i in range(nslots) if got[i].hex() != want[i].hex())
                self.first_mismatch = f'tick {k} sample {sample} slot {j}: IR {got[j].hex()} vs program {want[j].hex()}'

    def collect(self, k, sample, words, shots, W, nc):
        shots_rec = self.rec['B'].get((k, sample))
        if shots_rec is None:
            raise SystemExit(f'fzir_run: the record has no shots for tick {k}, sample {sample}')
        if len(shots_rec) != shots:
            raise SystemExit(f'fzir_run: tick {k}, sample {sample}: the record has {len(shots_rec)} shots, the model takes {shots}')
        for i in range(shots * W):
            words[i] = 0
        for s, bits in enumerate(shots_rec):
            if len(bits) != nc:
                raise SystemExit(f'fzir_run: tick {k}, sample {sample}: a shot has {len(bits)} bits, the circuit has {nc}')
            v = int(bits, 2)
            for w in range(W):
                words[s * W + w] = (v >> (64 * w)) & M64


def checksum(ir, ns):
    h = 1469598103934665603
    types = {b['name']: b['type'] for b in ir['buffers']}
    for name in ir['checksum']:
        buf = ns[bufname(name)]
        data = struct.pack(f'<{len(buf)}d', *buf) if types[name] == 'f64' else bytes(buf) if types[name] == 'u8' else struct.pack(f'<{len(buf)}q', *buf)
        for byte in data:
            h = ((h ^ byte) * 1099511628211) & M64
    return h


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('ir', help="JSON written by 'fusec ir --json'")
    ap.add_argument('--record', required=True, help='fzrec file written by the compiled program (--record)')
    ap.add_argument('--ticks', type=int, help='default: the number of ticks in the record')
    ap.add_argument('--seed', type=int, help='default: the seed in the record')
    ap.add_argument('--math', choices=['libm', 'portable'], default='libm')
    ap.add_argument('--dump-source', help='write the generated Python source to this file')
    ap.add_argument('--trace', help='write the recorded vectors as CSV, like the compiled program does')
    a = ap.parse_args()

    ir = json.load(open(a.ir))
    if ir.get('fzir') != 1:
        raise SystemExit('fzir_run: this executor reads fzir version 1')
    rec = read_record(a.record)
    ticks = a.ticks if a.ticks is not None else rec['ticks']
    seed = a.seed if a.seed is not None else (rec['seed'] if rec['seed'] is not None else 1)
    if ticks is None:
        raise SystemExit('fzir_run: give --ticks (the record does not say)')
    ns, code = build(ir, a.math == 'portable')
    if a.dump_source:
        open(a.dump_source, 'w').write(code)
    rt = Runtime(rec, seed)
    ns['fz_init'](seed)
    trace = None
    if a.trace:
        trace = open(a.trace, 'w')
        cols = [f'{r["source"]}[{i}]' for r in ir['record'] for i in range(r['len'])]
        trace.write(','.join(['tick'] + cols) + '\n')
    tick = ns['fz_tick']
    for k in range(ticks):
        tick(k, seed, rt)
        if trace:
            vals = [repr(float(v)) for r in ir['record'] for v in ns[bufname(r['buf'])][:r['len']]]
            trace.write(','.join([str(k)] + vals) + '\n')
    if trace:
        trace.close()
    cs = checksum(ir, ns)
    print(f'model            {ir["model"]} (fzir {ir["fzir"]}, {ir["generator"]})')
    print(f'executor         tools/fzir_run.py, math: {ns["MATH"].name}')
    print(f'ticks            {ticks} (seed {seed})')
    print(f'slot check       {rt.slot_checks} submit(s) compared with the record, {rt.slot_mismatch} differ')
    if rt.first_mismatch:
        print(f'                 first difference: {rt.first_mismatch}')
    print(f'state checksum   {cs:016x}')
    if ir['nport'] > 0:
        print(f'ports checksum   {rt.ports.sum:016x}')
    ok = rt.slot_mismatch == 0
    if rec['checksum'] is not None and (a.ticks is None or a.ticks == rec['ticks']):
        same = rec['checksum'] == f'{cs:016x}'
        print(f'verdict          the IR executor and the compiled program {"agree" if same and ok else "DISAGREE"} '
              f'(program checksum {rec["checksum"]})')
        ok = ok and same
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
