#!/usr/bin/env python3
"""fusec on native Windows, compared with the same commands on Linux.

    python3 tests/windows/windows_check.py linux REF          on Linux, in a tree where ./fusec is built (make)
    python  tests/windows/windows_check.py windows REF WORK   on Windows; normally started by tests/windows/run_windows.ps1

The Linux half runs, in this tree, every command that is compared below and keeps the results in the directory REF:
  - fusec scan on each Python file of tests/scan, tools, bench, bridges, tests and tests/crosscheck, four ways
    (default language, --lang ja, --json, --json --lang ja), and on the directories tests, tools, bench and bridges
    (directory walk, twice); --version, --help, scan --help, scan --rules in both languages, a missing file;
  - check, emit, emit --lib, emit --lib --math portable, ir, ir --json, export --format qasm3,
    export --format cudaq and probs on every model of examples, tests and tests/crosscheck (probs with as many
    input values 0.1, 0.2, ... as the first circuit takes);
  - for the eight models whose reference checksums are listed in tests/run_tests.sh (GOLD): the C of
    'emit --lib --math portable'; a 400-tick record of the stand-alone program built with --math portable (its
    checksum must be the reference value); the checksum of the same model built on Linux with --lib --math portable
    and driven with that record by tests/host_check.py;
  - for closed_loop and vqe_spsa: the wasm32 module (fusec build --target wasm32) and its checksum when driven on
    Linux the same way (needs clang and wasm-ld, and the Python package wasmtime).
The variables FUSEC_LANG, LC_ALL, LC_MESSAGES and LANG are removed for every run on both sides, so the default
language is English. Every path is given relative to the tree root, with '/'.

The Windows half reads REF and the build results that run_windows.ps1 left in WORK, and
  - requires the input files (models, Python files, runtime, tools, the compiler sources src/*.c and src/*.h, and
    the Makefile) to be byte for byte those the Linux half read (their SHA-256 values are in REF/manifest.json),
    so that a reference made in another tree is detected. run_windows.ps1 does not copy the Makefile into the tree
    it checks; where the tree has no Makefile, it is reported as skipped, not compared;
  - runs the same commands with the fusec.exe that run_windows.ps1 built with cl and compares exit status, stdout
    and stderr byte for byte after turning CRLF into LF (nothing else is normalised). That fusec.exe is partial:
    src/circ.c cannot be compiled by cl, so tests/windows/compat/circ_unavailable.c stands in for it. A model with
    a circuit must be refused with the message of that file; every other run must be identical. A run that crashes
    on both sides is reported as a note (a fault of fusec, not of this build). The C that emit --lib writes with -o
    must equal, after the same change of line ends, what it writes on Linux to standard output;
  - drives each DLL that run_windows.ps1 built with cl from the C above with tests/host_check.py and the Linux
    record: the final state checksum must equal the reference value, the Linux program and the Linux library;
  - runs the wasm32 modules with wasmtime the same way (skipped if wasmtime is not installed): the checksum must
    equal that of the Linux program and of the Linux run;
  - notes, without judging them, what 'fusec build' does there (it hands a gcc-style command line to the command
    interpreter) and the first errors of cl on the stand-alone program (runtime/fz_main.inc), which is Linux only.

Needs: Python 3 with ctypes; the package wasmtime for the wasm32 part. On Linux also a C compiler, and clang with
wasm-ld for the wasm32 modules. Exit status 0 when nothing differs.
"""
import glob
import hashlib
import json
import os
import platform
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
LANG_VARS = ('FUSEC_LANG', 'LC_ALL', 'LC_MESSAGES', 'LANG')
SCAN_GLOBS = ['tests/scan/*.py', 'tools/*.py', 'bench/*.py', 'bridges/*.py', 'tests/*.py', 'tests/crosscheck/*.py']
SCAN_MODES = [('default', []), ('ja', ['--lang', 'ja']), ('json', ['--json']), ('json_ja', ['--json', '--lang', 'ja'])]
SCAN_DIRS = ['tests', 'tools', 'bench', 'bridges']
MISC = [['--version'], ['--help'], ['scan', '--help'], ['scan', '--rules'], ['scan', '--rules', '--lang', 'ja'],
        ['scan', 'tests/no_such_file.py']]
MODEL_GLOBS = ['examples/*.fz', 'tests/*.fz', 'tests/crosscheck/*.fz']
MODEL_CMDS = [('check', ['check'], []), ('emit', ['emit'], []), ('emit_lib', ['emit'], ['--lib']),
              ('emit_lib_portable', ['emit'], ['--lib', '--math', 'portable']), ('ir', ['ir'], []),
              ('ir_json', ['ir'], ['--json']), ('export_qasm3', ['export'], ['--format', 'qasm3']),
              ('export_cudaq', ['export'], ['--format', 'cudaq']), ('probs', ['probs'], [])]
WASM_MODELS = ['closed_loop', 'vqe_spsa']
TICKS = 400
UNAVAILABLE = b'circuits are not available in this build'
EXTRA_INPUTS = ['runtime/*.h', 'runtime/*.inc', 'runtime/*.c', 'tests/host_check.py', 'tools/*.py', 'tests/run_tests.sh',
                'src/*.c', 'src/*.h', 'Makefile']
NOT_COPIED = ['Makefile']  # an input that run_windows.ps1 does not copy (it copies src, runtime, examples, tests, tools, bench, bridges)
CRLF, LF = b'\r\n', b'\n'


def rel(path):
    return os.path.relpath(path, ROOT).replace(os.sep, '/')


def expand(patterns):
    seen = []
    for pat in patterns:
        for p in sorted(glob.glob(os.path.join(ROOT, pat), recursive=True)):
            if os.path.isfile(p) and '__pycache__' not in p and rel(p) not in seen:
                seen.append(rel(p))
    return seen


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def text(data):
    """Decode a program's output; messages of the Windows command interpreter come in the console code page."""
    try:
        return data.decode('utf-8')
    except UnicodeDecodeError:
        return data.decode('oem' if os.name == 'nt' else 'latin-1', 'replace')


def clean_env():
    env = {k: v for k, v in os.environ.items() if k not in LANG_VARS}
    env['FUSEC_HOME'] = ROOT
    env['PYTHONDONTWRITEBYTECODE'] = '1'  # tests/host_check.py imports tools/: write nothing into the tree
    return env


def run(argv, timeout=900):
    p = subprocess.run(argv, cwd=ROOT, env=clean_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def gold():
    with open(os.path.join(ROOT, 'tests', 'run_tests.sh'), encoding='utf-8') as f:
        m = re.search(r'^GOLD="([^"]*)"', f.read(), re.M)
    return dict(item.split(':') for item in m.group(1).split())


def model_text(model):
    with open(os.path.join(ROOT, model), encoding='utf-8') as f:
        return f.read()


def host_check(lib, record, feed):
    """tests/host_check.py on a library or wasm32 module: (exit status, checksum, last line)."""
    code, out, err = run([sys.executable, 'tests/host_check.py', lib, record] + (['--feed', feed] if feed else []))
    lines = text(out + err).strip().splitlines()
    m = re.search(r'checksum ([0-9a-f]{16}) \(', lines[-1] if lines else '')
    return code, m.group(1) if m else None, lines[-1] if lines else ''


# ---------------------------------------------------------------- Linux half

def linux(ref):
    fusec = os.path.join(ROOT, 'fusec')
    if not os.access(fusec, os.X_OK):
        sys.exit('windows_check: build the compiler first (make)')
    ref = os.path.abspath(ref)
    for d in ('out', 'lib', 'wasm'):
        os.makedirs(os.path.join(ref, d), exist_ok=True)
    cc = os.environ.get('CC') or 'cc'
    man = {'info': {'platform': platform.platform(), 'python': sys.version.split()[0], 'fusec': text(run([fusec, '--version'])[1]).strip(),
                    'cc': text(run([cc, '--version'])[1]).splitlines()[0]},
           'inputs': {}, 'runs': [], 'lib': {}, 'wasm': {}}
    scan_files, models = expand(SCAN_GLOBS), expand(MODEL_GLOBS)
    walked = expand([f'{d}/**/*.py' for d in SCAN_DIRS])  # what the directory walk reads
    for r in scan_files + walked + models + expand(EXTRA_INPUTS):
        man['inputs'][r] = sha256(os.path.join(ROOT, r))

    def keep(rid, args, **extra):
        code, out, err = run([fusec] + args)
        for kind, data in (('out', out), ('err', err)):
            with open(os.path.join(ref, 'out', f'{rid}.{kind}'), 'wb') as f:
                f.write(data)
        man['runs'].append(dict(id=rid, args=args, code=code, **extra))

    for i, args in enumerate(MISC):
        keep(f'misc{i}', args, group='misc')
    for i, path in enumerate(scan_files):
        for mode, opts in SCAN_MODES:
            keep(f'scan{i:03d}_{mode}', ['scan'] + opts + [path], group='scan', input=path)
    keep('scan_dirs', ['scan'] + SCAN_DIRS, group='scan_dirs')
    keep('scan_dirs_json_ja', ['scan', '--json', '--lang', 'ja'] + SCAN_DIRS, group='scan_dirs')
    for i, model in enumerate(models):
        circuit = re.search(r'^\s*circuit\s+\w+', model_text(model), re.M) is not None
        for label, head, opts in MODEL_CMDS:
            args = head + [model] + opts
            if label == 'probs' and circuit:
                m = re.search(rb'takes (\d+) input value', run([fusec] + args)[2])
                if m:
                    args += ['--inputs', ','.join(f'{0.1 * (j + 1):.1f}' for j in range(int(m.group(1))))]
            keep(f'model{i:02d}_{label}', args, group='model', label=label, input=model, circuit=circuit)

    for name, want in gold().items():
        model = f'examples/{name}.fz'
        base = os.path.join(ref, 'lib', name)
        ports = re.findall(r'^\s*port\s+in\s+(\w+)', model_text(model), re.M)
        e = man['lib'][name] = {'gold': want, 'feed': ports[0] if len(ports) == 1 else None, 'input_ports': ports}
        run([fusec, 'emit', model, '--lib', '--math', 'portable', '-o', base + '.c'])
        if run([fusec, 'build', model, '--math', 'portable', '-o', base + '_prog'])[0] == 0:
            out = run([base + '_prog', '--ticks', str(TICKS), '--record', base + '.fzrec'])[1]
            m = re.search(r'^state checksum +([0-9a-f]{16})', text(out), re.M)
            e['program'] = m.group(1) if m else None
        if run([fusec, 'build', model, '--lib', '--math', 'portable', '-o', base + '.so'])[0] == 0 and os.path.exists(base + '.fzrec'):
            e['so_code'], e['so'], e['so_line'] = host_check(base + '.so', base + '.fzrec', e['feed'])
        print(f'  {name}: reference {want}, program {e.get("program")}, library {e.get("so")}', flush=True)
    try:
        import wasmtime  # noqa: F401
        have_wasmtime = True
    except ImportError:
        have_wasmtime = False
    for name in WASM_MODELS:
        e = man['wasm'][name] = {}
        mod = os.path.join(ref, 'wasm', name + '.wasm')
        code, _, err = run([fusec, 'build', f'examples/{name}.fz', '--target', 'wasm32', '-o', mod])
        if code != 0:
            e['error'] = (text(err).strip().splitlines() or ['?'])[-1]
            print(f'  {name}.wasm: not built ({e["error"]})')
            continue
        e['module'] = f'wasm/{name}.wasm'
        if have_wasmtime:
            e['code'], e['linux'], e['line'] = host_check(mod, os.path.join(ref, 'lib', name + '.fzrec'), man['lib'][name]['feed'])
        print(f'  {name}.wasm: checksum on Linux {e.get("linux", "not run (no wasmtime)")}')
    with open(os.path.join(ref, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(man, f, indent=1)
    print(f'windows_check linux: {len(scan_files)} Python files, {len(models)} models, {len(man["runs"])} runs kept in {ref}: OK')


# ---------------------------------------------------------------- Windows half

def crashed(code):
    """Killed by a signal (Linux: negative status) or by an exception (Windows: NTSTATUS 0xC0000000 and above)."""
    return code < 0 or code >= 0xC0000000


def first_difference(a, b):
    la, lb = a.split(LF), b.split(LF)
    for i in range(max(len(la), len(lb))):
        x = la[i] if i < len(la) else b'<end>'
        y = lb[i] if i < len(lb) else b'<end>'
        if x != y:
            return f'line {i + 1}: {x[:100]!r} here, {y[:100]!r} on Linux'
    return 'no line differs'


def windows(ref, work):
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='backslashreplace')
    count = {'ok': 0, 'FAIL': 0, 'skip': 0}

    def say(kind, msg):
        count[kind] = count.get(kind, 0) + 1
        print(f'  {kind:<5} {msg}', flush=True)

    ref, work = os.path.abspath(ref), os.path.abspath(work)
    with open(os.path.join(ref, 'manifest.json'), encoding='utf-8') as f:
        man = json.load(f)
    builds = {}
    if os.path.exists(os.path.join(work, 'builds.json')):
        with open(os.path.join(work, 'builds.json'), encoding='utf-8-sig') as f:
            builds = json.load(f)
    print(f'Linux half: {man["info"]["fusec"]}; {man["info"]["platform"]}; {man["info"]["cc"]}')
    print(f'this half:  {platform.platform()}; Python {sys.version.split()[0]}; {builds.get("cl", "cl version unknown")}')

    print('1. the unchanged src/*.c, each compiled with cl /std:c11 /O2 /W4 /c')
    for name, st in sorted(builds.get('unchanged', {}).items()):
        print(f'  note  src/{name}.c: ' + (f'compiles ({st.get("warnings") or "no warnings"})' if st.get('code') == 0
                                           else f'does not compile (cl status {st.get("code")}): {st.get("first")}'))

    print('2. fusec.exe built with cl from src/ without circ.c')
    absent = [r for r in NOT_COPIED if r in man['inputs'] and not os.path.isfile(os.path.join(ROOT, r))]
    differ = [r for r, h in man['inputs'].items() if r not in absent and
              (not os.path.isfile(os.path.join(ROOT, r)) or sha256(os.path.join(ROOT, r)) != h)]
    checked = len(man['inputs']) - len(absent)
    if differ:
        say('FAIL', f'{len(differ)} of {checked} input files differ from those the Linux half read: {" ".join(differ[:6])}')
    else:
        say('ok', f'the {checked} input files (models, Python files, runtime, tools, compiler sources) are those the Linux half read')
    for r in absent:
        say('skip', f'{r}: not in this tree (run_windows.ps1 does not copy it), so not compared with the one the Linux half read')
    fusec = os.path.join(work, 'bin', 'fusec.exe')
    part = builds.get('partial', {})
    if not os.path.isfile(fusec):
        say('FAIL', f'fusec.exe was not built (cl status {part.get("code")}): {part.get("first")}')
    else:
        say('ok', f'fusec.exe built (cl status {part.get("code")}; warnings: {part.get("warnings") or "none"})')
        os.makedirs(os.path.join(work, 'build_probe'), exist_ok=True)
        groups = {}
        for r in man['runs']:
            code, out, err = run([fusec] + r['args'])
            g = groups.setdefault(r['group'], {'same': 0, 'crlf': 0, 'refused': 0, 'bad': [], 'crash': []})
            raw = out + err
            out, err = out.replace(CRLF, LF), err.replace(CRLF, LF)
            with open(os.path.join(ref, 'out', r['id'] + '.out'), 'rb') as f:
                lout = f.read()
            with open(os.path.join(ref, 'out', r['id'] + '.err'), 'rb') as f:
                lerr = f.read()
            if crashed(code) and crashed(r['code']):
                g['crash'].append(f'{" ".join(r["args"])} (exit {r["code"]} on Linux, {code:#x} here)')
            elif r.get('circuit'):
                if code == 1 and UNAVAILABLE in err and not out:
                    g['refused'] += 1
                else:
                    g['bad'].append(f'{" ".join(r["args"])}: a model with a circuit was not refused (exit {code})')
            elif code == r['code'] and out == lout and err == lerr:
                g['same'] += 1
                g['crlf'] += raw != out + err
            else:
                what = (f'exit {code}, {r["code"]} on Linux' if code != r['code'] else
                        'stdout ' + first_difference(out, lout) if out != lout else 'stderr ' + first_difference(err, lerr))
                g['bad'].append(f'{" ".join(r["args"])}: {what}')
            if r['group'] == 'model' and r.get('label') == 'emit_lib_portable' and not r.get('circuit') and r['code'] == 0:
                g = groups.setdefault('emit_file', {'same': 0, 'crlf': 0, 'refused': 0, 'bad': [], 'crash': []})
                path = os.path.join(work, 'build_probe', os.path.basename(r['input']) + '.c')
                code = run([fusec] + r['args'] + ['-o', path])[0]
                data = b''
                if os.path.isfile(path):
                    with open(path, 'rb') as f:
                        data = f.read()
                if code == 0 and data.replace(CRLF, LF) == lout:
                    g['same'] += 1
                    g['crlf'] += data != lout
                else:
                    g['bad'].append(f'{" ".join(r["args"])} -o FILE: exit {code}, file ' + first_difference(data.replace(CRLF, LF), lout))
        files = len({r['input'] for r in man['runs'] if r['group'] == 'scan'})
        models = {r['input']: r['circuit'] for r in man['runs'] if r['group'] == 'model'}
        labels = {'misc': 'version, help, scan rules, a missing file',
                  'scan': f'scan of {files} Python files, each four ways',
                  'scan_dirs': 'scan of the directories ' + ', '.join(SCAN_DIRS),
                  'model': f'{len(MODEL_CMDS)} compiler commands on {len(models)} models ({sum(not c for c in models.values())} without a circuit)',
                  'emit_file': 'emit --lib --math portable -o FILE on the models without a circuit'}
        for name, g in groups.items():
            msg = f'{labels.get(name, name)}: {g["same"]} runs identical to Linux'
            if g['crlf']:
                msg += f' ({g["crlf"]} of them after turning CRLF into LF)'
            if g['refused']:
                msg += f', {g["refused"]} runs on models with a circuit refused as expected'
            say('FAIL' if g['bad'] else 'ok', msg + (f'; {len(g["bad"])} differ:' if g['bad'] else ''))
            for b in g['bad'][:12]:
                print(f'          {b}')
            for c in g['crash']:
                print(f'  note  fusec crashes on Linux and here alike (a fault of fusec, not of this build): {c}')
        code, out, err = run([fusec, 'build', 'tests/fan_eq.fz', '-o', os.path.join(work, 'build_probe', 'fan_eq')])
        lines = [x.strip() for x in text(out + err).replace('\r', '').splitlines() if x.strip()]
        print(f'  note  fusec build with the default compiler exits with {code}: ' + ' | '.join(x[:160] for x in lines[-3:]))
        bcl = builds.get('build_cl')
        if bcl:
            print(f'  note  fusec build --cc cl (in the compiler environment) exits with {bcl.get("code")}: '
                  + ' | '.join(x[:160] for x in bcl.get('lines', [])))

    print('3. library form compiled with cl into DLLs, driven from Python with the Linux record')
    for name, e in man['lib'].items():
        dll = os.path.join(work, 'dll', name + '.dll')
        b = builds.get('dll', {}).get(name, {})
        if not os.path.isfile(dll):
            say('FAIL', f'{name}: the DLL was not built (cl status {b.get("code")}): {b.get("first")}')
            continue
        code, got, last = host_check(dll, os.path.join(ref, 'lib', name + '.fzrec'), e['feed'])
        same = code == 0 and got is not None and got == e['gold'] == e.get('program') == e.get('so')
        say('ok' if same else 'FAIL', f'{name}: {got}; reference {e["gold"]}, Linux program {e.get("program")}, Linux library {e.get("so")}'
            + f' (cl warnings: {b.get("warnings") or "none"})' + ('' if code == 0 else f' ({last})'))

    print('4. wasm32 modules built on Linux, run with wasmtime here')
    try:
        import wasmtime  # noqa: F401
        have_wasmtime = True
    except ImportError:
        have_wasmtime = False
    for name, e in man['wasm'].items():
        if 'module' not in e:
            say('skip', f'{name}: no module in the Linux results ({e.get("error")})')
        elif not have_wasmtime:
            say('skip', f'{name}: the Python package wasmtime is not installed')
        else:
            code, got, last = host_check(os.path.join(ref, e['module']), os.path.join(ref, 'lib', name + '.fzrec'), man['lib'][name]['feed'])
            want = man['lib'][name].get('program')
            same = code == 0 and got is not None and got == want and e.get('linux') in (None, got)
            say('ok' if same else 'FAIL', f'{name}.wasm: {got}; Linux program {want}, Linux wasmtime {e.get("linux", "not run")}'
                + ('' if code == 0 else f' ({last})'))

    prog = builds.get('program')
    if prog:
        print('5. the stand-alone program (runtime/fz_main.inc) with cl, not expected to build')
        print(f'  note  {prog.get("model")}: ' + ('compiles' if prog.get('code') == 0 else
                                               f'does not compile (cl status {prog.get("code")}): ' + ' | '.join(prog.get('errors', []))))

    print(f'windows check: {count["ok"]} passed, {count["FAIL"]} failed, {count["skip"]} skipped' + (': OK' if count['FAIL'] == 0 else ': FAILED'))
    return 0 if count['FAIL'] == 0 else 1


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'linux':
        linux(sys.argv[2])
    elif len(sys.argv) == 4 and sys.argv[1] == 'windows':
        sys.exit(windows(sys.argv[2], sys.argv[3]))
    else:
        sys.exit(__doc__.split('\n\n')[1])
