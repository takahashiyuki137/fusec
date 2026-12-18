#!/usr/bin/env python3
"""Fan-out port with GPU readers: the tick loop must not notice them, and they must get whole values.

What it checks. Builds a fan-out model (default tests/gpu/fanout_gpu.fz; --model fan uses
tests/fan.fz) with --ports fanout and, when the model has no input port, also with the loopback
transport. Then it runs the fan-out program for --ticks ticks (default 300,000) once for every
entry of --readers (default 0,1,3), each time with that many GPU readers
(tests/gpu/fanout_gpu_reader.py) started and initialised before the program, and checks:
  1. the program's state checksum and ports checksum are the same in every run and equal to
     those of the loopback transport (the same bytes were sent); every run sends one value per
     output port and tick, and finishes under --guard (no system call in the loop)
  2. every reader exits with status 0: it took copies while the program ran, none of them
     inconsistent (torn payload, tick counter that does not belong to the payload, GPU result
     that differs from the exact value), and the tick counter it saw advanced, never went back
  3. the port file the program leaves is identical byte for byte in every run (the readers
     changed nothing in it; the checksums alone could not show that for output ports)
  4. nothing is left behind: while the readers are still alive the only file under /dev/shm
     they have open or mapped is the port file; after each run no reader process is left and
     the port file is the only new entry in /dev/shm; removing it leaves /dev/shm as before
With three readers they take three paths: Fanout.read of tools/fz_fanout.py and the newest
value; numpy and the next value published; Fanout.read and the next value (--copy and --take
force one path for all). --disturb adds a run with three readers in which, once the loop
runs, reader 0 is stopped (SIGSTOP, resumed after the program ended) and reader 1 is killed
(SIGKILL): the program must still finish with the same checksums and the same file, and the
stopped reader must still pass its checks.

Functional only: the times the programs print are not checked (tests/gpu/fanout_gpu_timing.py
measures them, on a quiet machine).

Needs: Linux with /dev/shm and a C compiler; for the readers numpy, cupy and a GPU in the
interpreter given by --python (default: the one running this script).
Usage: python3 tests/gpu/fanout_gpu_check.py [--ticks N] [--readers 0,1,3] [--model gpu|fan]
       [--disturb] [--writer-cpu C] [--reader-cpus LIST] [--rt PRIO] [--period-us P] [--no-guard]
       [--python PY] [--workdir DIR] [--keep] [--json OUT]
Exit status: 0 every check passed; 1 a check failed; 2 cannot run here.
"""
import argparse, json, os, re, shutil, signal, struct, subprocess, sys, tempfile, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
sys.dont_write_bytecode = True  # leave nothing in the tree
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from fz_fanout import Fanout  # noqa: E402

READER = os.path.join(HERE, 'fanout_gpu_reader.py')
READY = 'fanout gpu reader: ready'
SHM = '/dev/shm'
WARMUP = 16  # warm-up ticks of the run harness (runtime/fz_main.inc)
MODELS = {  # name: model file, port the readers read, payload pattern of that port
    'gpu': (os.path.join(HERE, 'fanout_gpu.fz'), 'ramp', 'ramp'),
    'fan': (os.path.join(ROOT, 'tests', 'fan.fz'), 'data', 'equal'),
}
PATHS = (('tool', 'latest'), ('numpy', 'next'), ('tool', 'next'))


def parse_cpus(text):
    """'0-3,6' -> [0, 1, 2, 3, 6]"""
    cpus = []
    for part in text.split(','):
        part = part.strip()
        if '-' in part:
            a, b = part.split('-')
            cpus += range(int(a), int(b) + 1)
        elif part:
            cpus.append(int(part))
    return cpus


def add_run_options(ap, ticks, readers):
    """Options shared with fanout_gpu_timing.py."""
    ap.add_argument('--ticks', type=int, default=ticks, help=f'ticks per run (default {ticks})')
    ap.add_argument('--readers', default=readers, help=f'reader counts, one run each (default {readers})')
    ap.add_argument('--model', choices=sorted(MODELS), default='gpu', help='gpu: tests/gpu/fanout_gpu.fz, fan: tests/fan.fz')
    ap.add_argument('--writer-cpu', type=int, help='pin the program to this CPU (its --cpu)')
    ap.add_argument('--allow-isolated-cpu', action='store_true',
                    help='allow --writer-cpu outside the CPUs this process may use (an isolated CPU)')
    ap.add_argument('--rt', type=int, help='SCHED_FIFO priority for the program (its --rt; needs privilege)')
    ap.add_argument('--reader-cpus', help='pin reader j to the j-th CPU of this list, e.g. 0-7 (default: not pinned)')
    ap.add_argument('--period-us', type=float, help='start one tick every P microseconds (the program\'s --period-us)')
    ap.add_argument('--no-guard', action='store_true', help='run the program without --guard')
    ap.add_argument('--copy', choices=('tool', 'numpy'), help='one copy path for all readers (default: mixed)')
    ap.add_argument('--take', choices=('latest', 'next'), help='one take mode for all readers (default: mixed)')
    ap.add_argument('--idle', type=float, default=2.0, help='readers stop when the counter has not moved for this long (s)')
    ap.add_argument('--python', default=sys.executable, help='interpreter for the readers (needs numpy and cupy)')
    ap.add_argument('--fusec', default=os.path.join(ROOT, 'fusec'))
    ap.add_argument('--cc', help='C compiler for the program (fusec --cc)')
    ap.add_argument('--shm', help=f'port file (default {SHM}/fz_fanout_gpu_<pid>)')
    ap.add_argument('--workdir', help='build and work here and keep it (default: a temporary directory, removed)')
    ap.add_argument('--keep', action='store_true', help='keep the temporary directory')
    ap.add_argument('--json', help='write every run\'s results here')


class Setup:
    """Checked options, the work directory and the built programs."""

    def __init__(self, args, tag):
        self.args = args
        self.counts = [int(x) for x in args.readers.split(',') if x.strip()]
        self.model, self.port, self.pattern = MODELS[args.model]
        self.reader_cpus = parse_cpus(args.reader_cpus) if args.reader_cpus else []
        self.shm = args.shm or f'{SHM}/fz_{tag}_{os.getpid()}'
        self.tmp = args.workdir is None
        self.work = args.workdir or tempfile.mkdtemp(prefix=f'fz_{tag}_')
        os.makedirs(self.work, exist_ok=True)
        self.env = dict(os.environ, FUSEC_HOME=ROOT, CUPY_CACHE_DIR=os.path.join(self.work, 'cupy_cache'))

    def problems(self):
        out = []
        have = os.sched_getaffinity(0)
        if not os.path.isdir(SHM) or not os.access(SHM, os.W_OK):
            out.append(f'{SHM} is not a writable directory')
        if not os.access(self.args.fusec, os.X_OK):
            out.append(f'{self.args.fusec} is not built (make)')
        if self.args.writer_cpu is not None and self.args.writer_cpu not in have and not self.args.allow_isolated_cpu:
            out.append(f'--writer-cpu {self.args.writer_cpu} is outside the CPUs this process may use '
                       f'({",".join(map(str, sorted(have)))}); add --allow-isolated-cpu if that is intended')
        if any(c not in have for c in self.reader_cpus):
            out.append(f'--reader-cpus {self.args.reader_cpus} is not within the CPUs this process may use')
        if self.args.writer_cpu is not None and self.args.writer_cpu in self.reader_cpus:
            out.append('the writer CPU is also in --reader-cpus')
        if any(c > 0 for c in self.counts):
            probe = subprocess.run([self.args.python, '-c', 'import numpy, cupy; print(cupy.cuda.runtime.getDeviceCount())'],
                                   capture_output=True, text=True, env=self.env)
            if probe.returncode or not probe.stdout.strip().isdigit() or int(probe.stdout) < 1:
                tail = (probe.stdout + probe.stderr).strip().splitlines()
                out.append(f'the readers need numpy, cupy and a GPU in {self.args.python}: {tail[-1] if tail else "no GPU"}')
        return out

    def build(self):
        """Returns (fan-out program, loopback program or None, output ports)."""
        progs = {}
        for ports in ('fanout', 'loopback'):
            out = os.path.join(self.work, f'{os.path.basename(self.model)[:-3]}_{ports}')
            cmd = [self.args.fusec, 'build', self.model, '-o', out, '--ports', ports, '--cflags', '-O2 -Wall -Wextra -Werror']
            if self.args.cc:
                cmd += ['--cc', self.args.cc]
            r = subprocess.run(cmd, capture_output=True, text=True, env=self.env)
            if r.returncode:
                raise RuntimeError(f'build {ports}: {(r.stdout + r.stderr).strip()[-400:]}')
            progs[ports] = out
        desc = subprocess.run([progs['fanout'], '--describe'], capture_output=True, text=True).stdout
        ports = re.findall(r'^port \d+ name (\S+) direction (\S+) format (\S+) n (\d+)', desc, re.M)
        outs = [p for p in ports if p[1] == 'out']
        loop = progs['loopback'] if len(outs) == len(ports) else None  # with an input port the transports differ
        return progs['fanout'], loop, len(outs)

    def cleanup(self):
        if self.tmp and not self.args.keep:
            shutil.rmtree(self.work, ignore_errors=True)


def report(text):
    """The program's run report as {key: value}."""
    rep = {}
    for line in text.splitlines():
        if line[:1].isalpha() and len(line) > 17:
            rep[line[:17].strip()] = line[17:].strip()
    return rep


def tick_times(rep):
    m = re.findall(r'(min|p50|p99\.9|p99|max|mean) ([0-9.]+)', rep.get('tick time [us]', ''))
    return {k: float(v) for k, v in m}


class Reader:
    def __init__(self, cmd, env):
        self.cmd = cmd
        self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        self.lines = []
        self.ready = threading.Event()
        self.pump = threading.Thread(target=self._pump, daemon=True)
        self.pump.start()

    def _pump(self):
        for line in self.p.stdout:
            self.lines.append(line.rstrip('\n'))
            if line.startswith(READY):
                self.ready.set()
        self.ready.set()  # end of output: whoever waits must look at the process

    def stop(self):
        if self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()


def shm_entries():
    return set(os.listdir(SHM))


def shm_held(pid):
    """Files under /dev/shm that process pid has open or mapped."""
    held = set()
    try:
        for fd in os.listdir(f'/proc/{pid}/fd'):
            try:
                target = os.readlink(f'/proc/{pid}/fd/{fd}')
            except OSError:
                continue
            if target.startswith(SHM + '/'):
                held.add(target.split(' (deleted)')[0])
        with open(f'/proc/{pid}/maps') as f:
            for line in f:
                path = line.split(None, 5)[5].strip() if len(line.split(None, 5)) == 6 else ''
                if path.startswith(SHM + '/'):
                    held.add(path.split(' (deleted)')[0])
    except OSError:
        pass
    return held


def ancestors():
    """This process and its parents (their command lines may name the port file)."""
    pids, pid = set(), os.getpid()
    while pid > 1 and pid not in pids:
        pids.add(pid)
        try:
            with open(f'/proc/{pid}/stat') as f:
                pid = int(f.read().rsplit(')', 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return pids


def processes_naming(text):
    """Processes (other than this one and its parents) whose command line contains text."""
    found, mine = [], ancestors()
    for d in os.listdir('/proc'):
        if not d.isdigit() or int(d) in mine:
            continue
        try:
            with open(f'/proc/{d}/cmdline', 'rb') as f:
                if text.encode() in f.read():
                    found.append(int(d))
        except OSError:
            pass
    return found


def port_tick(path, port):
    """The tick counter of one port block, or -1 while the file is not ready."""
    try:
        fan = Fanout(path)
    except (OSError, ValueError, RuntimeError, struct.error):
        return -1
    try:
        return struct.unpack_from('<Q', fan.m, fan.ports[port]['offset'] + 8)[0]
    finally:
        fan.m.close()
        fan.f.close()


def run_once(setup, prog, nreaders, label, raw=False, disturb=False):
    """One run of the program with nreaders GPU readers. Returns a dict; 'errors' lists what went wrong.
    disturb: once the loop runs, stop reader 0 (SIGSTOP, resumed after the program ended) and kill reader 1 (SIGKILL)."""
    a = setup.args
    errors = []
    if disturb and nreaders < 2:
        raise RuntimeError('a disturbed run needs at least two readers')
    if os.path.exists(setup.shm):
        os.remove(setup.shm)
    before = shm_entries()
    readers, paths = [], []
    for j in range(nreaders):
        copy, take = PATHS[j % len(PATHS)]
        copy, take = a.copy or copy, a.take or take
        jpath = os.path.join(setup.work, f'{label}_reader{j}.json')
        if os.path.exists(jpath):
            os.remove(jpath)
        cmd = [a.python, READER, setup.shm, '--port', setup.port, '--pattern', setup.pattern, '--copy', copy, '--take', take,
               '--idle', str(a.idle), '--seconds', '3600', '--wait', '600', '--json', jpath, '--label', f'{label}.{j}']
        if setup.reader_cpus:
            cmd += ['--cpu', str(setup.reader_cpus[j % len(setup.reader_cpus)])]
        if raw:
            cmd.append('--raw')
        readers.append(Reader(cmd, setup.env))
        paths.append((copy, take, jpath))
    try:
        for r in readers:
            if not r.ready.wait(timeout=300) or r.p.poll() is not None:
                raise RuntimeError(f'reader did not get ready: {" | ".join(r.lines[-3:])}')
        wcmd = [prog, '--ticks', str(a.ticks), '--opt', f'path={setup.shm}']
        wcmd += [] if a.no_guard else ['--guard']
        wcmd += ['--cpu', str(a.writer_cpu)] if a.writer_cpu is not None else []
        wcmd += ['--rt', str(a.rt)] if a.rt else []
        wcmd += ['--period-us', str(a.period_us)] if a.period_us else []
        t0 = time.monotonic()
        disturbed = None
        if disturb:
            w = subprocess.Popen(wcmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            limit, when = time.monotonic() + 600, WARMUP + max(1000, a.ticks // 5)  # a fifth of the way through the run
            while port_tick(setup.shm, setup.port) < when and w.poll() is None and time.monotonic() < limit:
                time.sleep(0.005)
            running = w.poll() is None
            os.kill(readers[0].p.pid, signal.SIGSTOP)
            os.kill(readers[1].p.pid, signal.SIGKILL)
            disturbed = dict(stopped=readers[0].p.pid, killed=readers[1].p.pid, while_running=running,
                             at_tick=port_tick(setup.shm, setup.port))
            out, err = w.communicate(timeout=3600)
            w = subprocess.CompletedProcess(wcmd, w.returncode, out, err)
        else:
            w = subprocess.run(wcmd, capture_output=True, text=True, timeout=3600)
        wall = time.monotonic() - t0
        held = {r.p.pid: shm_held(r.p.pid) for r in readers}  # the readers are still in their idle period
        if disturb:
            os.kill(readers[0].p.pid, signal.SIGCONT)
        for r in readers:
            try:
                r.p.wait(timeout=a.idle + 120)
            except subprocess.TimeoutExpired:
                errors.append(f'reader {r.p.pid} did not stop after the program ended')
                r.stop()
            r.pump.join(timeout=10)
    finally:
        for r in readers:
            r.stop()
    rep = report(w.stdout)
    res = dict(readers=nreaders, label=label, writer_cmd=' '.join(wcmd), writer_status=w.returncode, wall_s=wall, report=rep,
               tick_time_us=tick_times(rep), disturbed=disturbed, reader_results=[], reader_status=[], reader_output=[])
    if w.returncode != 0:
        errors.append(f'program exit status {w.returncode}: {(w.stdout + w.stderr).strip()[-300:]}')
    if disturbed and not disturbed['while_running']:
        errors.append('the program had ended before the readers could be stopped and killed (use more ticks)')
    for j, (r, (copy, take, jpath)) in enumerate(zip(readers, paths)):
        res['reader_status'].append(r.p.returncode)
        res['reader_output'].append(r.lines[-1] if r.lines else '')
        try:
            with open(jpath) as f:
                res['reader_results'].append(json.load(f))
        except (OSError, ValueError):
            res['reader_results'].append(None)
        expected = -signal.SIGKILL if disturbed and j == 1 else 0
        if r.p.returncode != expected:
            errors.append(f'reader {r.p.pid} ({copy}/{take}) exit status {r.p.returncode}: {r.lines[-1] if r.lines else ""}')
    for pid, files in held.items():
        if files - {setup.shm}:
            errors.append(f'reader {pid} had other files under {SHM} open or mapped: {sorted(files - {setup.shm})}')
    stray = processes_naming(setup.shm)
    if stray:
        errors.append(f'processes still running with the port file on their command line: {stray}')
    new = shm_entries() - before
    if new != {os.path.basename(setup.shm)}:
        errors.append(f'new entries in {SHM} after the run: {sorted(new)} (expected only {os.path.basename(setup.shm)}; '
                      'another program on this machine may have made them)')
    res['_port_file'] = b''
    if os.path.exists(setup.shm):
        with open(setup.shm, 'rb') as f:
            res['_port_file'] = f.read()  # what the program left in the file; readers must not have changed it
        os.remove(setup.shm)
    left = shm_entries() - before
    if left:
        errors.append(f'left in {SHM} after removing the port file: {sorted(left)}')
    res['shm_new'] = sorted(new)
    res['shm_left'] = sorted(left)
    res['errors'] = errors
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    add_run_options(ap, 300000, '0,1,3')
    ap.add_argument('--disturb', action='store_true',
                    help='add a run with three readers: once the loop runs, one is stopped (SIGSTOP) and one killed (SIGKILL)')
    args = ap.parse_args()
    setup = Setup(args, 'fanout_gpu_check')
    problems = setup.problems()
    if problems:
        print('fanout gpu check: cannot run here: ' + '; '.join(problems))
        setup.cleanup()
        return 2
    fails = 0

    def line(good, text):
        nonlocal fails
        fails += not good
        print(f'  {"ok  " if good else "FAIL"}  {text}')

    runs = []
    try:
        prog, loop, nout = setup.build()
        print(f'fanout gpu check: {os.path.relpath(setup.model, ROOT)} (readers read {setup.port!r}), {args.ticks} ticks per run, '
              f'reader counts {",".join(map(str, setup.counts))}{" and a disturbed run" if args.disturb else ""}, '
              f'writer CPU {args.writer_cpu if args.writer_cpu is not None else "not pinned"}, reader CPUs {args.reader_cpus or "not pinned"}')
        ref = None
        if loop:
            r = subprocess.run([loop, '--ticks', str(args.ticks)], capture_output=True, text=True, timeout=3600)
            rep = report(r.stdout)
            ref = (rep.get('state checksum'), rep.get('ports checksum'))
            line(r.returncode == 0 and all(ref), f'loopback transport: state checksum {ref[0]}, ports checksum {ref[1]}')
        plan = [(count, f'r{count}', False) for count in setup.counts] + ([(3, 'disturb', True)] if args.disturb else [])
        for count, label, disturb in plan:
            res = run_once(setup, prog, count, label, disturb=disturb)
            runs.append(res)
            rep = res['report']
            sums = (rep.get('state checksum'), rep.get('ports checksum'))
            ref = ref or sums
            sends = re.search(r'; (\d+) sends;', rep.get('ports', ''))
            sends = int(sends.group(1)) if sends else -1
            guard_ok = args.no_guard or rep.get('hot loop', '').startswith('no system call')
            setup_line = rep.get('setup', '')
            pin_ok = args.writer_cpu is None or 'cpu pin: ok' in setup_line
            rt_ok = not args.rt or 'SCHED_FIFO: ok' in setup_line
            good = res['writer_status'] == 0 and sums == ref and all(sums) and sends == nout * args.ticks and guard_ok and pin_ok and rt_ok
            title = f'{count} reader{"s" if count != 1 else ""}'
            if disturb:
                title += f', reader 0 stopped and reader 1 killed at tick counter {res["disturbed"]["at_tick"]}'
            line(good, f'{title}: program state checksum {sums[0]}, ports checksum {sums[1]} '
                       f'({"same as" if sums == ref else "DIFFERENT from"} the reference), {sends} sends, '
                       f'{"no system call in the loop" if not args.no_guard and guard_ok else "guard " + ("off" if args.no_guard else "FAILED")}'
                       f'{"" if pin_ok and rt_ok else "; setup: " + setup_line}')
            for j, rr in enumerate(res['reader_results']):
                status = res['reader_status'][j]
                if disturb and j == 1:
                    line(status == -signal.SIGKILL, f'  reader {j}: killed with SIGKILL while the program ran (exit status {status})')
                    continue
                if rr is None:
                    line(False, f'  reader {j}: no result (exit status {status}): {res["reader_output"][j]}')
                    continue
                good = status == 0 and rr['ok'] and rr['reads'] > 0 and rr['inconsistent'] == 0 and rr['backwards'] == 0
                note = ', stopped with SIGSTOP during the run and resumed after it' if disturb and j == 0 else ''
                line(good, f'  reader {j} ({rr["copy"]}, take {rr["take"]}, CPUs {",".join(map(str, rr["cpus"]))}{note}): {rr["reads"]} reads, '
                           f'{rr["inconsistent"]} inconsistent (torn {rr["torn"]}, counter {rr["counter"]}, gpu {rr["gpu"]}), '
                           f'{rr["busy"]} busy; tick counter {rr["first_tick"]}..{rr["last_tick"]}, {rr["distinct_ticks"]} distinct, '
                           f'{rr["backwards"]} backwards; {rr["gpu_results"]} GPU results')
            line(not res['errors'], 'nothing left behind: no reader process, no other file under /dev/shm, port file removed'
                 if not res['errors'] else '; '.join(res['errors']))
        files = [res['_port_file'] for res in runs]
        if files:
            same = all(f == files[0] for f in files) and len(files[0]) > 0
            line(same, f'the port file the program left is identical byte for byte in all {len(files)} runs ({len(files[0])} bytes): '
                       'the readers changed nothing in it' if same else 'the port file differs between runs')
    except (RuntimeError, subprocess.TimeoutExpired, OSError) as e:
        line(False, f'run failed: {e}')
    finally:
        if os.path.exists(setup.shm):
            os.remove(setup.shm)
        if args.json:
            with open(args.json, 'w') as f:
                json.dump(dict(args=vars(args), runs=[{k: v for k, v in res.items() if not k.startswith('_')} for res in runs]), f, indent=1)
        setup.cleanup()
    results = [rr for res in runs for rr in res['reader_results'] if rr]
    print(f'fanout gpu check: {len(runs)} runs of {args.ticks} ticks with {", ".join(str(res["readers"]) for res in runs)} GPU readers; '
          f'{len(results)} readers reported {sum(rr["reads"] for rr in results)} copies, {sum(rr["inconsistent"] for rr in results)} inconsistent; '
          f'{"same program checksums in every run" if fails == 0 else str(fails) + " checks failed"}: {"OK" if fails == 0 else "FAIL"}')
    return 0 if fails == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
